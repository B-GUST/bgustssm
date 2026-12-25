//! Blind LLM-as-judge rubric scoring over a pure-std HTTP/1.1 client.
//!
//! The client is built on `std::net::TcpStream` + `serde_json` only (no
//! `reqwest`, no TLS crate, no async runtime), mirroring the pure-Rust client
//! that already lives in `mlops_sink` and honouring D003 (zero external SDKs):
//!
//! - only plain `http://` endpoints are accepted (`https://` would require a
//!   TLS implementation, which D003 forbids);
//! - link-local targets are refused, literally and after DNS resolution
//!   (SSRF guard);
//! - hard 15 s connect/read/write timeouts and a 1 MiB response cap;
//! - the judge API key is read from the environment variable named by the
//!   assertion and is never logged, echoed, or embedded in error messages.
//!
//! **Blind cross-judging.** A rubric assertion may declare several
//! independent judges (`judge_url`/`model`/`api_key_env` accept comma-separated
//! lists). Every judge receives only the rubric, one candidate answer and an
//! opaque tag derived from a hash of the rubric and the answer: never the
//! identity of the system under test (model path, backend, matrix target
//! name), never the verdicts of the other judges, and never the ordering of
//! the candidates. The panel scores are combined with an arithmetic mean, so a
//! single miscalibrated judge cannot decide an assertion on its own.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::mlops_sink::{
    is_blocked_host, is_link_local, parse_status_code, read_http_message, split_authority,
};

/// Hard timeout applied to TCP connect, read, and write operations.
const IO_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum number of tokens requested from a judge completion.
const JUDGE_MAX_TOKENS: usize = 512;

/// Maximum size accepted for a judge response body.
const MAX_RESPONSE_BYTES: usize = 1 << 20;

/// System prompt handed to every judge.
const JUDGE_SYSTEM_PROMPT: &str = "You are a strict evaluation judge. You receive a rubric and one \
candidate answer. Reply with a single JSON object and nothing else, using exactly this shape: \
{\"score\": <number between 0 and 1>, \"reason\": \"<one short justification>\"}. Do not mention \
the candidate tag, the rubric's origin, or any system identity.";

/// One judge endpoint of a [`JudgePanel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeSpec {
    /// Base URL of an OpenAI-compatible server (e.g. `http://127.0.0.1:11434/v1`).
    pub url: String,
    /// Model identifier requested from that server.
    pub model: String,
    /// Name of the environment variable holding the API key (empty = unauthenticated).
    #[serde(default)]
    pub api_key_env: String,
}

/// A panel of independent blind judges.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JudgePanel {
    /// Judges of the panel, in declaration order.
    #[serde(default)]
    pub judges: Vec<JudgeSpec>,
}

/// Verdict returned by a single judge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeScore {
    /// URL of the judge that produced the verdict.
    pub url: String,
    /// Model requested from that judge.
    pub model: String,
    /// Score in `[0.0, 1.0]`.
    pub score: f64,
    /// Free-form justification returned by the judge.
    #[serde(default)]
    pub reason: String,
}

/// Aggregated verdict of a [`JudgePanel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RubricVerdict {
    /// Mean of every judge score, in `[0.0, 1.0]`.
    pub score: f64,
    /// Individual judge verdicts, in declaration order.
    pub judges: Vec<JudgeScore>,
}

/// Reply of an OpenAI-compatible chat completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatReply {
    /// Assistant message content.
    pub text: String,
    /// Completion tokens reported by the server, when available.
    #[serde(default)]
    pub completion_tokens: Option<usize>,
}

/// Parsed HTTP endpoint of an OpenAI-compatible server.
#[derive(Debug, Clone, PartialEq, Eq)]
struct JudgeEndpoint {
    host: String,
    port: u16,
    path: String,
    host_header: String,
}

/// FNV-1a hash of `data`, used to build opaque candidate tags.
fn fnv1a(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in data {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// Opaque tag handed to the judges for one candidate answer.
///
/// The tag is a one-way hash of the rubric and the answer, so it identifies
/// the candidate without revealing which system produced it. The same tag
/// scheme is used by the single-suite and the matrix paths, so a judge cannot
/// tell them apart either.
pub(crate) fn blind_tag(rubric: &str, output: &str) -> String {
    let mut buf = Vec::with_capacity(rubric.len() + output.len() + 1);
    buf.extend_from_slice(rubric.as_bytes());
    buf.push(0);
    buf.extend_from_slice(output.as_bytes());
    format!("candidate-{:016x}", fnv1a(&buf))
}

/// Split a comma-separated configuration list into trimmed, non-empty entries.
fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Read an API key from the environment, without ever logging it.
///
/// An empty variable name means "no authentication". A named variable that is
/// not set is a configuration error and is reported as such.
pub fn api_key_from_env(var: &str) -> Result<Option<String>> {
    let name = var.trim();
    if name.is_empty() {
        return Ok(None);
    }
    match std::env::var(name) {
        Ok(value) if value.trim().is_empty() => Ok(None),
        Ok(value) => Ok(Some(value)),
        Err(_) => bail!("API key environment variable '{name}' is not set"),
    }
}

/// Normalize a base URL onto the OpenAI-compatible chat completions path.
fn normalize_chat_path(raw_path: &str) -> String {
    let trimmed = raw_path.trim_end_matches('/');
    if trimmed.is_empty() {
        "/v1/chat/completions".to_string()
    } else if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Parse a judge URL (`http://host[:port][/base]`) into its components.
fn parse_judge_endpoint(url: &str) -> Result<JudgeEndpoint> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| anyhow!("judge URL must start with http:// (got '{url}')"))?;
    if !scheme.eq_ignore_ascii_case("http") {
        bail!("unsupported judge URL scheme '{scheme}': only http:// is supported (no TLS without external crates)");
    }
    if rest.contains('?') || rest.contains('#') {
        bail!("judge URL must not contain a query string or fragment: '{url}'");
    }
    let (authority, raw_path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        bail!("judge URL is missing a host: '{url}'");
    }
    if authority.contains('@') {
        bail!("judge URL must not embed credentials; use api_key_env instead");
    }
    let (host, port, host_header) = split_authority(authority)?;
    if is_blocked_host(&host) {
        bail!("judge host '{host}' is link-local (SSRF risk); refusing to connect");
    }
    Ok(JudgeEndpoint {
        host,
        port,
        path: normalize_chat_path(&raw_path),
        host_header,
    })
}

/// Connect to a judge endpoint with hard timeouts, refusing link-local targets.
fn connect_judge(endpoint: &JudgeEndpoint) -> Result<TcpStream> {
    let host = endpoint.host.as_str();
    let port = endpoint.port;
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| anyhow!("failed to resolve judge host '{host}': {e}"))?
        .collect();
    if addrs.is_empty() {
        bail!("judge host '{host}' resolved to no addresses");
    }
    for addr in &addrs {
        if is_link_local(&addr.ip()) {
            let resolved = addr.ip();
            bail!("judge host '{host}' resolves to link-local {resolved} (SSRF risk); refusing to connect");
        }
    }
    let mut last_err: Option<std::io::Error> = None;
    for addr in &addrs {
        match TcpStream::connect_timeout(addr, IO_TIMEOUT) {
            Ok(stream) => {
                stream.set_read_timeout(Some(IO_TIMEOUT))?;
                stream.set_write_timeout(Some(IO_TIMEOUT))?;
                return Ok(stream);
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(match last_err {
        Some(e) => anyhow!("failed to connect to judge at '{host}:{port}': {e}"),
        None => anyhow!("failed to connect to judge at '{host}:{port}'"),
    })
}

/// Send one HTTP/1.1 `POST` with a JSON body and return the response body.
fn post_json(endpoint: &JudgeEndpoint, headers: &[(String, String)], body: &str) -> Result<String> {
    let mut stream = connect_judge(endpoint)?;
    let mut request = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\n",
        endpoint.path, endpoint.host_header
    );
    for (name, value) in headers {
        request.push_str(name);
        request.push_str(": ");
        request.push_str(value);
        request.push_str("\r\n");
    }
    request.push_str("Connection: close\r\n");
    request.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    request.push_str(body);
    stream
        .write_all(request.as_bytes())
        .map_err(|e| anyhow!("failed to send judge request: {e}"))?;
    stream
        .flush()
        .map_err(|e| anyhow!("failed to flush judge request: {e}"))?;
    let message = read_http_message(&mut stream)?;
    let status = parse_status_code(&message.start_line)?;
    if message.body.len() > MAX_RESPONSE_BYTES {
        bail!("judge response exceeds {MAX_RESPONSE_BYTES} bytes");
    }
    let response_body = String::from_utf8_lossy(&message.body).into_owned();
    if !(200..=299).contains(&status) {
        let snippet: String = response_body.chars().take(200).collect();
        bail!("judge endpoint returned HTTP {status}: {snippet}");
    }
    Ok(response_body)
}

/// Extract the assistant message content of an OpenAI-compatible response.
fn extract_completion_text(body: &str) -> Result<(String, Option<usize>)> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| anyhow!("failed to parse judge JSON response: {e}"))?;
    let choices = value
        .get("choices")
        .and_then(|c| c.as_array())
        .ok_or_else(|| anyhow!("judge response has no 'choices' array"))?;
    let first = choices
        .first()
        .ok_or_else(|| anyhow!("judge response has an empty 'choices' array"))?;
    let text = first
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .or_else(|| first.get("text").and_then(|t| t.as_str()))
        .ok_or_else(|| anyhow!("judge response choice carries no message content"))?;
    let completion_tokens = value
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|t| t.as_u64())
        .map(|t| t as usize);
    Ok((text.to_string(), completion_tokens))
}

/// Strip a markdown code fence around a judge answer, if present.
fn strip_code_fence(text: &str) -> String {
    let trimmed = text.trim();
    let without_open = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    without_open
        .trim_end_matches("```")
        .trim()
        .to_string()
}

/// Scan a judge answer for a `score: <number>` pair outside of valid JSON.
///
/// Both the quoted (`"score": 0.5`) and the bare (`score: 0.5`) spelling are
/// recognised, so a judge that answers in prose is still usable.
fn scan_score(text: &str) -> Option<f64> {
    let idx = text.find("score")?;
    let rest = &text[idx + "score".len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let numeric: String = after
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
        .collect();
    numeric.parse::<f64>().ok()
}

/// Parse the verdict returned by a judge into a score and a reason.
fn parse_verdict(content: &str) -> Result<(f64, String)> {
    let cleaned = strip_code_fence(content);
    #[derive(Deserialize)]
    struct Verdict {
        score: f64,
        #[serde(default)]
        reason: String,
    }
    let (score, reason) = match serde_json::from_str::<Verdict>(&cleaned) {
        Ok(v) => (v.score, v.reason),
        Err(_) => {
            let Some(score) = scan_score(&cleaned) else {
                bail!("judge answer is not valid JSON with a numeric 'score' field")
            };
            (score, cleaned)
        }
    };
    if !(0.0..=1.0).contains(&score) {
        bail!("judge score {score} is outside the [0.0, 1.0] range");
    }
    Ok((score, reason))
}

/// Build the user-facing judge prompt (rubric + candidate answer only).
fn judge_user_prompt(rubric: &str, candidate_tag: &str, output: &str) -> String {
    format!(
        "Rubric:\n{rubric}\n\nCandidate ({candidate_tag}) answer:\n{output}\n\nRespond with the JSON object only."
    )
}

/// Build the request headers of a chat completion, adding the bearer token.
fn completion_headers(api_key_env: &str) -> Result<Vec<(String, String)>> {
    let mut headers: Vec<(String, String)> = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Accept".to_string(), "application/json".to_string()),
    ];
    if let Some(key) = api_key_from_env(api_key_env)? {
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }
    Ok(headers)
}

/// Score one candidate answer with a single judge.
fn score_with_judge(
    spec: &JudgeSpec,
    rubric: &str,
    output: &str,
    candidate_tag: &str,
) -> Result<JudgeScore> {
    let endpoint = parse_judge_endpoint(&spec.url)?;
    let headers = completion_headers(&spec.api_key_env)?;
    let body = serde_json::json!({
        "model": &spec.model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": judge_user_prompt(rubric, candidate_tag, output)},
        ],
        "temperature": 0.0,
        "max_tokens": JUDGE_MAX_TOKENS,
        "stream": false,
    })
    .to_string();
    let response = post_json(&endpoint, &headers, &body)?;
    let (content, _) = extract_completion_text(&response)?;
    let (score, reason) = parse_verdict(&content)?;
    Ok(JudgeScore {
        url: spec.url.clone(),
        model: spec.model.clone(),
        score,
        reason,
    })
}

impl JudgePanel {
    /// Build a panel from the comma-separated fields of a rubric assertion.
    ///
    /// `judge_url` lists the judge endpoints; `model` and `api_key_env` accept
    /// either one value (broadcast to every judge) or one value per judge.
    pub fn from_lists(judge_url: &str, model: &str, api_key_env: &str) -> Result<Self> {
        let urls = split_list(judge_url);
        if urls.is_empty() {
            bail!("llm_rubric assertion declares no judge_url");
        }
        let models = split_list(model);
        let keys = split_list(api_key_env);
        if models.len() > 1 && models.len() != urls.len() {
            bail!(
                "llm_rubric 'model' lists {} entries but {} judge urls are declared",
                models.len(),
                urls.len()
            );
        }
        if keys.len() > 1 && keys.len() != urls.len() {
            bail!(
                "llm_rubric 'api_key_env' lists {} entries but {} judge urls are declared",
                keys.len(),
                urls.len()
            );
        }
        let judges = urls
            .iter()
            .enumerate()
            .map(|(idx, url)| JudgeSpec {
                url: url.clone(),
                model: models
                    .get(idx)
                    .or_else(|| models.first())
                    .cloned()
                    .unwrap_or_default(),
                api_key_env: keys
                    .get(idx)
                    .or_else(|| keys.first())
                    .cloned()
                    .unwrap_or_default(),
            })
            .collect();
        Ok(JudgePanel { judges })
    }

    /// `true` when the panel has no judge configured.
    pub fn is_empty(&self) -> bool {
        self.judges.is_empty()
    }

    /// Score one candidate answer with every judge of the panel.
    ///
    /// The candidate tag is the only identity handed to the judges: it never
    /// reveals which system produced the answer.
    pub fn score(&self, rubric: &str, output: &str, candidate_tag: &str) -> Result<RubricVerdict> {
        if self.judges.is_empty() {
            bail!("no judge is configured for this llm_rubric assertion");
        }
        let mut judges = Vec::with_capacity(self.judges.len());
        for spec in &self.judges {
            judges.push(score_with_judge(spec, rubric, output, candidate_tag)?);
        }
        let score = judges.iter().map(|j| j.score).sum::<f64>() / judges.len() as f64;
        Ok(RubricVerdict { score, judges })
    }
}

/// Run an OpenAI-compatible chat completion against a plain-HTTP endpoint.
///
/// Used to query a `llama-server` baseline in matrix mode; the response text
/// and the server-reported completion token count are returned.
pub fn chat_completion(
    url: &str,
    model: &str,
    api_key_env: &str,
    system: Option<&str>,
    user: &str,
    max_tokens: usize,
) -> Result<ChatReply> {
    let endpoint = parse_judge_endpoint(url)?;
    let headers = completion_headers(api_key_env)?;
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if let Some(system) = system {
        messages.push(serde_json::json!({"role": "system", "content": system}));
    }
    messages.push(serde_json::json!({"role": "user", "content": user}));
    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": false,
    })
    .to_string();
    let response = post_json(&endpoint, &headers, &body)?;
    let (text, completion_tokens) = extract_completion_text(&response)?;
    Ok(ChatReply {
        text,
        completion_tokens,
    })
}

/// Mock OpenAI-compatible server used by the offline unit tests.
///
/// The helper is crate-visible so every module that exercises the judge client
/// reuses one implementation instead of shipping its own copy.
#[cfg(test)]
pub(crate) mod mock {
    use std::io::{BufRead, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;

    /// Spawn a mock server that answers every request with `answer`.
    ///
    /// Returns its URL plus a channel yielding each captured request.
    pub(crate) fn mock_judge(answer: &'static str) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock judge");
        let port = listener.local_addr().expect("mock addr").port();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else { continue };
                let mut reader = std::io::BufReader::new(stream.try_clone().expect("clone stream"));
                let mut request = String::new();
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).expect("read request line");
                    if n == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_length = value.trim().parse::<usize>().unwrap_or(0);
                    }
                    request.push_str(&line);
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).expect("read request body");
                request.push_str(&String::from_utf8_lossy(&body));
                if tx.send(request).is_err() {
                    break;
                }
                let payload = serde_json::json!({
                    "choices": [{"message": {"role": "assistant", "content": answer}}],
                    "usage": {"completion_tokens": 7},
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (format!("http://127.0.0.1:{port}/v1"), rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_judge::mock::mock_judge;

    #[test]
    fn judge_scores_rubric_against_mock_openai_server() {
        let (url, requests) = mock_judge("{\"score\": 0.82, \"reason\": \"correct but terse\"}");
        let panel = JudgePanel::from_lists(&url, "judge-model", "").expect("panel");
        let verdict = panel
            .score("must mention Rust ownership", "the answer explains ownership", "candidate-01")
            .expect("verdict");
        assert!((verdict.score - 0.82).abs() < 1e-9);
        assert_eq!(verdict.judges.len(), 1);
        assert_eq!(verdict.judges[0].reason, "correct but terse");
        let request = requests.recv().expect("captured request");
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("must mention Rust ownership"));
        assert!(request.contains("the answer explains ownership"));
        assert!(request.contains("candidate-01"));
    }

    #[test]
    fn judge_request_never_leaks_the_system_identity() {
        let (url, requests) = mock_judge("{\"score\": 1.0}");
        let panel = JudgePanel::from_lists(&url, "judge-model", "").expect("panel");
        panel
            .score("rubric", "answer", "candidate-07")
            .expect("verdict");
        let request = requests.recv().expect("captured request");
        assert!(!request.contains("bgustssm"));
        assert!(!request.contains(".bssm"));
        assert!(!request.contains("cuda"));
    }

    #[test]
    fn multi_judge_panel_averages_independent_verdicts() {
        let (url_a, requests_a) = mock_judge("{\"score\": 0.2}");
        let (url_b, requests_b) = mock_judge("{\"score\": 0.6}");
        let panel = JudgePanel::from_lists(&format!("{url_a},{url_b}"), "m1,m2", "").expect("panel");
        assert_eq!(panel.judges.len(), 2);
        let verdict = panel.score("rubric", "answer", "candidate-02").expect("verdict");
        assert!((verdict.score - 0.4).abs() < 1e-9);
        assert_eq!(verdict.judges[0].model, "m1");
        assert_eq!(verdict.judges[1].model, "m2");
        let _ = requests_a.recv();
        let _ = requests_b.recv();
    }

    #[test]
    fn single_model_and_key_are_broadcast_to_every_judge() {
        let panel = JudgePanel::from_lists("http://a:1/v1,http://b:2/v1", "shared", "KEY")
            .expect("panel");
        assert_eq!(panel.judges.len(), 2);
        assert!(panel.judges.iter().all(|j| j.model == "shared"));
        assert!(panel.judges.iter().all(|j| j.api_key_env == "KEY"));
    }

    #[test]
    fn mismatched_judge_list_lengths_are_rejected() {
        assert!(JudgePanel::from_lists("http://a:1/v1,http://b:2/v1", "m1,m2,m3", "").is_err());
        assert!(JudgePanel::from_lists("", "m1", "").is_err());
    }

    #[test]
    fn verdict_parsing_tolerates_fences_and_rejects_out_of_range() {
        assert!((parse_verdict("```json\n{\"score\": 0.5}\n```").unwrap().0 - 0.5).abs() < 1e-9);
        assert!((parse_verdict("score: 0.25 because reasons").unwrap().0 - 0.25).abs() < 1e-9);
        assert!(parse_verdict("{\"score\": 4.2}").is_err());
        assert!(parse_verdict("no numbers here").is_err());
    }

    #[test]
    fn endpoint_normalization_targets_chat_completions() {
        let ep = parse_judge_endpoint("http://127.0.0.1:8080").expect("endpoint");
        assert_eq!(ep.path, "/v1/chat/completions");
        let ep = parse_judge_endpoint("http://127.0.0.1:8080/v1/").expect("endpoint");
        assert_eq!(ep.path, "/v1/chat/completions");
        let ep = parse_judge_endpoint("http://127.0.0.1:8080/v1/chat/completions").expect("endpoint");
        assert_eq!(ep.path, "/v1/chat/completions");
        assert!(parse_judge_endpoint("https://api.openai.com/v1").is_err());
        assert!(parse_judge_endpoint("http://169.254.169.254/v1").is_err());
        assert!(parse_judge_endpoint("http://user:pass@host/v1").is_err());
    }

    #[test]
    fn chat_completion_extracts_text_and_token_usage() {
        let (url, requests) = mock_judge("hello from the baseline");
        let reply = chat_completion(&url, "llama", "", None, "prompt", 16).expect("reply");
        assert_eq!(reply.text, "hello from the baseline");
        assert_eq!(reply.completion_tokens, Some(7));
        let request = requests.recv().expect("captured request");
        assert!(request.contains("\"model\":\"llama\""));
        assert!(request.contains("\"max_tokens\":16"));
    }

    #[test]
    fn missing_api_key_variable_is_reported_without_leaking_values() {
        std::env::remove_var("BGUSTSSM_TEST_MISSING_KEY");
        let err = api_key_from_env("BGUSTSSM_TEST_MISSING_KEY").expect_err("missing key");
        assert!(err.to_string().contains("BGUSTSSM_TEST_MISSING_KEY"));
        assert!(!err.to_string().contains("sk-"));
        assert!(api_key_from_env("").expect("no auth").is_none());
    }

    #[test]
    fn blind_tag_is_stable_and_hides_the_candidate() {
        let tag = blind_tag("rubric", "answer");
        assert!(tag.starts_with("candidate-"));
        assert_eq!(tag, blind_tag("rubric", "answer"));
        assert_ne!(tag, blind_tag("rubric", "other answer"));
        assert!(!tag.contains("answer"));
    }
}
