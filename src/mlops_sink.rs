//! SurrealDB MLOps sink for `bgustssm eval` reports (D019, Paso 0.1b).
//!
//! Implements a minimal HTTP/1.1 client for the SurrealDB `POST /sql` endpoint
//! using only `std::net::TcpStream` + `serde_json` (no `reqwest`, no TLS, no
//! extra crates), plus an automatic SurrealDB v3 compatible bootstrap
//! (`DEFINE NAMESPACE` / `USE` / `DEFINE DATABASE`) before writing rows into
//! the `mlops_evals` / `mlops_perplexity` tables.
//!
//! Security hardening:
//! - only plain `http://` endpoints are accepted (`https://`, `file://`, ...
//!   are rejected);
//! - link-local targets (`169.254.0.0/16`, `fe80::/10`, and IPv4-mapped forms
//!   such as `169.254.169.254`) are refused both in the literal URL and after
//!   DNS resolution (SSRF guard);
//! - hard 15 s connect/read/write timeouts;
//! - Basic Auth is built in pure Rust with a minimal RFC 4648 Base64 encoder,
//!   and credentials are never printed (the `Debug` impl redacts the password).

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::eval::EvalReport;
use crate::perplexity::PerplexityReport;

/// Hard timeout applied to TCP connect, read, and write operations.
const IO_TIMEOUT: Duration = Duration::from_secs(15);

/// Environment variables consulted when an explicit option is not provided.
const ENV_USER: &str = "SURREALDB_USER";
const ENV_PASS: &str = "SURREALDB_PASS";
const ENV_NS: &str = "SURREALDB_NS";
const ENV_DB: &str = "SURREALDB_DB";

/// Table that stores persisted `bgustssm eval` reports.
const EVALS_TABLE: &str = "mlops_evals";

/// Table that stores persisted `bgustssm perplexity` reports.
const PERPLEXITY_TABLE: &str = "mlops_perplexity";

/// Connection settings for the SurrealDB `/sql` sink.
///
/// The `Debug` implementation deliberately redacts the password.
#[derive(Clone)]
pub struct SurrealSinkConfig {
    /// Base endpoint, e.g. `http://127.0.0.1:8000` (the `/sql` path is applied
    /// automatically unless the URL already targets it).
    pub url: String,
    /// Basic Auth user (default `root`).
    pub user: String,
    /// Basic Auth password (default `root`).
    pub pass: String,
    /// SurrealDB namespace (default `bgust`).
    pub ns: String,
    /// SurrealDB database (default `ecosystem`).
    pub db: String,
}

impl std::fmt::Debug for SurrealSinkConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurrealSinkConfig")
            .field("url", &self.url)
            .field("user", &self.user)
            .field("pass", &"<redacted>")
            .field("ns", &self.ns)
            .field("db", &self.db)
            .finish()
    }
}

impl SurrealSinkConfig {
    /// Build a config from explicit options, falling back to the `SURREALDB_*`
    /// environment variables and finally to the documented defaults
    /// (`root`/`root`, `bgust`, `ecosystem`).
    ///
    /// Validates the endpoint (scheme + SSRF guard) and the namespace/database
    /// identifiers before any connection is attempted.
    pub fn from_options(
        url: &str,
        user: Option<&str>,
        pass: Option<&str>,
        ns: Option<&str>,
        db: Option<&str>,
    ) -> Result<Self> {
        validate_endpoint(url)?;
        let cfg = Self {
            url: url.to_string(),
            user: resolve_setting(user, ENV_USER, "root"),
            pass: resolve_setting(pass, ENV_PASS, "root"),
            ns: resolve_setting(ns, ENV_NS, "bgust"),
            db: resolve_setting(db, ENV_DB, "ecosystem"),
        };
        validate_ident("namespace", &cfg.ns)?;
        validate_ident("database", &cfg.db)?;
        Ok(cfg)
    }

    /// Build a config whose credentials and namespace/database come from the
    /// `SURREALDB_*` environment variables (with the documented defaults).
    pub fn from_env(url: &str) -> Result<Self> {
        Self::from_options(url, None, None, None, None)
    }
}

/// Per-case summary persisted inside each `mlops_evals` row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCaseSummary {
    pub id: String,
    pub category: String,
    pub passed: bool,
    pub score: f64,
    pub weight: f64,
    pub prefill_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub repetition_ratio: f64,
    pub state_memory_constant: bool,
    pub assertions_passed: usize,
    pub assertions_total: usize,
}

/// Complete `mlops_evals` row: aggregates one [`EvalReport`] plus its per-case
/// summaries and MLOps metadata (`run_id`, `experiment`, `created_at`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRecord {
    pub eval_id: String,
    pub run_id: Option<String>,
    pub experiment: String,
    pub suite_name: String,
    pub model_path: String,
    pub backend: String,
    pub total_cases: usize,
    pub passed_cases: usize,
    pub pass_rate: f64,
    pub weighted_score: f64,
    pub avg_tokens_per_sec: f64,
    pub avg_ttft_ms: f64,
    pub avg_repetition_ratio: f64,
    pub state_memory_constant: bool,
    pub max_arena_bytes: u64,
    pub created_at: u64,
    pub cases: Vec<EvalCaseSummary>,
}

/// Persist a full [`EvalReport`] into SurrealDB and return the generated
/// `eval_id`.
///
/// Sequence (SurrealDB v3 compatible):
/// 1. bootstrap over `/sql` **without** `surreal-ns`/`surreal-db` headers:
///    `DEFINE NAMESPACE IF NOT EXISTS <ns>; USE NS <ns>; DEFINE DATABASE IF NOT EXISTS <db>;`
/// 2. `CREATE mlops_evals CONTENT { ... };` **with** `surreal-ns`/`surreal-db`
///    headers, inserting the [`EvalRecord`] built from `report`.
///
/// `run_id` is optional and can be used to link the row with
/// `mlops_runs.run_id`; `experiment` defaults to the CLI value
/// (`bgust_ssm_eval`).
pub fn persist_eval_report(
    cfg: &SurrealSinkConfig,
    report: &EvalReport,
    run_id: Option<&str>,
    experiment: &str,
) -> Result<String> {
    let record = build_eval_record(report, run_id, experiment);
    let ns = cfg.ns.as_str();
    let db = cfg.db.as_str();
    let bootstrap = format!(
        "DEFINE NAMESPACE IF NOT EXISTS {ns}; USE NS {ns}; DEFINE DATABASE IF NOT EXISTS {db};"
    );
    let bootstrap_response = post_sql(cfg, &bootstrap, None)?;
    ensure_surreal_ok(&bootstrap_response)?;
    let create_sql = build_create_sql(&record)?;
    let create_response = post_sql(cfg, &create_sql, Some((ns, db)))?;
    ensure_surreal_ok(&create_response)?;
    Ok(record.eval_id)
}

/// Map an [`EvalReport`] into the `mlops_evals` row shape.
pub fn build_eval_record(report: &EvalReport, run_id: Option<&str>, experiment: &str) -> EvalRecord {
    let created_at = now_epoch_ms();
    let eval_id = generate_record_id("eval", created_at);
    let run_id = run_id.map(|value| value.to_string()).filter(|s| !s.is_empty());
    let cases = report
        .cases
        .iter()
        .map(|c| EvalCaseSummary {
            id: c.id.clone(),
            category: c.category.clone(),
            passed: c.passed,
            score: c.score,
            weight: c.weight,
            prefill_tokens: c.prefill_tokens,
            generated_tokens: c.generated_tokens,
            ttft_ms: c.ttft_ms,
            elapsed_secs: c.elapsed_secs,
            tokens_per_sec: c.tokens_per_sec,
            repetition_ratio: c.repetition_ratio,
            state_memory_constant: c.state_memory_constant,
            assertions_passed: c.assertions.iter().filter(|a| a.passed).count(),
            assertions_total: c.assertions.len(),
        })
        .collect();
    let max_arena_bytes = report
        .cases
        .iter()
        .map(|c| c.arena_bytes_after as u64)
        .max()
        .unwrap_or_else(|| (report.max_arena_mib.max(0.0) * 1024.0 * 1024.0).round() as u64);
    EvalRecord {
        eval_id,
        run_id,
        experiment: experiment.to_string(),
        suite_name: report.suite_name.clone(),
        model_path: report.model_path.clone(),
        backend: report.backend.clone(),
        total_cases: report.total_cases,
        passed_cases: report.passed_cases,
        pass_rate: report.pass_rate,
        weighted_score: report.weighted_score,
        avg_tokens_per_sec: report.avg_tokens_per_sec,
        avg_ttft_ms: report.avg_ttft_ms,
        avg_repetition_ratio: report.avg_repetition_ratio,
        state_memory_constant: report.all_state_memory_constant,
        max_arena_bytes,
        created_at,
        cases,
    }
}

/// Build the `CREATE mlops_evals CONTENT { ... };` statement for a record.
///
/// The record is serialized with `serde_json`, so every value is quoted/escaped
/// by the serializer and cannot break out of the SurrealQL object literal.
pub fn build_create_sql(record: &EvalRecord) -> Result<String> {
    let payload = serde_json::to_string(record)
        .map_err(|e| anyhow!("failed to serialize eval record: {e}"))?;
    Ok(format!("CREATE {EVALS_TABLE} CONTENT {payload};"))
}

/// Complete `mlops_perplexity` row: one [`PerplexityReport`] flattened with
/// MLOps metadata (`run_id`, `experiment`, `created_at`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityRecord {
    pub ppl_id: String,
    pub run_id: Option<String>,
    pub experiment: String,
    pub model_path: String,
    pub backend: String,
    pub corpus_path: String,
    pub evaluated_tokens: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub bits_per_byte: f64,
    pub tokens_per_sec: f64,
    pub state_memory_constant: bool,
    pub max_arena_bytes: u64,
    pub created_at: u64,
}

/// Map a [`PerplexityReport`] into the `mlops_perplexity` row shape.
pub fn build_perplexity_record(
    report: &PerplexityReport,
    run_id: Option<&str>,
    experiment: &str,
) -> PerplexityRecord {
    let created_at = now_epoch_ms();
    let ppl_id = generate_record_id("ppl", created_at);
    let run_id = run_id.map(|value| value.to_string()).filter(|s| !s.is_empty());
    PerplexityRecord {
        ppl_id,
        run_id,
        experiment: experiment.to_string(),
        model_path: report.model_path.clone(),
        backend: report.backend.clone(),
        corpus_path: report.corpus_path.clone(),
        evaluated_tokens: report.evaluated_tokens,
        mean_nll: report.mean_nll,
        perplexity: report.perplexity,
        bits_per_byte: report.bits_per_byte,
        tokens_per_sec: report.tokens_per_sec,
        state_memory_constant: report.state_memory_constant,
        max_arena_bytes: report.max_arena_bytes,
        created_at,
    }
}

/// Build the `CREATE mlops_perplexity CONTENT { ... };` statement for a record.
///
/// The record is serialized with `serde_json`, so every value is quoted/escaped
/// by the serializer and cannot break out of the SurrealQL object literal.
pub fn build_perplexity_create_sql(record: &PerplexityRecord) -> Result<String> {
    let payload = serde_json::to_string(record)
        .map_err(|e| anyhow!("failed to serialize perplexity record: {e}"))?;
    Ok(format!("CREATE {PERPLEXITY_TABLE} CONTENT {payload};"))
}

/// Persist a full [`PerplexityReport`] into SurrealDB and return the generated
/// `ppl_id`.
///
/// Same sequence and security posture as [`persist_eval_report`]: the
/// SurrealDB v3 compatible bootstrap (`DEFINE NAMESPACE IF NOT EXISTS <ns>;
/// USE NS <ns>; DEFINE DATABASE IF NOT EXISTS <db>;`) runs over `/sql` without
/// `surreal-ns`/`surreal-db` headers, then `CREATE mlops_perplexity CONTENT
/// { ... };` runs with them. Endpoint validation (http-only, SSRF link-local
/// guard) and hard timeouts are enforced by the shared transport.
///
/// `run_id` is optional and can link the row with `mlops_runs.run_id`;
/// `experiment` defaults to the CLI value (`bgust_ssm_ppl`).
pub fn persist_perplexity_report(
    cfg: &SurrealSinkConfig,
    report: &PerplexityReport,
    run_id: Option<&str>,
    experiment: &str,
) -> Result<String> {
    let record = build_perplexity_record(report, run_id, experiment);
    let ns = cfg.ns.as_str();
    let db = cfg.db.as_str();
    let bootstrap = format!(
        "DEFINE NAMESPACE IF NOT EXISTS {ns}; USE NS {ns}; DEFINE DATABASE IF NOT EXISTS {db};"
    );
    let bootstrap_response = post_sql(cfg, &bootstrap, None)?;
    ensure_surreal_ok(&bootstrap_response)?;
    let create_sql = build_perplexity_create_sql(&record)?;
    let create_response = post_sql(cfg, &create_sql, Some((ns, db)))?;
    ensure_surreal_ok(&create_response)?;
    Ok(record.ppl_id)
}

/// Minimal standard Base64 encoder (RFC 4648) with padding — no external crates.
pub fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks_exact(3) {
        let n = ((chunk[0] as usize) << 16) | ((chunk[1] as usize) << 8) | (chunk[2] as usize);
        out.push(ALPHABET[(n >> 18) & 0x3f] as char);
        out.push(ALPHABET[(n >> 12) & 0x3f] as char);
        out.push(ALPHABET[(n >> 6) & 0x3f] as char);
        out.push(ALPHABET[n & 0x3f] as char);
    }
    let remainder = bytes.chunks_exact(3).remainder();
    if remainder.len() == 1 {
        let n = (remainder[0] as usize) << 16;
        out.push(ALPHABET[(n >> 18) & 0x3f] as char);
        out.push(ALPHABET[(n >> 12) & 0x3f] as char);
        out.push('=');
        out.push('=');
    } else if remainder.len() == 2 {
        let n = ((remainder[0] as usize) << 16) | ((remainder[1] as usize) << 8);
        out.push(ALPHABET[(n >> 18) & 0x3f] as char);
        out.push(ALPHABET[(n >> 12) & 0x3f] as char);
        out.push(ALPHABET[(n >> 6) & 0x3f] as char);
        out.push('=');
    }
    out
}

/// Resolve one setting: explicit option first, then environment, then default.
fn resolve_setting(option: Option<&str>, env_key: &str, default: &str) -> String {
    if let Some(value) = option {
        return value.to_string();
    }
    match std::env::var(env_key) {
        Ok(value) if !value.is_empty() => value,
        _ => default.to_string(),
    }
}

/// Validate a namespace/database identifier before interpolating it into
/// SurrealQL (injection guard) or into HTTP headers (header-injection guard).
fn validate_ident(kind: &str, name: &str) -> Result<()> {
    let mut chars = name.chars();
    let first_ok = matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_');
    let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if name.is_empty() || !first_ok || !rest_ok {
        bail!("{kind} identifier '{name}' must match [A-Za-z_][A-Za-z0-9_]*");
    }
    Ok(())
}

/// Epoch milliseconds (0 when the system clock predates the Unix epoch).
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Generate a unique, opaque record id from timestamp, pid, and hash entropy.
fn generate_record_id(prefix: &str, created_ms: u64) -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(created_ms);
    hasher.write_u32(std::process::id());
    let entropy = hasher.finish();
    let pid = std::process::id();
    format!("{prefix}_{created_ms:013}_{pid:08x}_{entropy:016x}")
}

/// Parsed and validated SurrealDB HTTP endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedEndpoint {
    host: String,
    port: u16,
    path: String,
    host_header: String,
}

/// Validate an endpoint URL without keeping the parsed form.
fn validate_endpoint(url: &str) -> Result<()> {
    parse_endpoint(url)?;
    Ok(())
}

/// Parse and validate a SurrealDB endpoint URL (`http://host[:port][/path]`).
///
/// Rejects non-`http` schemes, embedded credentials, query strings/fragments,
/// and link-local targets (SSRF guard over `169.254.0.0/16`, `fe80::/10`, and
/// their IPv4-mapped forms).
fn parse_endpoint(url: &str) -> Result<ParsedEndpoint> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| anyhow!("endpoint must start with http:// (got '{url}')"))?;
    if !scheme.eq_ignore_ascii_case("http") {
        bail!("unsupported endpoint scheme '{scheme}': only http:// is allowed");
    }
    if rest.contains('?') || rest.contains('#') {
        bail!("endpoint must not contain a query string or fragment: '{url}'");
    }
    let (authority, raw_path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        bail!("endpoint is missing a host: '{url}'");
    }
    if authority.contains('@') {
        bail!("endpoint must not embed credentials; use SURREALDB_USER/SURREALDB_PASS");
    }
    let (host, port, host_header) = split_authority(authority)?;
    if is_blocked_host(&host) {
        bail!("endpoint host '{host}' is link-local (SSRF risk); refusing to connect");
    }
    Ok(ParsedEndpoint {
        host,
        port,
        path: normalize_sql_path(&raw_path),
        host_header,
    })
}

/// Split `host[:port]` (or `[v6]:port`) and build the `Host` header value.
pub(crate) fn split_authority(authority: &str) -> Result<(String, u16, String)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, tail) = rest
            .split_once(']')
            .ok_or_else(|| anyhow!("invalid bracketed IPv6 literal in endpoint: '{authority}'"))?;
        host.parse::<std::net::Ipv6Addr>()
            .map_err(|_| anyhow!("invalid IPv6 literal in endpoint: '{authority}'"))?;
        let port = if tail.is_empty() {
            80
        } else {
            let port_text = tail
                .strip_prefix(':')
                .ok_or_else(|| anyhow!("invalid endpoint authority: '{authority}'"))?;
            parse_port(port_text, authority)?
        };
        let host_header = format!("[{host}]:{port}");
        return Ok((host.to_string(), port, host_header));
    }
    if authority.matches(':').count() > 1 {
        bail!("IPv6 literals in the endpoint must be bracketed, e.g. http://[::1]:8000");
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port_text)) => (host, parse_port(port_text, authority)?),
        None => (authority, 80),
    };
    if host.is_empty() {
        bail!("endpoint host is empty: '{authority}'");
    }
    let host_header = if port == 80 {
        host.to_string()
    } else {
        format!("{host}:{port}")
    };
    Ok((host.to_string(), port, host_header))
}

/// Parse and range-check the port component of an endpoint authority.
pub(crate) fn parse_port(port_text: &str, authority: &str) -> Result<u16> {
    let port: u16 = port_text
        .parse()
        .map_err(|_| anyhow!("invalid port '{port_text}' in endpoint '{authority}'"))?;
    if port == 0 {
        bail!("endpoint port must be non-zero: '{authority}'");
    }
    Ok(port)
}

/// Normalize the request path onto the SurrealDB `/sql` endpoint.
fn normalize_sql_path(raw_path: &str) -> String {
    if raw_path.is_empty() || raw_path == "/" {
        "/sql".to_string()
    } else if raw_path.ends_with("/sql") {
        raw_path.to_string()
    } else {
        format!("{raw_path}/sql")
    }
}

/// `true` when the literal host is a link-local address (SSRF guard).
pub(crate) fn is_blocked_host(host: &str) -> bool {
    host.parse::<IpAddr>().is_ok_and(|ip| is_link_local(&ip))
}

/// SSRF guard: `169.254.0.0/16`, IPv4-mapped equivalents, and `fe80::/10`.
pub(crate) fn is_link_local(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            octets[0] == 169 && octets[1] == 254
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                let octets = mapped.octets();
                octets[0] == 169 && octets[1] == 254
            } else {
                let segments = v6.segments();
                (segments[0] & 0xffc0) == 0xfe80
            }
        }
    }
}

/// RFC 7617 `Basic` credential value, encoded with the built-in Base64 encoder.
fn basic_auth_value(user: &str, pass: &str) -> String {
    let mut raw = String::with_capacity(user.len() + pass.len() + 1);
    raw.push_str(user);
    raw.push(':');
    raw.push_str(pass);
    let mut value = String::from("Basic ");
    value.push_str(&base64_encode(raw.as_bytes()));
    value
}

/// Connect to the endpoint with hard timeouts, refusing link-local resolutions.
fn connect_endpoint(endpoint: &ParsedEndpoint) -> Result<TcpStream> {
    let host = endpoint.host.as_str();
    let port = endpoint.port;
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| anyhow!("failed to resolve SurrealDB host '{host}': {e}"))?
        .collect();
    if addrs.is_empty() {
        bail!("SurrealDB host '{host}' resolved to no addresses");
    }
    for addr in &addrs {
        if is_link_local(&addr.ip()) {
            let resolved = addr.ip();
            bail!("SurrealDB host '{host}' resolves to link-local {resolved} (SSRF risk); refusing to connect");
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
        Some(e) => anyhow!("failed to connect to SurrealDB at '{host}:{port}': {e}"),
        None => anyhow!("failed to connect to SurrealDB at '{host}:{port}'"),
    })
}

/// Build the raw HTTP/1.1 `POST` request for one `/sql` exchange.
fn build_post_request(
    endpoint: &ParsedEndpoint,
    sql: &str,
    auth_value: &str,
    ns_db: Option<(&str, &str)>,
) -> String {
    let path = &endpoint.path;
    let host_header = &endpoint.host_header;
    let content_length = sql.len();
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nAuthorization: {auth_value}\r\nAccept: application/json\r\nContent-Type: text/plain; charset=utf-8\r\n"
    );
    if let Some((ns, db)) = ns_db {
        request.push_str("surreal-ns: ");
        request.push_str(ns);
        request.push_str("\r\nsurreal-db: ");
        request.push_str(db);
        request.push_str("\r\n");
    }
    request.push_str("Connection: close\r\n");
    request.push_str(&format!("Content-Length: {content_length}\r\n\r\n"));
    request.push_str(sql);
    request
}

/// POST one or more SurrealQL statements to `/sql` and parse the JSON response.
fn post_sql(
    cfg: &SurrealSinkConfig,
    sql: &str,
    ns_db: Option<(&str, &str)>,
) -> Result<serde_json::Value> {
    let endpoint = parse_endpoint(&cfg.url)?;
    let mut stream = connect_endpoint(&endpoint)?;
    let auth_value = basic_auth_value(&cfg.user, &cfg.pass);
    let request = build_post_request(&endpoint, sql, &auth_value, ns_db);
    stream
        .write_all(request.as_bytes())
        .map_err(|e| anyhow!("failed to send SurrealDB request: {e}"))?;
    stream
        .flush()
        .map_err(|e| anyhow!("failed to flush SurrealDB request: {e}"))?;
    let message = read_http_message(&mut stream)?;
    let status = parse_status_code(&message.start_line)?;
    if !(200..=299).contains(&status) {
        let body = String::from_utf8_lossy(&message.body);
        let snippet: String = body.chars().take(200).collect();
        bail!("SurrealDB /sql returned HTTP {status}: {snippet}");
    }
    let value: serde_json::Value = serde_json::from_slice(&message.body)
        .map_err(|e| anyhow!("failed to parse SurrealDB JSON response: {e}"))?;
    ensure_surreal_ok(&value)?;
    Ok(value)
}

/// Verify that every statement in a `/sql` response body reports `status: "OK"`.
fn ensure_surreal_ok(value: &serde_json::Value) -> Result<()> {
    let items: &[serde_json::Value] = match value {
        serde_json::Value::Array(items) => items.as_slice(),
        other => std::slice::from_ref(other),
    };
    for item in items {
        if item.get("status").and_then(|s| s.as_str()) == Some("ERR") {
            let detail = item
                .get("detail")
                .or_else(|| item.get("result"))
                .and_then(|d| d.as_str())
                .unwrap_or("unknown SurrealDB error");
            bail!("SurrealDB statement failed: {detail}");
        }
    }
    Ok(())
}

/// Parsed HTTP/1.1 message (start line, headers, body) for one `/sql` exchange.
///
/// Crate-visible so the LLM-judge client reuses this reader.
pub(crate) struct HttpMessage {
    pub(crate) start_line: String,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl HttpMessage {
    /// Case-insensitive lookup of a header value (header names are stored lowercase).
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.as_str() == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Parse an HTTP status code from a `HTTP/1.1 200 OK` style start line.
pub(crate) fn parse_status_code(start_line: &str) -> Result<u16> {
    let code = start_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("malformed HTTP status line: '{start_line}'"))?;
    code.parse::<u16>()
        .map_err(|_| anyhow!("malformed HTTP status line: '{start_line}'"))
}

/// Read one complete HTTP message (headers + body) from a stream.
///
/// Bodies are delimited by `Content-Length`, `Transfer-Encoding: chunked`, or
/// EOF; every read/write is bounded by [`IO_TIMEOUT`].
pub(crate) fn read_http_message(stream: &mut TcpStream) -> Result<HttpMessage> {
    let mut buf: Vec<u8> = Vec::with_capacity(8 * 1024);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|e| anyhow!("failed to read HTTP message: {e}"))?;
        if n == 0 {
            bail!("connection closed before HTTP headers were complete");
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let start_line = lines.next().unwrap_or_default().to_string();
    let mut headers = Vec::new();
    for line in lines {
        if let Some((key, value)) = line.split_once(':') {
            headers.push((key.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    let mut message = HttpMessage {
        start_line,
        headers,
        body: buf[header_end + 4..].to_vec(),
    };
    let chunked = message
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let content_length = message
        .header("content-length")
        .and_then(|v| v.trim().parse::<usize>().ok());
    if chunked {
        let buffered = std::mem::take(&mut message.body);
        message.body = read_chunked_body(stream, buffered)?;
    } else if let Some(len) = content_length {
        while message.body.len() < len {
            let n = stream
                .read(&mut chunk)
                .map_err(|e| anyhow!("failed to read HTTP body: {e}"))?;
            if n == 0 {
                bail!("connection closed before HTTP body was complete");
            }
            message.body.extend_from_slice(&chunk[..n]);
        }
        message.body.truncate(len);
    } else {
        stream
            .read_to_end(&mut message.body)
            .map_err(|e| anyhow!("failed to read HTTP body: {e}"))?;
    }
    Ok(message)
}

/// Decode a `Transfer-Encoding: chunked` body, starting from bytes already read.
fn read_chunked_body(stream: &mut TcpStream, mut buf: Vec<u8>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut tmp = [0u8; 4096];
    loop {
        let line_end = loop {
            if let Some(offset) = find_subslice(&buf[pos..], b"\r\n") {
                break pos + offset;
            }
            let n = stream
                .read(&mut tmp)
                .map_err(|e| anyhow!("failed to read chunked HTTP body: {e}"))?;
            if n == 0 {
                bail!("connection closed inside chunked HTTP body");
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let size_line = String::from_utf8_lossy(&buf[pos..line_end]);
        let size_text = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| anyhow!("invalid chunk size '{size_text}' in HTTP response"))?;
        pos = line_end + 2;
        if size == 0 {
            return Ok(out);
        }
        while buf.len() < pos + size + 2 {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| anyhow!("failed to read chunked HTTP body: {e}"))?;
            if n == 0 {
                bail!("connection closed mid-chunk in HTTP body");
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&buf[pos..pos + size]);
        pos += size + 2;
    }
}

/// Find `needle` inside `haystack`, returning its start offset.
pub(crate) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{AssertionOutcome, CaseResult};
    use std::net::TcpListener;
    use std::sync::mpsc;

    fn sample_report() -> EvalReport {
        EvalReport {
            suite_name: "smoke".to_string(),
            model_path: "models/tiny.bssm".to_string(),
            backend: "cpu/simd".to_string(),
            total_cases: 2,
            passed_cases: 1,
            pass_rate: 0.5,
            weighted_score: 50.0,
            avg_tokens_per_sec: 120.0,
            avg_ttft_ms: 8.5,
            avg_repetition_ratio: 0.05,
            max_arena_mib: 3.5,
            all_state_memory_constant: true,
            categories: std::collections::BTreeMap::new(),
            cases: vec![
                CaseResult {
                    id: "c1".to_string(),
                    category: "code".to_string(),
                    weight: 1.0,
                    passed: true,
                    score: 1.0,
                    prompt: "p1".to_string(),
                    output: "o1".to_string(),
                    prefill_tokens: 4,
                    generated_tokens: 8,
                    ttft_ms: 5.0,
                    elapsed_secs: 0.2,
                    tokens_per_sec: 100.0,
                    repetition_ratio: 0.0,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 2048,
                    state_memory_constant: true,
                    assertions: vec![AssertionOutcome {
                        kind: "contains".to_string(),
                        passed: true,
                        detail: "matched".to_string(),
                    }],
                },
                CaseResult {
                    id: "c2".to_string(),
                    category: "qa".to_string(),
                    weight: 1.0,
                    passed: false,
                    score: 0.0,
                    prompt: "p2".to_string(),
                    output: "o2".to_string(),
                    prefill_tokens: 6,
                    generated_tokens: 8,
                    ttft_ms: 12.0,
                    elapsed_secs: 0.3,
                    tokens_per_sec: 140.0,
                    repetition_ratio: 0.1,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 2048,
                    state_memory_constant: true,
                    assertions: vec![AssertionOutcome {
                        kind: "contains".to_string(),
                        passed: false,
                        detail: "expected substring".to_string(),
                    }],
                },
            ],
        }
    }

    /// Spin up a mock SurrealDB `/sql` server on `127.0.0.1:0`.
    ///
    /// Returns the bound address, a channel yielding each captured request, and
    /// the server thread handle (it serves exactly `responses` requests).
    fn mock_sql_server(
        responses: usize,
    ) -> (SocketAddr, mpsc::Receiver<HttpMessage>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock listener");
        let addr = listener.local_addr().expect("mock listener addr");
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            for _ in 0..responses {
                let (mut stream, _) = listener.accept().expect("mock accept");
                let message = read_http_message(&mut stream).expect("mock request parse");
                let body = "[{\"status\":\"OK\",\"time\":\"1ms\",\"result\":null}]";
                let len = body.len();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{body}"
                );
                stream.write_all(response.as_bytes()).expect("mock write");
                tx.send(message).expect("mock send");
            }
        });
        (addr, rx, handle)
    }

    #[test]
    fn endpoint_validation_accepts_http_only() {
        let ep = parse_endpoint("http://127.0.0.1:8000").expect("loopback endpoint");
        assert_eq!(ep.host, "127.0.0.1");
        assert_eq!(ep.port, 8000);
        assert_eq!(ep.path, "/sql");
        assert_eq!(ep.host_header, "127.0.0.1:8000");

        let ep = parse_endpoint("http://db.internal:8000/sql").expect("explicit sql path");
        assert_eq!(ep.path, "/sql");

        let ep = parse_endpoint("http://db.internal:8000/mlops").expect("prefixed path");
        assert_eq!(ep.path, "/mlops/sql");

        let ep = parse_endpoint("http://db.internal").expect("default port");
        assert_eq!(ep.port, 80);
        assert_eq!(ep.path, "/sql");
        assert_eq!(ep.host_header, "db.internal");

        let ep = parse_endpoint("http://10.1.2.3:9000/").expect("root path");
        assert_eq!(ep.path, "/sql");

        assert!(parse_endpoint("http://[::1]:8000").is_ok());
        assert!(parse_endpoint("https://127.0.0.1:8000").is_err());
        assert!(parse_endpoint("file:///etc/passwd").is_err());
        assert!(parse_endpoint("tcp://127.0.0.1:8000").is_err());
        assert!(parse_endpoint("http://user:pass@127.0.0.1:8000").is_err());
        assert!(parse_endpoint("127.0.0.1:8000").is_err());
        assert!(parse_endpoint("http://").is_err());
        assert!(parse_endpoint("http://127.0.0.1:0").is_err());
        assert!(parse_endpoint("http://127.0.0.1:8000/sql?ns=x").is_err());
    }

    #[test]
    fn endpoint_validation_blocks_link_local_ssrf_targets() {
        assert!(parse_endpoint("http://169.254.169.254/latest/meta-data").is_err());
        assert!(parse_endpoint("http://169.254.0.1:8000").is_err());
        assert!(parse_endpoint("http://[::ffff:169.254.169.254]:8000").is_err());
        assert!(parse_endpoint("http://[fe80::a9fe:a9fe]:8000").is_err());
        assert!(parse_endpoint("http://127.0.0.1:8000").is_ok());
        assert!(parse_endpoint("http://10.0.0.5:8000").is_ok());
    }

    #[test]
    fn base64_encoder_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(b"root:root"), "cm9vdDpyb290");
    }

    #[test]
    fn create_sql_serializes_the_expected_mlops_evals_shape() {
        let record = EvalRecord {
            eval_id: "eval_1".to_string(),
            run_id: None,
            experiment: "exp".to_string(),
            suite_name: "smoke".to_string(),
            model_path: "m.bssm".to_string(),
            backend: "cpu".to_string(),
            total_cases: 2,
            passed_cases: 1,
            pass_rate: 0.5,
            weighted_score: 50.0,
            avg_tokens_per_sec: 100.0,
            avg_ttft_ms: 5.0,
            avg_repetition_ratio: 0.1,
            state_memory_constant: true,
            max_arena_bytes: 2048,
            created_at: 1_700_000_000_000,
            cases: vec![],
        };
        let sql = build_create_sql(&record).expect("create sql");
        assert!(sql.starts_with("CREATE mlops_evals CONTENT {"));
        assert!(sql.ends_with("};"));
        let payload = sql
            .strip_prefix("CREATE mlops_evals CONTENT ")
            .and_then(|rest| rest.strip_suffix(';'))
            .expect("create sql shape");
        let parsed: serde_json::Value = serde_json::from_str(payload).expect("embedded json");
        for field in [
            "eval_id",
            "run_id",
            "experiment",
            "suite_name",
            "model_path",
            "backend",
            "total_cases",
            "passed_cases",
            "pass_rate",
            "weighted_score",
            "avg_tokens_per_sec",
            "avg_ttft_ms",
            "avg_repetition_ratio",
            "state_memory_constant",
            "max_arena_bytes",
            "created_at",
            "cases",
        ] {
            assert!(parsed.get(field).is_some(), "missing field {field}");
        }
        assert_eq!(parsed["eval_id"].as_str(), Some("eval_1"));
        assert_eq!(parsed["run_id"], serde_json::Value::Null);
        assert_eq!(parsed["total_cases"].as_u64(), Some(2));
        assert_eq!(parsed["max_arena_bytes"].as_u64(), Some(2048));
        assert_eq!(parsed["created_at"].as_u64(), Some(1_700_000_000_000));
        assert_eq!(parsed["state_memory_constant"].as_bool(), Some(true));
    }

    #[test]
    fn build_eval_record_maps_report_metrics_and_cases() {
        let report = sample_report();
        let record = build_eval_record(&report, Some("run-7"), "exp_x");
        assert!(record.eval_id.starts_with("eval_"));
        assert_eq!(record.run_id.as_deref(), Some("run-7"));
        assert_eq!(record.experiment, "exp_x");
        assert_eq!(record.suite_name, "smoke");
        assert_eq!(record.model_path, "models/tiny.bssm");
        assert_eq!(record.backend, "cpu/simd");
        assert_eq!(record.total_cases, 2);
        assert_eq!(record.passed_cases, 1);
        assert!((record.pass_rate - 0.5).abs() < 1e-9);
        assert!((record.weighted_score - 50.0).abs() < 1e-9);
        assert!((record.avg_tokens_per_sec - 120.0).abs() < 1e-9);
        assert!((record.avg_ttft_ms - 8.5).abs() < 1e-9);
        assert!((record.avg_repetition_ratio - 0.05).abs() < 1e-9);
        assert!(record.state_memory_constant);
        assert_eq!(record.max_arena_bytes, 2048);
        assert!(record.created_at > 0);
        assert_eq!(record.cases.len(), 2);
        assert_eq!(record.cases[0].id, "c1");
        assert_eq!(record.cases[0].assertions_total, 1);
        assert_eq!(record.cases[0].assertions_passed, 1);
        assert_eq!(record.cases[1].assertions_passed, 0);

        let without_run = build_eval_record(&report, Some(""), "exp_x");
        assert!(without_run.run_id.is_none());
    }

    #[test]
    fn surreal_response_errors_are_surfaced() {
        let err_body: serde_json::Value =
            serde_json::from_str("[{\"status\":\"ERR\",\"detail\":\"bad query\"}]").expect("json");
        let err = ensure_surreal_ok(&err_body).expect_err("must fail");
        assert!(err.to_string().contains("bad query"));

        let ok_body: serde_json::Value =
            serde_json::from_str("[{\"status\":\"OK\",\"result\":null}]").expect("json");
        assert!(ensure_surreal_ok(&ok_body).is_ok());
        assert_eq!(parse_status_code("HTTP/1.1 200 OK").expect("status"), 200);
    }

    #[test]
    fn settings_prefer_options_then_defaults() {
        assert_eq!(
            resolve_setting(Some("alice"), "BGUSTSSM_TEST_NO_SUCH_ENV", "root"),
            "alice"
        );
        assert_eq!(
            resolve_setting(None, "BGUSTSSM_TEST_NO_SUCH_ENV", "root"),
            "root"
        );
    }

    #[test]
    fn sink_config_validates_and_redacts_credentials() {
        assert!(SurrealSinkConfig::from_options(
            "https://127.0.0.1:8000",
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(SurrealSinkConfig::from_options(
            "http://169.254.169.254:8000",
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(
            SurrealSinkConfig::from_options("http://127.0.0.1:8000", None, None, Some("bad name"), None)
                .is_err()
        );
        assert!(
            SurrealSinkConfig::from_options("http://127.0.0.1:8000", None, None, None, Some("db;drop"))
                .is_err()
        );
        let cfg = SurrealSinkConfig::from_options(
            "http://127.0.0.1:8000",
            Some("alice"),
            Some("s3cret"),
            Some("ns_a"),
            Some("db_a"),
        )
        .expect("config");
        assert_eq!(cfg.ns, "ns_a");
        assert_eq!(cfg.db, "db_a");
        let debugged = format!("{cfg:?}");
        assert!(!debugged.contains("s3cret"));
        assert!(debugged.contains("<redacted>"));
    }

    #[test]
    fn persist_eval_report_runs_bootstrap_then_create() {
        let (addr, rx, handle) = mock_sql_server(2);
        let url = format!("http://{addr}");
        let cfg = SurrealSinkConfig::from_options(&url, None, None, Some("testns"), Some("testdb"))
            .expect("sink config");
        let report = sample_report();
        let eval_id =
            persist_eval_report(&cfg, &report, Some("run-42"), "exp_a").expect("persist report");
        assert!(eval_id.starts_with("eval_"));

        // Request 1: bootstrap without surreal-ns/surreal-db headers.
        let bootstrap = rx.recv().expect("bootstrap request");
        assert_eq!(bootstrap.start_line, "POST /sql HTTP/1.1");
        assert!(bootstrap
            .header("authorization")
            .unwrap_or_default()
            .starts_with("Basic "));
        assert!(bootstrap.header("surreal-ns").is_none());
        assert!(bootstrap.header("surreal-db").is_none());
        let bootstrap_sql = String::from_utf8_lossy(&bootstrap.body).into_owned();
        assert!(bootstrap_sql.contains("DEFINE NAMESPACE IF NOT EXISTS testns"));
        assert!(bootstrap_sql.contains("USE NS testns"));
        assert!(bootstrap_sql.contains("DEFINE DATABASE IF NOT EXISTS testdb"));

        // Request 2: CREATE with surreal-ns/surreal-db headers.
        let create = rx.recv().expect("create request");
        assert_eq!(create.header("surreal-ns"), Some("testns"));
        assert_eq!(create.header("surreal-db"), Some("testdb"));
        assert!(create
            .header("authorization")
            .unwrap_or_default()
            .starts_with("Basic "));
        let create_sql = String::from_utf8_lossy(&create.body).into_owned();
        assert!(create_sql.starts_with("CREATE mlops_evals CONTENT {"));
        assert!(create_sql.ends_with("};"));
        assert!(create_sql.contains("\"run_id\":\"run-42\""));
        assert!(create_sql.contains("\"experiment\":\"exp_a\""));
        assert!(create_sql.contains("\"suite_name\":\"smoke\""));

        handle.join().expect("mock server thread");
    }

    fn sample_perplexity_report() -> PerplexityReport {
        PerplexityReport {
            model_path: "models/tiny.bssm".to_string(),
            backend: "cpu/simd".to_string(),
            corpus_path: "corpora/wikitext2.txt".to_string(),
            total_tokens: 1000,
            evaluated_tokens: 999,
            total_bytes: 5000,
            mean_nll: 4.2,
            perplexity: 66.6863,
            bits_per_byte: 0.91,
            elapsed_secs: 1.5,
            tokens_per_sec: 666.0,
            windows_evaluated: 4,
            state_memory_constant: true,
            max_arena_bytes: 2048,
        }
    }

    #[test]
    fn create_sql_serializes_the_expected_mlops_perplexity_shape() {
        let record = PerplexityRecord {
            ppl_id: "ppl_1".to_string(),
            run_id: Some("run-9".to_string()),
            experiment: "exp".to_string(),
            model_path: "m.bssm".to_string(),
            backend: "cpu".to_string(),
            corpus_path: "c.txt".to_string(),
            evaluated_tokens: 999,
            mean_nll: 4.2,
            perplexity: 66.6863,
            bits_per_byte: 0.91,
            tokens_per_sec: 666.0,
            state_memory_constant: true,
            max_arena_bytes: 2048,
            created_at: 1_700_000_000_000,
        };
        let sql = build_perplexity_create_sql(&record).expect("create sql");
        assert!(sql.starts_with("CREATE mlops_perplexity CONTENT {"));
        assert!(sql.ends_with("};"));
        let payload = sql
            .strip_prefix("CREATE mlops_perplexity CONTENT ")
            .and_then(|rest| rest.strip_suffix(';'))
            .expect("create sql shape");
        let parsed: serde_json::Value = serde_json::from_str(payload).expect("embedded json");
        for field in [
            "ppl_id",
            "run_id",
            "experiment",
            "model_path",
            "backend",
            "corpus_path",
            "evaluated_tokens",
            "mean_nll",
            "perplexity",
            "bits_per_byte",
            "tokens_per_sec",
            "state_memory_constant",
            "max_arena_bytes",
            "created_at",
        ] {
            assert!(parsed.get(field).is_some(), "missing field {field}");
        }
        assert_eq!(parsed["ppl_id"].as_str(), Some("ppl_1"));
        assert_eq!(parsed["run_id"].as_str(), Some("run-9"));
        assert_eq!(parsed["evaluated_tokens"].as_u64(), Some(999));
        assert_eq!(parsed["max_arena_bytes"].as_u64(), Some(2048));
        assert!(parsed["state_memory_constant"].as_bool().unwrap_or(false));
    }

    #[test]
    fn build_perplexity_record_maps_report_metrics() {
        let report = sample_perplexity_report();
        let record = build_perplexity_record(&report, Some("run-7"), "exp_ppl");
        assert!(record.ppl_id.starts_with("ppl_"));
        assert_eq!(record.run_id.as_deref(), Some("run-7"));
        assert_eq!(record.experiment, "exp_ppl");
        assert_eq!(record.model_path, "models/tiny.bssm");
        assert_eq!(record.backend, "cpu/simd");
        assert_eq!(record.corpus_path, "corpora/wikitext2.txt");
        assert_eq!(record.evaluated_tokens, 999);
        assert!((record.mean_nll - 4.2).abs() < 1e-9);
        assert!((record.perplexity - 66.6863).abs() < 1e-9);
        assert!((record.bits_per_byte - 0.91).abs() < 1e-9);
        assert!((record.tokens_per_sec - 666.0).abs() < 1e-9);
        assert!(record.state_memory_constant);
        assert_eq!(record.max_arena_bytes, 2048);
        assert!(record.created_at > 0);

        let without_run = build_perplexity_record(&report, Some(""), "exp_ppl");
        assert!(without_run.run_id.is_none());
    }

    #[test]
    fn persist_perplexity_report_runs_bootstrap_then_create() {
        let (addr, rx, handle) = mock_sql_server(2);
        let url = format!("http://{addr}");
        let cfg = SurrealSinkConfig::from_options(&url, None, None, Some("testns"), Some("testdb"))
            .expect("sink config");
        let report = sample_perplexity_report();
        let ppl_id = persist_perplexity_report(&cfg, &report, Some("run-42"), "exp_ppl")
            .expect("persist perplexity report");
        assert!(ppl_id.starts_with("ppl_"));

        // Request 1: bootstrap without surreal-ns/surreal-db headers.
        let bootstrap = rx.recv().expect("bootstrap request");
        assert_eq!(bootstrap.start_line, "POST /sql HTTP/1.1");
        assert!(bootstrap.header("surreal-ns").is_none());
        assert!(bootstrap.header("surreal-db").is_none());
        let bootstrap_sql = String::from_utf8_lossy(&bootstrap.body).into_owned();
        assert!(bootstrap_sql.contains("DEFINE NAMESPACE IF NOT EXISTS testns"));
        assert!(bootstrap_sql.contains("USE NS testns"));
        assert!(bootstrap_sql.contains("DEFINE DATABASE IF NOT EXISTS testdb"));

        // Request 2: CREATE with surreal-ns/surreal-db headers.
        let create = rx.recv().expect("create request");
        assert_eq!(create.header("surreal-ns"), Some("testns"));
        assert_eq!(create.header("surreal-db"), Some("testdb"));
        let create_sql = String::from_utf8_lossy(&create.body).into_owned();
        assert!(create_sql.starts_with("CREATE mlops_perplexity CONTENT {"));
        assert!(create_sql.ends_with("};"));
        assert!(create_sql.contains("\"run_id\":\"run-42\""));
        assert!(create_sql.contains("\"experiment\":\"exp_ppl\""));
        assert!(create_sql.contains("\"corpus_path\":\"corpora/wikitext2.txt\""));

        handle.join().expect("mock server thread");
    }
}
