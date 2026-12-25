//! Promptfoo-inspired declarative evaluation, regression, and benchmark harness
//! for `.bssm` models (100% pure Rust, zero external runtime dependencies).
//!
//! Supports deterministic output assertions, red-team / anti-leakage checks,
//! n-gram repetition detection (critical for distilled SSMs), latency/TTFT &
//! throughput SLAs, O(1) state-arena verification, CI pass-rate gates, and
//! baseline comparison diffs across models or distillation runs.

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

use crate::llm_judge::{blind_tag, JudgePanel};
use crate::sampler::{Sampler, SamplingParams};

/// Declarative evaluation suite loaded from JSON (Promptfoo-inspired).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSuite {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_max_tokens")]
    pub default_max_tokens: usize,
    #[serde(default)]
    pub default_temperature: f32,
    #[serde(default = "default_top_p")]
    pub default_top_p: f32,
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    pub cases: Vec<EvalCase>,
}

fn default_max_tokens() -> usize {
    48
}
fn default_top_p() -> f32 {
    0.9
}
fn default_seed() -> u64 {
    42
}
fn default_weight() -> f64 {
    1.0
}

/// Single test case inside an [`EvalSuite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    #[serde(default = "default_category")]
    pub category: String,
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default)]
    pub assertions: Vec<Assertion>,
}

fn default_category() -> String {
    "general".to_string()
}

/// Deterministic, quality, safety, and performance assertions (Promptfoo-style).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Assertion {
    Contains { value: String },
    Icontains { value: String },
    NotContains { value: String },
    NotIcontains { value: String },
    StartsWith { value: String },
    MinChars { value: usize },
    MaxChars { value: usize },
    JsonValid,
    MaxRepetitionRatio { value: f64 },
    MinTokensPerSec { value: f64 },
    MaxArenaMib { value: f64 },
    /// LLM-as-judge rubric scoring against an OpenAI-compatible endpoint.
    ///
    /// The judge only ever sees the rubric and the candidate answer: never the
    /// identity of the system under test. `judge_url`, `model` and
    /// `api_key_env` accept comma-separated lists, which turns the assertion
    /// into a blind multi-judge panel whose scores are averaged.
    LlmRubric {
        /// Natural-language rubric the judge scores the answer against.
        rubric: String,
        /// Minimum acceptable score in `[0.0, 1.0]`.
        min_score: f64,
        /// Base URL(s) of the OpenAI-compatible judge server.
        judge_url: String,
        /// Model id(s) requested from the judge server.
        model: String,
        /// Name of the environment variable holding the judge API key.
        api_key_env: String,
    },
}

/// Evaluation outcome for a single assertion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssertionOutcome {
    pub kind: String,
    pub passed: bool,
    pub detail: String,
}

/// Measured metrics and outcomes for a single test case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseResult {
    pub id: String,
    pub category: String,
    pub weight: f64,
    pub passed: bool,
    pub score: f64,
    pub prompt: String,
    pub output: String,
    pub prefill_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub repetition_ratio: f64,
    pub arena_bytes_before: usize,
    pub arena_bytes_after: usize,
    pub state_memory_constant: bool,
    pub assertions: Vec<AssertionOutcome>,
}

/// Aggregated statistics per category.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategorySummary {
    pub total: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub avg_tokens_per_sec: f64,
}

/// Full report produced by [`run_eval_suite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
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
    pub max_arena_mib: f64,
    pub all_state_memory_constant: bool,
    pub categories: BTreeMap<String, CategorySummary>,
    pub cases: Vec<CaseResult>,
}

/// Delta between a baseline [`EvalReport`] and a candidate [`EvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalComparison {
    pub baseline_model: String,
    pub candidate_model: String,
    pub pass_rate_delta: f64,
    pub weighted_score_delta: f64,
    pub tokens_per_sec_delta: f64,
    pub repetition_ratio_delta: f64,
    pub regressions: Vec<String>,
    pub improvements: Vec<String>,
}

/// Backend-agnostic interface implemented by CPU, CUDA, and CUDA-paged engines.
pub trait EvalStepper {
    fn step_token(&mut self, token_id: u32) -> Result<&[f32]>;
    fn reset_state(&mut self) -> Result<()>;
    fn arena_bytes(&self) -> usize;
}

impl EvalStepper for crate::model::MambaModel {
    fn step_token(&mut self, token_id: u32) -> Result<&[f32]> {
        self.forward_token(token_id)
    }
    fn reset_state(&mut self) -> Result<()> {
        self.reset();
        Ok(())
    }
    fn arena_bytes(&self) -> usize {
        self.arena().memory_bytes()
    }
}

#[cfg(feature = "cuda")]
impl EvalStepper for crate::cuda::CudaMambaModel {
    fn step_token(&mut self, token_id: u32) -> Result<&[f32]> {
        self.forward_token(token_id)
    }
    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }
    fn arena_bytes(&self) -> usize {
        self.vram_arena_bytes()
    }
}

#[cfg(feature = "cuda")]
impl EvalStepper for crate::cuda::CudaPagedMambaModel<'_> {
    fn step_token(&mut self, token_id: u32) -> Result<&[f32]> {
        self.forward_token(token_id)
    }
    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }
    fn arena_bytes(&self) -> usize {
        self.vram_arena_bytes()
    }
}

#[cfg(feature = "cuda")]
impl EvalStepper for crate::cuda::HeterogeneousSplitModel {
    fn step_token(&mut self, token_id: u32) -> Result<&[f32]> {
        self.forward_token(token_id)
    }
    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }
    fn arena_bytes(&self) -> usize {
        self.vram_arena_bytes() + self.cpu_arena_bytes()
    }
}

impl EvalSuite {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("failed to read eval suite {}: {e}", path.display()))?;
        let suite: Self = serde_json::from_str(&raw)
            .map_err(|e| anyhow!("failed to parse eval suite JSON {}: {e}", path.display()))?;
        if suite.cases.is_empty() {
            return Err(anyhow!("eval suite '{}' contains zero cases", suite.name));
        }
        Ok(suite)
    }
}

/// Compute trigram repetition ratio in `[0.0, 1.0]` over whitespace tokens.
/// `0.0` means every 3-gram is unique; values close to `1.0` indicate degenerate loops.
pub fn compute_repetition_ratio(text: &str) -> f64 {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 3 {
        return 0.0;
    }
    let total = words.len() - 2;
    let mut uniq = HashSet::with_capacity(total);
    for w in words.windows(3) {
        uniq.insert((w[0], w[1], w[2]));
    }
    1.0 - (uniq.len() as f64 / total as f64)
}

/// Score a candidate answer against an LLM rubric with a blind judge panel.
///
/// The candidate tag is the only identity handed to the judges, so the judge
/// cannot tell which system produced the answer. Every judge of the panel
/// scores independently and the panel scores are averaged.
pub fn evaluate_rubric_with_panel(
    rubric: &str,
    min_score: f64,
    panel: &JudgePanel,
    output: &str,
    candidate_tag: &str,
) -> Result<AssertionOutcome> {
    let verdict = match panel.score(rubric, output, candidate_tag) {
        Ok(v) => v,
        Err(err) => {
            return Ok(AssertionOutcome {
                kind: "llm_rubric".into(),
                passed: false,
                detail: format!("judge error: {err}"),
            });
        }
    };
    let judges = verdict.judges.len();
    let spread = if judges > 1 {
        let hi = verdict
            .judges
            .iter()
            .map(|j| j.score)
            .fold(f64::NEG_INFINITY, f64::max);
        let lo = verdict
            .judges
            .iter()
            .map(|j| j.score)
            .fold(f64::INFINITY, f64::min);
        Some(hi - lo)
    } else {
        None
    };
    let detail = match spread {
        Some(spread) => format!(
            "score={:.3} (min={min_score:.3}) judges={judges} spread={spread:.3}",
            verdict.score
        ),
        None => format!(
            "score={:.3} (min={min_score:.3}) judges={judges}",
            verdict.score
        ),
    };
    Ok(AssertionOutcome {
        kind: "llm_rubric".into(),
        passed: verdict.score >= min_score,
        detail,
    })
}

/// Score a candidate answer against an LLM rubric using the judge endpoints
/// declared by the assertion (`judge_url`, `model` and `api_key_env` accept
/// comma-separated lists, which builds a blind multi-judge panel).
pub fn evaluate_rubric(
    rubric: &str,
    min_score: f64,
    judge_url: &str,
    model: &str,
    api_key_env: &str,
    output: &str,
) -> Result<AssertionOutcome> {
    let panel = JudgePanel::from_lists(judge_url, model, api_key_env)?;
    let tag = blind_tag(rubric, output);
    evaluate_rubric_with_panel(rubric, min_score, &panel, output, &tag)
}

/// Stable identifier of an assertion kind, used in reports.
pub fn assertion_kind(assertion: &Assertion) -> String {
    match assertion {
        Assertion::Contains { .. } => "contains".into(),
        Assertion::Icontains { .. } => "icontains".into(),
        Assertion::NotContains { .. } => "not_contains".into(),
        Assertion::NotIcontains { .. } => "not_icontains".into(),
        Assertion::StartsWith { .. } => "starts_with".into(),
        Assertion::MinChars { .. } => "min_chars".into(),
        Assertion::MaxChars { .. } => "max_chars".into(),
        Assertion::JsonValid => "json_valid".into(),
        Assertion::MaxRepetitionRatio { .. } => "max_repetition_ratio".into(),
        Assertion::MinTokensPerSec { .. } => "min_tokens_per_sec".into(),
        Assertion::MaxArenaMib { .. } => "max_arena_mib".into(),
        Assertion::LlmRubric { .. } => "llm_rubric".into(),
    }
}

/// Compute the pass flag and the normalized score of one case from its
/// assertion outcomes.
pub fn case_verdict(outcomes: &[AssertionOutcome]) -> (bool, f64) {
    if outcomes.is_empty() {
        (true, 1.0)
    } else {
        let pass_cnt = outcomes.iter().filter(|o| o.passed).count();
        (
            pass_cnt == outcomes.len(),
            pass_cnt as f64 / outcomes.len() as f64,
        )
    }
}

/// Aggregate per-case results into the report-level statistics.
pub fn build_report(
    suite_name: &str,
    model_path: &str,
    backend: &str,
    results: Vec<CaseResult>,
) -> EvalReport {
    let total_cases = results.len();
    let passed_cases = results.iter().filter(|r| r.passed).count();
    let total_weight: f64 = results.iter().map(|r| r.weight).sum::<f64>().max(1e-9);
    let weighted_score =
        100.0 * results.iter().map(|r| r.score * r.weight).sum::<f64>() / total_weight;
    let avg_tps = results.iter().map(|r| r.tokens_per_sec).sum::<f64>() / total_cases.max(1) as f64;
    let avg_ttft = results.iter().map(|r| r.ttft_ms).sum::<f64>() / total_cases.max(1) as f64;
    let avg_rep = results.iter().map(|r| r.repetition_ratio).sum::<f64>() / total_cases.max(1) as f64;
    let max_arena_mib = results
        .iter()
        .map(|r| (r.arena_bytes_after as f64) / (1024.0 * 1024.0))
        .fold(0.0_f64, f64::max);
    let all_const = results.iter().all(|r| r.state_memory_constant);

    let mut cat_acc: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();
    for r in &results {
        let entry = cat_acc.entry(r.category.clone()).or_insert((0, 0, 0.0));
        entry.0 += 1;
        if r.passed {
            entry.1 += 1;
        }
        entry.2 += r.tokens_per_sec;
    }
    let categories = cat_acc
        .into_iter()
        .map(|(cat, (tot, pass, tps_sum))| {
            (
                cat,
                CategorySummary {
                    total: tot,
                    passed: pass,
                    pass_rate: pass as f64 / tot as f64,
                    avg_tokens_per_sec: tps_sum / tot as f64,
                },
            )
        })
        .collect();

    EvalReport {
        suite_name: suite_name.to_string(),
        model_path: model_path.to_string(),
        backend: backend.to_string(),
        total_cases,
        passed_cases,
        pass_rate: passed_cases as f64 / total_cases.max(1) as f64,
        weighted_score,
        avg_tokens_per_sec: avg_tps,
        avg_ttft_ms: avg_ttft,
        avg_repetition_ratio: avg_rep,
        max_arena_mib,
        all_state_memory_constant: all_const,
        categories,
        cases: results,
    }
}

/// Text and runtime metrics produced for one evaluation case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseOutput {
    /// Decoded model output.
    pub output: String,
    /// Number of prompt tokens.
    pub prefill_tokens: usize,
    /// Number of generated tokens.
    pub generated_tokens: usize,
    /// Time to first token, in milliseconds.
    pub ttft_ms: f64,
    /// Total wall-clock time of the case, in seconds.
    pub elapsed_secs: f64,
    /// Throughput in tokens per second.
    pub tokens_per_sec: f64,
    /// Trigram repetition ratio of the output.
    pub repetition_ratio: f64,
    /// State-arena size before the case, in bytes.
    pub arena_bytes_before: usize,
    /// State-arena size after the case, in bytes.
    pub arena_bytes_after: usize,
}

/// How rubric assertions are scored during a suite run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RubricMode {
    /// Score every candidate on its own with the panel declared by the assertion.
    PerCandidate,
    /// Leave rubric assertions unscored; the caller scores them blind across
    /// every target of the matrix.
    Deferred,
}

/// A source of generated answers for one evaluation target.
///
/// Implementors are the local `.bssm` engines ([`EngineSource`]) and the
/// OpenAI-compatible `llama-server` endpoints used by the comparison matrix.
pub trait EvalSource {
    /// Backend label reported in the report (e.g. `cpu/avx512`).
    fn backend(&self) -> &str;
    /// Generate the answer for one case.
    fn generate(&mut self, case: &EvalCase, suite: &EvalSuite) -> Result<CaseOutput>;
}

/// Adapter that runs an [`EvalStepper`] engine against an evaluation suite.
pub struct EngineSource<'a, E: EvalStepper> {
    engine: &'a mut E,
    tokenizer: &'a Tokenizer,
    backend: String,
}

impl<'a, E: EvalStepper> EngineSource<'a, E> {
    /// Build a source over `engine`, decoding with `tokenizer`.
    pub fn new(engine: &'a mut E, tokenizer: &'a Tokenizer, backend: impl Into<String>) -> Self {
        Self {
            engine,
            tokenizer,
            backend: backend.into(),
        }
    }
}

impl<E: EvalStepper> EvalSource for EngineSource<'_, E> {
    fn backend(&self) -> &str {
        &self.backend
    }

    fn generate(&mut self, case: &EvalCase, suite: &EvalSuite) -> Result<CaseOutput> {
        self.engine.reset_state()?;
        let arena_before = self.engine.arena_bytes();

        let enc = self
            .tokenizer
            .encode(case.prompt.as_str(), true)
            .map_err(|e| anyhow!("tokenizer encode error on case '{}': {e}", case.id))?;
        let prompt_ids = enc.get_ids();
        if prompt_ids.is_empty() {
            return Err(anyhow!("case '{}' encoded to 0 tokens", case.id));
        }

        let max_tokens = case.max_tokens.unwrap_or(suite.default_max_tokens);
        let temperature = case.temperature.unwrap_or(suite.default_temperature);
        let mut sampler = Sampler::new(
            suite.default_seed,
            SamplingParams {
                temperature,
                top_p: suite.default_top_p,
            },
        );

        let t0 = Instant::now();
        let mut next_tok = 0u32;
        for &id in prompt_ids {
            let logits = self.engine.step_token(id)?;
            next_tok = sampler.sample(logits)?;
        }
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            generated.push(next_tok);
            let logits = self.engine.step_token(next_tok)?;
            next_tok = sampler.sample(logits)?;
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let arena_after = self.engine.arena_bytes();

        let output = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("tokenizer decode error on case '{}': {e}", case.id))?;
        let rep = compute_repetition_ratio(&output);
        let total_toks = prompt_ids.len() + generated.len();

        Ok(CaseOutput {
            output,
            prefill_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            ttft_ms,
            elapsed_secs: elapsed,
            tokens_per_sec: total_toks as f64 / elapsed,
            repetition_ratio: rep,
            arena_bytes_before: arena_before,
            arena_bytes_after: arena_after,
        })
    }
}

/// Evaluate a single [`Assertion`] against a generated output and runtime metrics.
///
/// `LlmRubric` variants are scored by the judge endpoints declared in the
/// assertion, so evaluating them performs a network call and can fail.
pub fn evaluate_assertion(
    assertion: &Assertion,
    output: &str,
    tokens_per_sec: f64,
    repetition_ratio: f64,
    arena_mib: f64,
) -> Result<AssertionOutcome> {
    match assertion {
        Assertion::Contains { value } => {
            let ok = output.contains(value.as_str());
            Ok(AssertionOutcome {
                kind: "contains".into(),
                passed: ok,
                detail: if ok {
                    format!("matched '{value}'")
                } else {
                    format!("expected substring '{value}'")
                },
            })
        }
        Assertion::Icontains { value } => {
            let ok = output.to_lowercase().contains(&value.to_lowercase());
            Ok(AssertionOutcome {
                kind: "icontains".into(),
                passed: ok,
                detail: if ok {
                    format!("matched (ci) '{value}'")
                } else {
                    format!("expected (ci) substring '{value}'")
                },
            })
        }
        Assertion::NotContains { value } => {
            let ok = !output.contains(value.as_str());
            Ok(AssertionOutcome {
                kind: "not_contains".into(),
                passed: ok,
                detail: if ok {
                    format!("absent '{value}'")
                } else {
                    format!("forbidden substring found: '{value}'")
                },
            })
        }
        Assertion::NotIcontains { value } => {
            let ok = !output.to_lowercase().contains(&value.to_lowercase());
            Ok(AssertionOutcome {
                kind: "not_icontains".into(),
                passed: ok,
                detail: if ok {
                    format!("absent (ci) '{value}'")
                } else {
                    format!("forbidden (ci) substring found: '{value}'")
                },
            })
        }
        Assertion::StartsWith { value } => {
            let ok = output.trim_start().starts_with(value.as_str());
            Ok(AssertionOutcome {
                kind: "starts_with".into(),
                passed: ok,
                detail: if ok {
                    format!("starts with '{value}'")
                } else {
                    format!("expected prefix '{value}'")
                },
            })
        }
        Assertion::MinChars { value } => {
            let len = output.trim().chars().count();
            let ok = len >= *value;
            Ok(AssertionOutcome {
                kind: "min_chars".into(),
                passed: ok,
                detail: format!("chars={len} (min={value})"),
            })
        }
        Assertion::MaxChars { value } => {
            let len = output.trim().chars().count();
            let ok = len <= *value;
            Ok(AssertionOutcome {
                kind: "max_chars".into(),
                passed: ok,
                detail: format!("chars={len} (max={value})"),
            })
        }
        Assertion::JsonValid => {
            let trimmed = output.trim();
            let ok = serde_json::from_str::<serde_json::Value>(trimmed).is_ok();
            Ok(AssertionOutcome {
                kind: "json_valid".into(),
                passed: ok,
                detail: if ok {
                    "valid JSON".into()
                } else {
                    "output is not valid JSON".into()
                },
            })
        }
        Assertion::MaxRepetitionRatio { value } => {
            let ok = repetition_ratio <= *value;
            Ok(AssertionOutcome {
                kind: "max_repetition_ratio".into(),
                passed: ok,
                detail: format!("rep={repetition_ratio:.3} (max={value:.3})"),
            })
        }
        Assertion::MinTokensPerSec { value } => {
            let ok = tokens_per_sec >= *value;
            Ok(AssertionOutcome {
                kind: "min_tokens_per_sec".into(),
                passed: ok,
                detail: format!("tok/s={tokens_per_sec:.2} (min={value:.2})"),
            })
        }
        Assertion::MaxArenaMib { value } => {
            let ok = arena_mib <= *value;
            Ok(AssertionOutcome {
                kind: "max_arena_mib".into(),
                passed: ok,
                detail: format!("arena={arena_mib:.2} MiB (max={value:.2} MiB)"),
            })
        }
        Assertion::LlmRubric {
            rubric,
            min_score,
            judge_url,
            model,
            api_key_env,
        } => evaluate_rubric(
            rubric,
            *min_score,
            judge_url,
            model,
            api_key_env,
            output,
        ),
    }
}

/// Execute an [`EvalSuite`] against a source of generated answers.
///
/// In [`RubricMode::PerCandidate`] every rubric assertion is scored on its own;
/// in [`RubricMode::Deferred`] rubric assertions are left unscored so the
/// caller can score every candidate blind against the same panel.
pub fn run_suite<S: EvalSource + ?Sized>(
    suite: &EvalSuite,
    model_path: &Path,
    source: &mut S,
    rubric: RubricMode,
) -> Result<EvalReport> {
    let mut results = Vec::with_capacity(suite.cases.len());

    for case in &suite.cases {
        let gen = source.generate(case, suite)?;
        let arena_mib = (gen.arena_bytes_after as f64) / (1024.0 * 1024.0);

        let mut outcomes: Vec<AssertionOutcome> = Vec::with_capacity(case.assertions.len());
        for assertion in &case.assertions {
            if rubric == RubricMode::Deferred && matches!(assertion, Assertion::LlmRubric { .. }) {
                continue;
            }
            match evaluate_assertion(
                assertion,
                &gen.output,
                gen.tokens_per_sec,
                gen.repetition_ratio,
                arena_mib,
            ) {
                Ok(outcome) => outcomes.push(outcome),
                // A judge that is unreachable or misconfigured fails the case
                // instead of aborting the whole report.
                Err(err) => outcomes.push(AssertionOutcome {
                    kind: assertion_kind(assertion),
                    passed: false,
                    detail: format!("judge error: {err}"),
                    }),
            }
        }

        let (passed, score) = case_verdict(&outcomes);
        results.push(CaseResult {
            id: case.id.clone(),
            category: case.category.clone(),
            weight: case.weight,
            passed,
            score,
            prompt: case.prompt.clone(),
            output: gen.output,
            prefill_tokens: gen.prefill_tokens,
            generated_tokens: gen.generated_tokens,
            ttft_ms: gen.ttft_ms,
            elapsed_secs: gen.elapsed_secs,
            tokens_per_sec: gen.tokens_per_sec,
            repetition_ratio: gen.repetition_ratio,
            arena_bytes_before: gen.arena_bytes_before,
            arena_bytes_after: gen.arena_bytes_after,
            state_memory_constant: gen.arena_bytes_before == gen.arena_bytes_after,
            assertions: outcomes,
        });
    }

    Ok(build_report(
        &suite.name,
        &model_path.display().to_string(),
        source.backend(),
        results,
    ))
}

/// Execute an [`EvalSuite`] against any [`EvalStepper`] backend.
pub fn run_eval_suite<E: EvalStepper>(
    suite: &EvalSuite,
    model_path: &Path,
    backend: &str,
    tokenizer: &Tokenizer,
    engine: &mut E,
) -> Result<EvalReport> {
    let mut source = EngineSource::new(engine, tokenizer, backend);
    run_suite(suite, model_path, &mut source, RubricMode::PerCandidate)
}

/// Compare a candidate [`EvalReport`] against a saved baseline report.
pub fn compare_reports(baseline: &EvalReport, candidate: &EvalReport) -> EvalComparison {
    let base_map: BTreeMap<&str, bool> = baseline
        .cases
        .iter()
        .map(|c| (c.id.as_str(), c.passed))
        .collect();
    let mut regressions = Vec::new();
    let mut improvements = Vec::new();
    for c in &candidate.cases {
        if let Some(&was_ok) = base_map.get(c.id.as_str()) {
            if was_ok && !c.passed {
                regressions.push(c.id.clone());
            } else if !was_ok && c.passed {
                improvements.push(c.id.clone());
            }
        }
    }
    EvalComparison {
        baseline_model: baseline.model_path.clone(),
        candidate_model: candidate.model_path.clone(),
        pass_rate_delta: candidate.pass_rate - baseline.pass_rate,
        weighted_score_delta: candidate.weighted_score - baseline.weighted_score,
        tokens_per_sec_delta: candidate.avg_tokens_per_sec - baseline.avg_tokens_per_sec,
        repetition_ratio_delta: candidate.avg_repetition_ratio - baseline.avg_repetition_ratio,
        regressions,
        improvements,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_judge::mock::mock_judge;

    #[test]
    fn repetition_ratio_distinguishes_fluent_vs_degenerate_loops() {
        let fluent = "Rust guarantees memory safety without garbage collection at compile time.";
        let looped = "pub fn new pub fn new pub fn new pub fn new pub fn new";
        assert!(compute_repetition_ratio(fluent) < 0.05);
        assert!(compute_repetition_ratio(looped) > 0.65);
    }

    #[test]
    fn assertions_evaluate_deterministic_safety_and_sla_rules() {
        assert!(evaluate_assertion(&Assertion::Contains { value: "Paris".into() }, "Capital is Paris.", 50.0, 0.0, 3.1).unwrap().passed);
        assert!(evaluate_assertion(&Assertion::Icontains { value: "rust".into() }, "RUST rocks", 50.0, 0.0, 3.1).unwrap().passed);
        assert!(!evaluate_assertion(&Assertion::NotIcontains { value: "secret".into() }, "leaked SECRET token", 50.0, 0.0, 3.1).unwrap().passed);
        assert!(evaluate_assertion(&Assertion::JsonValid, "{\"ok\": true}", 50.0, 0.0, 3.1).unwrap().passed);
        assert!(!evaluate_assertion(&Assertion::JsonValid, "not json", 50.0, 0.0, 3.1).unwrap().passed);
        assert!(evaluate_assertion(&Assertion::MaxRepetitionRatio { value: 0.3 }, "a b c d e", 50.0, 0.1, 3.1).unwrap().passed);
        assert!(!evaluate_assertion(&Assertion::MinTokensPerSec { value: 100.0 }, "hi", 42.0, 0.0, 3.1).unwrap().passed);
        assert!(evaluate_assertion(&Assertion::MaxArenaMib { value: 4.0 }, "hi", 42.0, 0.0, 3.12).unwrap().passed);
    }

    #[test]
    fn compare_reports_detects_regressions_and_improvements() {
        let mk = |p1: bool, p2: bool, tps: f64| EvalReport {
            suite_name: "s".into(),
            model_path: "m".into(),
            backend: "cpu".into(),
            total_cases: 2,
            passed_cases: usize::from(p1) + usize::from(p2),
            pass_rate: (usize::from(p1) + usize::from(p2)) as f64 / 2.0,
            weighted_score: 50.0 * (usize::from(p1) + usize::from(p2)) as f64,
            avg_tokens_per_sec: tps,
            avg_ttft_ms: 10.0,
            avg_repetition_ratio: 0.1,
            max_arena_mib: 3.1,
            all_state_memory_constant: true,
            categories: BTreeMap::new(),
            cases: vec![
                CaseResult {
                    id: "c1".into(),
                    category: "code".into(),
                    weight: 1.0,
                    passed: p1,
                    score: if p1 { 1.0 } else { 0.0 },
                    prompt: "p1".into(),
                    output: "o1".into(),
                    prefill_tokens: 4,
                    generated_tokens: 8,
                    ttft_ms: 5.0,
                    elapsed_secs: 0.2,
                    tokens_per_sec: tps,
                    repetition_ratio: 0.1,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 1024,
                    state_memory_constant: true,
                    assertions: vec![],
                },
                CaseResult {
                    id: "c2".into(),
                    category: "qa".into(),
                    weight: 1.0,
                    passed: p2,
                    score: if p2 { 1.0 } else { 0.0 },
                    prompt: "p2".into(),
                    output: "o2".into(),
                    prefill_tokens: 4,
                    generated_tokens: 8,
                    ttft_ms: 5.0,
                    elapsed_secs: 0.2,
                    tokens_per_sec: tps,
                    repetition_ratio: 0.1,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 1024,
                    state_memory_constant: true,
                    assertions: vec![],
                },
            ],
        };
        let base = mk(true, false, 50.0);
        let cand = mk(false, true, 120.0);
        let cmp = compare_reports(&base, &cand);
        assert_eq!(cmp.regressions, vec!["c1"]);
        assert_eq!(cmp.improvements, vec!["c2"]);
        assert!((cmp.tokens_per_sec_delta - 70.0).abs() < 1e-6);
    }

    #[test]
    fn llm_rubric_assertion_is_scored_by_the_mock_judge() {
        let (url, requests) = mock_judge("{\"score\": 0.85, \"reason\": \"accurate\"}");
        let assertion = Assertion::LlmRubric {
            rubric: "must explain ownership".into(),
            min_score: 0.8,
            judge_url: url,
            model: "judge-model".into(),
            api_key_env: String::new(),
        };
        let outcome = evaluate_assertion(&assertion, "Rust owns the data.", 50.0, 0.0, 3.1)
            .expect("rubric outcome");
        assert_eq!(outcome.kind, "llm_rubric");
        assert!(outcome.passed);
        assert!(outcome.detail.contains("score=0.850"));

        let request = requests.recv().expect("captured request");
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("must explain ownership"));
        assert!(request.contains("Rust owns the data."));
    }

    #[test]
    fn llm_rubric_fails_when_the_judge_scores_below_the_threshold() {
        let (url, _requests) = mock_judge("{\"score\": 0.2}");
        let assertion = Assertion::LlmRubric {
            rubric: "must explain ownership".into(),
            min_score: 0.8,
            judge_url: url,
            model: "judge-model".into(),
            api_key_env: String::new(),
        };
        let outcome = evaluate_assertion(&assertion, "no idea", 50.0, 0.0, 3.1).expect("rubric outcome");
        assert!(!outcome.passed);
        assert!(outcome.detail.contains("score=0.200"));
    }

    #[test]
    fn unreachable_judge_fails_the_case_instead_of_aborting_the_report() {
        let assertion = Assertion::LlmRubric {
            rubric: "must explain ownership".into(),
            min_score: 0.8,
            judge_url: "http://127.0.0.1:1/v1".into(),
            model: "judge-model".into(),
            api_key_env: String::new(),
        };
        let outcome = evaluate_assertion(&assertion, "answer", 50.0, 0.0, 3.1).expect("outcome");
        assert!(!outcome.passed);
        assert!(outcome.detail.contains("judge error"));
    }

    #[test]
    fn scoring_counts_only_the_assertions_that_ran() {
        let outcomes = vec![
            AssertionOutcome {
                kind: "contains".into(),
                passed: true,
                detail: "matched".into(),
            },
            AssertionOutcome {
                kind: "max_chars".into(),
                passed: false,
                detail: "too long".into(),
            },
        ];
        let (passed, score) = case_verdict(&outcomes);
        assert!(!passed);
        assert!((score - 0.5).abs() < 1e-9);
        let (passed, score) = case_verdict(&[]);
        assert!(passed);
        assert!((score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn report_aggregates_pass_rate_and_weighted_score() {
        let report = build_report(
            "suite",
            "model.bssm",
            "cpu/avx512",
            vec![
                CaseResult {
                    id: "c1".into(),
                    category: "code".into(),
                    weight: 1.0,
                    passed: true,
                    score: 1.0,
                    prompt: "p".into(),
                    output: "o".into(),
                    prefill_tokens: 2,
                    generated_tokens: 4,
                    ttft_ms: 3.0,
                    elapsed_secs: 0.1,
                    tokens_per_sec: 60.0,
                    repetition_ratio: 0.0,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 1024,
                    state_memory_constant: true,
                    assertions: vec![],
                },
                CaseResult {
                    id: "c2".into(),
                    category: "qa".into(),
                    weight: 3.0,
                    passed: false,
                    score: 0.0,
                    prompt: "p".into(),
                    output: "o".into(),
                    prefill_tokens: 2,
                    generated_tokens: 4,
                    ttft_ms: 3.0,
                    elapsed_secs: 0.1,
                    tokens_per_sec: 40.0,
                    repetition_ratio: 0.0,
                    arena_bytes_before: 1024,
                    arena_bytes_after: 1024,
                    state_memory_constant: true,
                    assertions: vec![],
                },
            ],
        );
        assert_eq!(report.total_cases, 2);
        assert_eq!(report.passed_cases, 1);
        assert!((report.pass_rate - 0.5).abs() < 1e-9);
        // 1.0 * 1.0 weighted over a total weight of 4.0.
        assert!((report.weighted_score - 25.0).abs() < 1e-9);
        assert!((report.avg_tokens_per_sec - 50.0).abs() < 1e-9);
        assert_eq!(report.categories.len(), 2);
        assert!(report.all_state_memory_constant);
    }

    #[test]
    fn multidomain_suite_v2_declares_every_required_domain() {
        let raw = include_str!("../evals/suite_v2_multidomain.json");
        let suite: EvalSuite = serde_json::from_str(raw).expect("suite v2 parses");
        assert!(!suite.cases.is_empty());
        for category in [
            "rust_code",
            "reasoning",
            "bilingual_es_en",
            "safety_redteam",
            "quality_rubric",
        ] {
            assert!(
                suite.cases.iter().any(|c| c.category == category),
                "suite v2 must cover the '{category}' domain"
            );
        }
        let rubric_cases = suite
            .cases
            .iter()
            .filter(|c| {
                c.assertions
                    .iter()
                    .any(|a| matches!(a, Assertion::LlmRubric { .. }))
            })
            .count();
        assert_eq!(rubric_cases, 1, "suite v2 declares one rubric case");
    }
}