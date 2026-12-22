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

/// Evaluate a single [`Assertion`] against a generated output and runtime metrics.
pub fn evaluate_assertion(
    assertion: &Assertion,
    output: &str,
    tokens_per_sec: f64,
    repetition_ratio: f64,
    arena_mib: f64,
) -> AssertionOutcome {
    match assertion {
        Assertion::Contains { value } => {
            let ok = output.contains(value.as_str());
            AssertionOutcome {
                kind: "contains".into(),
                passed: ok,
                detail: if ok {
                    format!("matched '{value}'")
                } else {
                    format!("expected substring '{value}'")
                },
            }
        }
        Assertion::Icontains { value } => {
            let ok = output.to_lowercase().contains(&value.to_lowercase());
            AssertionOutcome {
                kind: "icontains".into(),
                passed: ok,
                detail: if ok {
                    format!("matched (ci) '{value}'")
                } else {
                    format!("expected (ci) substring '{value}'")
                },
            }
        }
        Assertion::NotContains { value } => {
            let ok = !output.contains(value.as_str());
            AssertionOutcome {
                kind: "not_contains".into(),
                passed: ok,
                detail: if ok {
                    format!("absent '{value}'")
                } else {
                    format!("forbidden substring found: '{value}'")
                },
            }
        }
        Assertion::NotIcontains { value } => {
            let ok = !output.to_lowercase().contains(&value.to_lowercase());
            AssertionOutcome {
                kind: "not_icontains".into(),
                passed: ok,
                detail: if ok {
                    format!("absent (ci) '{value}'")
                } else {
                    format!("forbidden (ci) substring found: '{value}'")
                },
            }
        }
        Assertion::StartsWith { value } => {
            let ok = output.trim_start().starts_with(value.as_str());
            AssertionOutcome {
                kind: "starts_with".into(),
                passed: ok,
                detail: if ok {
                    format!("starts with '{value}'")
                } else {
                    format!("expected prefix '{value}'")
                },
            }
        }
        Assertion::MinChars { value } => {
            let len = output.trim().chars().count();
            let ok = len >= *value;
            AssertionOutcome {
                kind: "min_chars".into(),
                passed: ok,
                detail: format!("chars={len} (min={value})"),
            }
        }
        Assertion::MaxChars { value } => {
            let len = output.trim().chars().count();
            let ok = len <= *value;
            AssertionOutcome {
                kind: "max_chars".into(),
                passed: ok,
                detail: format!("chars={len} (max={value})"),
            }
        }
        Assertion::JsonValid => {
            let trimmed = output.trim();
            let ok = serde_json::from_str::<serde_json::Value>(trimmed).is_ok();
            AssertionOutcome {
                kind: "json_valid".into(),
                passed: ok,
                detail: if ok {
                    "valid JSON".into()
                } else {
                    "output is not valid JSON".into()
                },
            }
        }
        Assertion::MaxRepetitionRatio { value } => {
            let ok = repetition_ratio <= *value;
            AssertionOutcome {
                kind: "max_repetition_ratio".into(),
                passed: ok,
                detail: format!("rep={repetition_ratio:.3} (max={value:.3})"),
            }
        }
        Assertion::MinTokensPerSec { value } => {
            let ok = tokens_per_sec >= *value;
            AssertionOutcome {
                kind: "min_tokens_per_sec".into(),
                passed: ok,
                detail: format!("tok/s={tokens_per_sec:.2} (min={value:.2})"),
            }
        }
        Assertion::MaxArenaMib { value } => {
            let ok = arena_mib <= *value;
            AssertionOutcome {
                kind: "max_arena_mib".into(),
                passed: ok,
                detail: format!("arena={arena_mib:.2} MiB (max={value:.2} MiB)"),
            }
        }
    }
}

/// Execute an [`EvalSuite`] against any [`EvalStepper`] backend.
pub fn run_eval_suite<E: EvalStepper>(
    suite: &EvalSuite,
    model_path: &Path,
    backend: &str,
    tokenizer: &Tokenizer,
    engine: &mut E,
) -> Result<EvalReport> {
    let mut results = Vec::with_capacity(suite.cases.len());
    let mut cat_acc: BTreeMap<String, (usize, usize, f64)> = BTreeMap::new();

    for case in &suite.cases {
        engine.reset_state()?;
        let arena_before = engine.arena_bytes();

        let enc = tokenizer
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
            let logits = engine.step_token(id)?;
            next_tok = sampler.sample(logits)?;
        }
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            generated.push(next_tok);
            let logits = engine.step_token(next_tok)?;
            next_tok = sampler.sample(logits)?;
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let arena_after = engine.arena_bytes();
        let arena_mib = (arena_after as f64) / (1024.0 * 1024.0);
        let total_toks = prompt_ids.len() + generated.len();
        let tps = total_toks as f64 / elapsed;

        let output = tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("tokenizer decode error on case '{}': {e}", case.id))?;
        let rep = compute_repetition_ratio(&output);

        let outcomes: Vec<AssertionOutcome> = case
            .assertions
            .iter()
            .map(|a| evaluate_assertion(a, &output, tps, rep, arena_mib))
            .collect();

        let (passed, score) = if outcomes.is_empty() {
            (true, 1.0)
        } else {
            let pass_cnt = outcomes.iter().filter(|o| o.passed).count();
            (pass_cnt == outcomes.len(), pass_cnt as f64 / outcomes.len() as f64)
        };

        let entry = cat_acc.entry(case.category.clone()).or_insert((0, 0, 0.0));
        entry.0 += 1;
        if passed {
            entry.1 += 1;
        }
        entry.2 += tps;

        results.push(CaseResult {
            id: case.id.clone(),
            category: case.category.clone(),
            weight: case.weight,
            passed,
            score,
            prompt: case.prompt.clone(),
            output,
            prefill_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            ttft_ms,
            elapsed_secs: elapsed,
            tokens_per_sec: tps,
            repetition_ratio: rep,
            arena_bytes_before: arena_before,
            arena_bytes_after: arena_after,
            state_memory_constant: arena_before == arena_after,
            assertions: outcomes,
        });
    }

    let total_cases = results.len();
    let passed_cases = results.iter().filter(|r| r.passed).count();
    let total_weight: f64 = results.iter().map(|r| r.weight).sum::<f64>().max(1e-9);
    let weighted_score =
        100.0 * results.iter().map(|r| r.score * r.weight).sum::<f64>() / total_weight;
    let avg_tps = results.iter().map(|r| r.tokens_per_sec).sum::<f64>() / total_cases as f64;
    let avg_ttft = results.iter().map(|r| r.ttft_ms).sum::<f64>() / total_cases as f64;
    let avg_rep = results.iter().map(|r| r.repetition_ratio).sum::<f64>() / total_cases as f64;
    let max_arena_mib = results
        .iter()
        .map(|r| (r.arena_bytes_after as f64) / (1024.0 * 1024.0))
        .fold(0.0_f64, f64::max);
    let all_const = results.iter().all(|r| r.state_memory_constant);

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

    Ok(EvalReport {
        suite_name: suite.name.clone(),
        model_path: model_path.display().to_string(),
        backend: backend.to_string(),
        total_cases,
        passed_cases,
        pass_rate: passed_cases as f64 / total_cases as f64,
        weighted_score,
        avg_tokens_per_sec: avg_tps,
        avg_ttft_ms: avg_ttft,
        avg_repetition_ratio: avg_rep,
        max_arena_mib,
        all_state_memory_constant: all_const,
        categories,
        cases: results,
    })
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

    #[test]
    fn repetition_ratio_distinguishes_fluent_vs_degenerate_loops() {
        let fluent = "Rust guarantees memory safety without garbage collection at compile time.";
        let looped = "pub fn new pub fn new pub fn new pub fn new pub fn new";
        assert!(compute_repetition_ratio(fluent) < 0.05);
        assert!(compute_repetition_ratio(looped) > 0.65);
    }

    #[test]
    fn assertions_evaluate_deterministic_safety_and_sla_rules() {
        assert!(evaluate_assertion(&Assertion::Contains { value: "Paris".into() }, "Capital is Paris.", 50.0, 0.0, 3.1).passed);
        assert!(evaluate_assertion(&Assertion::Icontains { value: "rust".into() }, "RUST rocks", 50.0, 0.0, 3.1).passed);
        assert!(!evaluate_assertion(&Assertion::NotIcontains { value: "secret".into() }, "leaked SECRET token", 50.0, 0.0, 3.1).passed);
        assert!(evaluate_assertion(&Assertion::JsonValid, "{\"ok\": true}", 50.0, 0.0, 3.1).passed);
        assert!(!evaluate_assertion(&Assertion::JsonValid, "not json", 50.0, 0.0, 3.1).passed);
        assert!(evaluate_assertion(&Assertion::MaxRepetitionRatio { value: 0.3 }, "a b c d e", 50.0, 0.1, 3.1).passed);
        assert!(!evaluate_assertion(&Assertion::MinTokensPerSec { value: 100.0 }, "hi", 42.0, 0.0, 3.1).passed);
        assert!(evaluate_assertion(&Assertion::MaxArenaMib { value: 4.0 }, "hi", 42.0, 0.0, 3.12).passed);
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
}
