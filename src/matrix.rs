//! Blind cross-system comparison matrix for `bgustssm eval --matrix`.
//!
//! The matrix evaluates one declarative suite against several targets — local
//! `.bssm` engines (CPU SIMD or CUDA) and OpenAI-compatible `llama-server`
//! endpoints — and renders a comparative table in JSON and Markdown.
//!
//! Every target answers the same cases, so the outputs are directly
//! comparable. When the suite declares an `llm_rubric` assertion, the answers
//! are scored by a **blind cross-judge**: the rubric assertions stay unscored
//! while each target runs, and afterwards every judge of the panel scores one
//! candidate at a time, labelled with an opaque tag derived from a hash of the
//! rubric and the answer. The judge therefore never learns which system
//! produced the answer, nor the position of the candidate in the matrix, and
//! the scores of every judge are averaged.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::eval::{
    build_report, case_verdict, Assertion, AssertionOutcome, CaseOutput, CaseResult, EvalCase,
    EvalReport, EvalSource, EvalSuite, RubricMode,
};
use crate::llm_judge::{blind_tag, chat_completion, JudgePanel};

/// One target of the comparison matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MatrixTarget {
    /// A local `.bssm` model executed by the in-process engine.
    Bssm {
        /// Label used in the comparative table.
        name: String,
        /// Path to the `.bssm` weight container.
        model: PathBuf,
        /// Path to the Hugging Face `tokenizer.json`.
        tokenizer: PathBuf,
        /// Execution backend: `cpu` (SIMD) or `cuda` (Mega-Kernel). When
        /// omitted, the backend selected on the command line is used.
        #[serde(default)]
        device: Option<String>,
    },
    /// An OpenAI-compatible `llama-server` endpoint.
    LlamaServer {
        /// Label used in the comparative table.
        name: String,
        /// Base URL of the endpoint (e.g. `http://127.0.0.1:8080`).
        url: String,
        /// Model id requested from the endpoint.
        model: String,
        /// Name of the environment variable holding the API key (may be empty).
        #[serde(default)]
        api_key_env: String,
    },
}

/// Label of a matrix target.
pub fn target_name(target: &MatrixTarget) -> String {
    match target {
        MatrixTarget::Bssm { name, .. } => name.clone(),
        MatrixTarget::LlamaServer { name, .. } => name.clone(),
    }
}

/// Kind of a matrix target, as reported in the comparative table.
pub fn target_kind(target: &MatrixTarget) -> &'static str {
    match target {
        MatrixTarget::Bssm { .. } => "bssm",
        MatrixTarget::LlamaServer { .. } => "llama_server",
    }
}

/// Declarative description of a comparison matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixSpec {
    /// Label of the matrix.
    pub name: String,
    /// Optional description.
    #[serde(default)]
    pub description: String,
    /// Targets compared by the matrix. The suite is selected with `--suite`.
    pub targets: Vec<MatrixTarget>,
}

impl MatrixSpec {
    /// Load and validate a matrix specification from JSON.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("failed to read matrix spec {}: {e}", path.display()))?;
        let spec: Self = serde_json::from_str(&raw)
            .map_err(|e| anyhow!("failed to parse matrix spec JSON {}: {e}", path.display()))?;
        if spec.targets.is_empty() {
            bail!("matrix spec '{}' contains zero targets", spec.name);
        }
        Ok(spec)
    }
}

/// Comparative row of the matrix, one per target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixRow {
    /// Label of the target.
    pub target: String,
    /// Kind of the target: `bssm` or `llama_server`.
    pub kind: String,
    /// Backend label of the target.
    pub backend: String,
    /// Number of evaluated cases.
    pub total_cases: usize,
    /// Number of passing cases.
    pub passed_cases: usize,
    /// Fraction of passing cases.
    pub pass_rate: f64,
    /// Weighted score in `[0.0, 100.0]`.
    pub weighted_score: f64,
    /// Average throughput in tokens per second.
    pub avg_tokens_per_sec: f64,
    /// Average time to first token, in milliseconds.
    pub avg_ttft_ms: f64,
    /// Average trigram repetition ratio.
    pub avg_repetition_ratio: f64,
    /// Mean blind cross-judge score, when the suite declares a rubric.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_score: Option<f64>,
}

/// Per-category breakdown of one matrix target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixCategory {
    /// Category name.
    pub category: String,
    /// Number of cases in the category.
    pub total: usize,
    /// Number of passing cases in the category.
    pub passed: usize,
    /// Fraction of passing cases in the category.
    pub pass_rate: f64,
    /// Mean blind cross-judge score of the category.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_score: Option<f64>,
}

/// Blind judge verdict of one case of one target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeCaseScore {
    /// Case identifier.
    pub case_id: String,
    /// Aggregated score in `[0.0, 1.0]`.
    pub score: f64,
    /// Minimum score required by the rubric of the case.
    pub min_score: f64,
    /// Per-judge scores.
    pub judges: Vec<f64>,
}

/// Full comparative report of a matrix run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixReport {
    /// Label of the matrix.
    pub matrix_name: String,
    /// Name of the evaluated suite.
    pub suite_name: String,
    /// Comparative rows, one per target.
    pub rows: Vec<MatrixRow>,
    /// Per-category breakdown, one entry per target.
    pub categories: BTreeMap<String, Vec<MatrixCategory>>,
    /// Per-case blind judge scores, keyed by target name.
    pub judge_scores: BTreeMap<String, Vec<JudgeCaseScore>>,
    /// Markdown rendering of the comparative table.
    pub markdown: String,
}

/// The rubric configuration declared by the `llm_rubric` assertion of a case.
struct RubricSpec<'a> {
    rubric: &'a str,
    min_score: f64,
    panel: JudgePanel,
}

/// Rubric configuration of a case, when it declares an `llm_rubric` assertion.
fn rubric_spec(case: &EvalCase) -> Result<Option<RubricSpec<'_>>> {
    for assertion in &case.assertions {
        if let Assertion::LlmRubric {
            rubric,
            min_score,
            judge_url,
            model,
            api_key_env,
        } = assertion
        {
            let panel = JudgePanel::from_lists(judge_url, model, api_key_env)?;
            return Ok(Some(RubricSpec {
                rubric,
                min_score: *min_score,
                panel,
            }));
        }
    }
    Ok(None)
}

/// Score every answer of every target with the blind cross-judge panel.
///
/// Returns, per target and per case, the aggregated score and the individual
/// judge scores.
fn cross_judge(
    suite: &EvalSuite,
    targets: &[MatrixTarget],
    reports: &[EvalReport],
) -> Result<BTreeMap<String, Vec<JudgeCaseScore>>> {
    let mut scores: BTreeMap<String, Vec<JudgeCaseScore>> = BTreeMap::new();
    for (target_idx, target) in targets.iter().enumerate() {
        let report = reports
            .get(target_idx)
            .ok_or_else(|| anyhow!("missing report for target '{}'", target_name(target)))?;
        let mut per_case: Vec<JudgeCaseScore> = Vec::with_capacity(report.cases.len());
        for case_result in &report.cases {
            let case = suite
                .cases
                .iter()
                .find(|c| c.id == case_result.id)
                .ok_or_else(|| anyhow!("case '{}' not found in the suite", case_result.id))?;
            let Some(spec) = rubric_spec(case)? else {
                continue;
            };
            // The tag is opaque and derived from the answer alone, so the
            // judge cannot infer which target produced it.
            let tag = blind_tag(spec.rubric, &case_result.output);
            let verdict = spec.panel.score(spec.rubric, &case_result.output, &tag)?;
            per_case.push(JudgeCaseScore {
                case_id: case_result.id.clone(),
                score: verdict.score,
                min_score: spec.min_score,
                judges: verdict.judges.iter().map(|j| j.score).collect(),
            });
        }
        scores.insert(target_name(target), per_case);
    }
    Ok(scores)
}

/// Fold the blind judge scores of one target into its case results.
fn merge_scores(cases: &mut [CaseResult], scores: &[JudgeCaseScore]) {
    for case in cases.iter_mut() {
        let Some(entry) = scores.iter().find(|s| s.case_id == case.id) else {
            continue;
        };
        case.assertions.push(AssertionOutcome {
            kind: "llm_rubric".into(),
            passed: entry.score >= entry.min_score,
            detail: format!(
                "score={:.3} (min={:.3}) judges={} blind=cross-judge",
                entry.score,
                entry.min_score,
                entry.judges.len()
            ),
        });
        let (passed, score) = case_verdict(&case.assertions);
        case.passed = passed;
        case.score = score;
    }
}

/// Compute the mean judge score of a target, when the suite declares a rubric.
fn mean_judge_score(scores: &[JudgeCaseScore]) -> Option<f64> {
    if scores.is_empty() {
        return None;
    }
    Some(scores.iter().map(|s| s.score).sum::<f64>() / scores.len() as f64)
}

/// Compute the mean judge score of one category of a target.
fn category_judge_score(
    scores: &[JudgeCaseScore],
    cases: &[CaseResult],
    category: &str,
) -> Option<f64> {
    let mut total = 0.0;
    let mut count = 0usize;
    for entry in scores {
        let Some(case) = cases.iter().find(|c| c.id == entry.case_id) else {
            continue;
        };
        if case.category == category {
            total += entry.score;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    Some(total / count as f64)
}

/// Render the comparative table as Markdown.
pub fn render_markdown(
    rows: &[MatrixRow],
    categories: &BTreeMap<String, Vec<MatrixCategory>>,
) -> String {
    let mut out = String::new();
    out.push_str(
        "| Target | Kind | Backend | Pass rate | Weighted score | tok/s | TTFT (ms) | Rep. ratio | Judge score |\n",
    );
    out.push_str("|---|---|---|---|---|---|---|---|---|\n");
    for row in rows {
        let judge = row
            .judge_score
            .map(|s| format!("{s:.3}"))
            .unwrap_or_else(|| "n/a".to_string());
        out.push_str(&format!(
            "| {} | {} | {} | {:.1}% | {:.2} | {:.2} | {:.2} | {:.3} | {} |\n",
            row.target,
            row.kind,
            row.backend,
            row.pass_rate * 100.0,
            row.weighted_score,
            row.avg_tokens_per_sec,
            row.avg_ttft_ms,
            row.avg_repetition_ratio,
            judge
        ));
    }
    if !categories.is_empty() {
        out.push_str("\n### Per-category pass rate\n\n");
        out.push_str("| Target | Category | Pass rate | Judge score |\n");
        out.push_str("|---|---|---|---|\n");
        for (target, cats) in categories {
            for cat in cats {
                let judge = cat
                    .judge_score
                    .map(|s| format!("{s:.3}"))
                    .unwrap_or_else(|| "n/a".to_string());
                out.push_str(&format!(
                    "| {} | {} | {:.1}% | {} |\n",
                    target,
                    cat.category,
                    cat.pass_rate * 100.0,
                    judge
                ));
            }
        }
    }
    out
}

/// Assemble the comparative report from the per-target results.
///
/// `reports` holds one report per target, in the same order as `targets`.
/// When the suite declares an `llm_rubric` assertion, every answer is scored
/// by the blind cross-judge panel and the resulting score is folded into the
/// case results of each target.
pub fn build_matrix_report(
    matrix_name: &str,
    suite: &EvalSuite,
    targets: &[MatrixTarget],
    reports: &[EvalReport],
) -> Result<MatrixReport> {
    if reports.len() != targets.len() {
        bail!(
            "matrix '{matrix_name}' has {} targets but {} reports",
            targets.len(),
            reports.len()
        );
    }

    let mut judge_scores = cross_judge(suite, targets, reports)?;
    judge_scores.retain(|_, v| !v.is_empty());

    let mut merged: Vec<EvalReport> = Vec::with_capacity(reports.len());
    for (idx, report) in reports.iter().enumerate() {
        let mut cases = report.cases.clone();
        if let Some(scores) = judge_scores.get(&target_name(&targets[idx])) {
            merge_scores(&mut cases, scores);
        }
        merged.push(build_report(
            &report.suite_name,
            &report.model_path,
            &report.backend,
            cases,
        ));
    }

    let mut rows: Vec<MatrixRow> = Vec::with_capacity(targets.len());
    let mut categories: BTreeMap<String, Vec<MatrixCategory>> = BTreeMap::new();

    for (idx, target) in targets.iter().enumerate() {
        let report = &merged[idx];
        let scores = judge_scores.get(&target_name(target));
        rows.push(MatrixRow {
            target: target_name(target),
            kind: target_kind(target).to_string(),
            backend: report.backend.clone(),
            total_cases: report.total_cases,
            passed_cases: report.passed_cases,
            pass_rate: report.pass_rate,
            weighted_score: report.weighted_score,
            avg_tokens_per_sec: report.avg_tokens_per_sec,
            avg_ttft_ms: report.avg_ttft_ms,
            avg_repetition_ratio: report.avg_repetition_ratio,
            judge_score: scores.and_then(|s| mean_judge_score(s)),
        });

        let mut cat_names: Vec<String> = Vec::new();
        for case in &report.cases {
            if !cat_names.contains(&case.category) {
                cat_names.push(case.category.clone());
            }
        }
        cat_names.sort();
        let cats: Vec<MatrixCategory> = cat_names
            .into_iter()
            .map(|cat| {
                let total = report.cases.iter().filter(|c| c.category == cat).count();
                let passed = report
                    .cases
                    .iter()
                    .filter(|c| c.category == cat && c.passed)
                    .count();
                MatrixCategory {
                    category: cat.clone(),
                    total,
                    passed,
                    pass_rate: passed as f64 / total.max(1) as f64,
                    judge_score: scores.and_then(|s| category_judge_score(s, &report.cases, &cat)),
                }
            })
            .collect();
        categories.insert(target_name(target), cats);
    }

    let markdown = render_markdown(&rows, &categories);
    Ok(MatrixReport {
        matrix_name: matrix_name.to_string(),
        suite_name: suite.name.clone(),
        rows,
        categories,
        judge_scores,
        markdown,
    })
}

/// Evaluation source backed by an OpenAI-compatible `llama-server` endpoint.
///
/// The endpoint is queried with the case prompt and the answer is scored with
/// the same assertions as the local `.bssm` engines. The state arena is not
/// observable on a remote endpoint, so its size is reported as zero.
pub struct LlamaServerSource {
    url: String,
    model: String,
    api_key_env: String,
    backend: String,
}

impl LlamaServerSource {
    /// Build a source over the endpoint described by a matrix target.
    pub fn from_target(target: &MatrixTarget) -> Result<Self> {
        match target {
            MatrixTarget::LlamaServer {
                url,
                model,
                api_key_env,
                ..
            } => Ok(Self {
                url: url.clone(),
                model: model.clone(),
                api_key_env: api_key_env.clone(),
                backend: format!("llama-server/{model}"),
            }),
            MatrixTarget::Bssm { .. } => {
                bail!("llama-server source cannot be built from a .bssm target")
            }
        }
    }
}

impl EvalSource for LlamaServerSource {
    fn backend(&self) -> &str {
        &self.backend
    }

    fn generate(&mut self, case: &EvalCase, suite: &EvalSuite) -> Result<CaseOutput> {
        let max_tokens = case.max_tokens.unwrap_or(suite.default_max_tokens);
        let t0 = std::time::Instant::now();
        let reply = chat_completion(
            &self.url,
            &self.model,
            &self.api_key_env,
            None,
            &case.prompt,
            max_tokens,
        )?;
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        // Prefer the token count reported by the server; fall back to a
        // whitespace-token estimate when the endpoint omits the usage block.
        let generated_tokens = reply
            .completion_tokens
            .unwrap_or_else(|| reply.text.split_whitespace().count());
        let tokens_per_sec = if generated_tokens > 0 {
            generated_tokens as f64 / elapsed
        } else {
            0.0
        };
        let rep = crate::eval::compute_repetition_ratio(&reply.text);
        Ok(CaseOutput {
            output: reply.text,
            prefill_tokens: 0,
            generated_tokens,
            ttft_ms: elapsed * 1000.0,
            elapsed_secs: elapsed,
            tokens_per_sec,
            repetition_ratio: rep,
            arena_bytes_before: 0,
            arena_bytes_after: 0,
        })
    }
}

/// Run one matrix target against the suite and build its report.
///
/// Rubric assertions are left unscored so that every target is judged blind
/// afterwards, against the same panel.
pub fn run_matrix_target(
    suite: &EvalSuite,
    model_path: &Path,
    source: &mut dyn EvalSource,
) -> Result<EvalReport> {
    crate::eval::run_suite(suite, model_path, source, RubricMode::Deferred)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_judge::mock::mock_judge;

    fn rubric_suite() -> EvalSuite {
        EvalSuite {
            name: "v2".into(),
            description: String::new(),
            default_max_tokens: 16,
            default_temperature: 0.0,
            default_top_p: 0.9,
            default_seed: 42,
            cases: vec![EvalCase {
                id: "rust-code".into(),
                category: "rust_code".into(),
                prompt: "fn main() {".into(),
                max_tokens: None,
                temperature: None,
                weight: 1.0,
                assertions: vec![Assertion::LlmRubric {
                    rubric: "must compile".into(),
                    min_score: 0.5,
                    judge_url: String::new(),
                    model: String::new(),
                    api_key_env: String::new(),
                }],
            }],
        }
    }

    fn bssm_target(name: &str) -> MatrixTarget {
        MatrixTarget::Bssm {
            name: name.into(),
            model: PathBuf::from("model.bssm"),
            tokenizer: PathBuf::from("tokenizer.json"),
            device: Some("cpu".into()),
        }
    }

    fn case_result(id: &str, category: &str, output: &str, passed: bool, tps: f64) -> CaseResult {
        CaseResult {
            id: id.into(),
            category: category.into(),
            weight: 1.0,
            passed,
            score: if passed { 1.0 } else { 0.0 },
            prompt: "prompt".into(),
            output: output.into(),
            prefill_tokens: 3,
            generated_tokens: 8,
            ttft_ms: 4.0,
            elapsed_secs: 0.1,
            tokens_per_sec: tps,
            repetition_ratio: 0.0,
            arena_bytes_before: 1024,
            arena_bytes_after: 1024,
            state_memory_constant: true,
            assertions: vec![],
        }
    }

    #[test]
    fn matrix_spec_parses_targets_and_rejects_empty_lists() {
        let raw = r#"{
            "name": "cpu-vs-llama",
            "targets": [
                {"kind": "bssm", "name": "cpu", "model": "m.bssm", "tokenizer": "t.json", "device": "cpu"},
                {"kind": "llama_server", "name": "llama", "url": "http://127.0.0.1:8080", "model": "qwen"}
            ]
        }"#;
        let spec: MatrixSpec = serde_json::from_str(raw).expect("spec");
        assert_eq!(spec.targets.len(), 2);
        assert_eq!(spec.name, "cpu-vs-llama");
        assert!(matches!(spec.targets[0], MatrixTarget::Bssm { .. }));
        assert!(matches!(spec.targets[1], MatrixTarget::LlamaServer { .. }));
        assert_eq!(target_kind(&spec.targets[1]), "llama_server");
    }

    #[test]
    fn markdown_table_lists_every_target_and_category() {
        let rows = vec![
            MatrixRow {
                target: "cpu".into(),
                kind: "bssm".into(),
                backend: "bssm/cpu".into(),
                total_cases: 2,
                passed_cases: 1,
                pass_rate: 0.5,
                weighted_score: 50.0,
                avg_tokens_per_sec: 120.0,
                avg_ttft_ms: 5.0,
                avg_repetition_ratio: 0.1,
                judge_score: Some(0.8),
            },
            MatrixRow {
                target: "llama".into(),
                kind: "llama_server".into(),
                backend: "llama-server/qwen".into(),
                total_cases: 2,
                passed_cases: 2,
                pass_rate: 1.0,
                weighted_score: 90.0,
                avg_tokens_per_sec: 60.0,
                avg_ttft_ms: 9.0,
                avg_repetition_ratio: 0.2,
                judge_score: None,
            },
        ];
        let mut cats = BTreeMap::new();
        cats.insert(
            "cpu".to_string(),
            vec![MatrixCategory {
                category: "rust_code".into(),
                total: 2,
                passed: 1,
                pass_rate: 0.5,
                judge_score: Some(0.8),
            }],
        );
        let md = render_markdown(&rows, &cats);
        assert!(md.contains("| Target | Kind | Backend |"));
        assert!(md.contains("| cpu | bssm |"));
        assert!(md.contains("| llama | llama_server |"));
        assert!(md.contains("n/a"));
        assert!(md.contains("Per-category pass rate"));
        assert!(md.contains("| cpu | rust_code |"));
    }

    #[test]
    fn cross_judge_scores_every_target_blindly() {
        let (url, requests) = mock_judge("{\"score\": 0.75}");
        let mut suite = rubric_suite();
        if let Assertion::LlmRubric { judge_url, .. } = &mut suite.cases[0].assertions[0] {
            *judge_url = url.clone();
        }
        let targets = vec![bssm_target("cpu"), bssm_target("cuda")];
        let reports = vec![
            build_report(
                "v2",
                "model.bssm",
                "bssm/cpu",
                vec![case_result("rust-code", "rust_code", "fn main() {}", true, 110.0)],
            ),
            build_report(
                "v2",
                "model.bssm",
                "bssm/cuda",
                vec![case_result(
                    "rust-code",
                    "rust_code",
                    "fn main() { panic!() }",
                    false,
                    220.0,
                )],
            ),
        ];
        let report = build_matrix_report("m", &suite, &targets, &reports).expect("matrix report");
        assert_eq!(report.rows.len(), 2);
        assert_eq!(report.rows[0].target, "cpu");
        assert_eq!(report.rows[0].kind, "bssm");
        assert_eq!(report.rows[1].target, "cuda");
        assert!((report.rows[0].judge_score.expect("judge score") - 0.75).abs() < 1e-9);
        assert!((report.rows[1].judge_score.expect("judge score") - 0.75).abs() < 1e-9);
        assert!(report.categories.contains_key("cuda"));
        assert!(report.markdown.contains("| cpu | bssm |"));
        assert!(report.markdown.contains("| cuda | bssm |"));

        // The judge request carries the answer but never the target identity.
        let request = requests.recv().expect("captured request");
        assert!(request.contains("must compile"));
        assert!(!request.contains("cpu"));
        assert!(!request.contains("cuda"));
    }

    #[test]
    fn matrix_without_rubric_reports_no_judge_score() {
        let mut suite = rubric_suite();
        suite.cases[0].assertions.clear();
        let targets = vec![bssm_target("cpu")];
        let reports = vec![build_report(
            "v2",
            "model.bssm",
            "bssm/cpu",
            vec![case_result("rust-code", "rust_code", "fn main() {}", true, 110.0)],
        )];
        let report = build_matrix_report("m", &suite, &targets, &reports).expect("matrix report");
        assert!(report.rows[0].judge_score.is_none());
        assert!(report.judge_scores.is_empty());
        assert!(report.markdown.contains("n/a"));
    }
}
