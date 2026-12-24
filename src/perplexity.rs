//! Native perplexity measurement for `.bssm` models (`bgustssm perplexity`).
//!
//! Computes an exact, numerically stable sliding-window perplexity over a
//! plain-text corpus (WikiText-2, Rust documentation, ...) using any engine
//! that implements [`EvalStepper`] — CPU SIMD, CUDA, and CUDA-paged share this
//! single code path with zero duplicated logic.
//!
//! Mathematics (all accumulations in `f64`):
//! - stable log-softmax: `m = max(logits)`, `lse = m + ln(sum(exp(x - m)))`,
//!   `nll = -(logits[target] - lse)`;
//! - sliding windows of `context_len` tokens advancing by `stride`: every
//!   window starts from a freshly reset SSM state, the leading
//!   `context_len - stride` tokens are re-fed as context only (their loss was
//!   already accumulated by the previous window), and the exact NLL of every
//!   target token is accumulated once and only once;
//! - the very first corpus token has no predecessor and is therefore never a
//!   target — the rest of the first window is fully evaluated;
//! - `perplexity = exp(mean NLL)` and
//!   `bits_per_byte = (total NLL / ln 2) / evaluated UTF-8 bytes`;
//! - the O(1) state-arena invariant is verified before/after every window.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

use crate::eval::EvalStepper;

/// Default sliding-window context length in tokens.
fn default_context_len() -> usize {
    512
}

/// Default sliding-window stride in tokens.
fn default_stride() -> usize {
    256
}

/// Sliding-window layout for one perplexity run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityConfig {
    /// Tokens per evaluation window (model context length).
    #[serde(default = "default_context_len")]
    pub context_len: usize,
    /// Tokens the window advances between evaluations (`<= context_len`).
    #[serde(default = "default_stride")]
    pub stride: usize,
    /// Optional cap on how many corpus tokens are considered.
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

impl Default for PerplexityConfig {
    fn default() -> Self {
        Self {
            context_len: default_context_len(),
            stride: default_stride(),
            max_tokens: None,
        }
    }
}

impl PerplexityConfig {
    /// Validate window geometry before any evaluation starts.
    pub fn validate(&self) -> Result<()> {
        if self.context_len < 2 {
            bail!("context_len must be >= 2 (got {})", self.context_len);
        }
        if self.stride == 0 {
            bail!("stride must be >= 1");
        }
        if self.stride > self.context_len {
            bail!(
                "stride must be <= context_len (got stride={}, context_len={})",
                self.stride,
                self.context_len
            );
        }
        if let Some(limit) = self.max_tokens {
            if limit < 2 {
                bail!("max_tokens must be >= 2 when set (got {limit})");
            }
        }
        Ok(())
    }
}

/// Final, serializable result of one perplexity run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityReport {
    pub model_path: String,
    pub backend: String,
    pub corpus_path: String,
    /// Corpus tokens after tokenization (before `max_tokens` truncation).
    pub total_tokens: usize,
    /// Tokens whose exact NLL was accumulated across all windows.
    pub evaluated_tokens: usize,
    /// Raw corpus file size in bytes.
    pub total_bytes: u64,
    /// `total_nll / evaluated_tokens`.
    pub mean_nll: f64,
    /// `exp(mean_nll)`.
    pub perplexity: f64,
    /// `(total_nll / ln 2) / evaluated_bytes` over the decoded evaluated span.
    pub bits_per_byte: f64,
    pub elapsed_secs: f64,
    /// Stepped tokens per second (prefill + target conditioning steps).
    pub tokens_per_sec: f64,
    /// Sliding windows that were actually evaluated.
    pub windows_evaluated: usize,
    /// `true` when `arena_bytes()` was identical before/after every window.
    pub state_memory_constant: bool,
    /// Largest observed `arena_bytes()` value across all windows.
    pub max_arena_bytes: u64,
}

/// Raw accumulation statistics from [`accumulate_windowed_nll`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerplexityStats {
    /// Summed negative log-likelihood over every evaluated target token.
    pub total_nll: f64,
    /// Number of target tokens whose NLL was accumulated.
    pub evaluated_tokens: usize,
    /// Total `step_token` calls (prefill + target conditioning).
    pub tokens_stepped: usize,
    /// Windows that were evaluated.
    pub windows_evaluated: usize,
    /// `true` when the state arena was O(1) across every window boundary.
    pub state_memory_constant: bool,
    /// Largest observed `arena_bytes()` value.
    pub max_arena_bytes: u64,
}

/// One sliding-window span: tokens `[start, end)` where positions
/// `first_target..end` are evaluated (their NLL accumulated exactly once).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSpan {
    pub start: usize,
    pub end: usize,
    pub first_target: usize,
}

/// Exact sliding-window layout over the corpus.
///
/// `total_tokens` is the full tokenized corpus length; `max_tokens` truncation
/// is applied internally. Each span covers tokens `[start, end)` with
/// `first_target` the first position whose NLL is accumulated inside it:
/// - window 0 evaluates its whole span around the very first token
///   (`first_target = 1`);
/// - later windows skip the `context_len - stride` tokens already evaluated by
///   the previous window (at least one token always acts as pure context,
///   because per-window state resets make the boundary token the only valid
///   conditioner for the first new target);
/// - the loop stops as soon as a window would contain no target.
pub fn sliding_windows(cfg: &PerplexityConfig, total_tokens: usize) -> Vec<WindowSpan> {
    let considered = match cfg.max_tokens {
        Some(limit) => total_tokens.min(limit),
        None => total_tokens,
    };
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start < considered {
        let end = start.saturating_add(cfg.context_len).min(considered);
        let context_prefix = if spans.is_empty() {
            1
        } else {
            cfg.context_len.saturating_sub(cfg.stride).max(1)
        };
        let first_target = start + context_prefix;
        if first_target >= end {
            break;
        }
        spans.push(WindowSpan {
            start,
            end,
            first_target,
        });
        start += cfg.stride.max(1);
    }
    spans
}

/// Numerically stable per-token negative log-likelihood.
///
/// `m = max(logits)`, `lse = m + ln(sum(exp(x - m)))`,
/// `nll = -(logits[target] - lse)`, accumulated in `f64` so extreme `f32`
/// logits (e.g. `±1e4`) cannot produce `NaN`/`Inf` or negative NLLs.
pub fn token_nll(logits: &[f32], target: u32) -> Result<f64> {
    if logits.is_empty() {
        bail!("token_nll: logits must be non-empty");
    }
    let target_idx = target as usize;
    if target_idx >= logits.len() {
        bail!(
            "token_nll: target {target} out of range for {} logits",
            logits.len()
        );
    }
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        let x = x as f64;
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        bail!("token_nll: logits contain no finite value");
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - m).exp();
    }
    let lse = m + sum_exp.ln();
    Ok(-(logits[target_idx] as f64 - lse))
}

/// Accumulate the exact total NLL over a token corpus using sliding windows.
///
/// For every window the SSM state is reset (`reset_state()`), the context
/// prefix is stepped without accumulating loss, and each target token's NLL is
/// accumulated once. `arena_bytes()` is checked before/after every window to
/// verify the O(1) state-memory invariant.
pub fn accumulate_windowed_nll<E: EvalStepper>(
    engine: &mut E,
    tokens: &[u32],
    cfg: &PerplexityConfig,
) -> Result<PerplexityStats> {
    cfg.validate()?;
    let spans = sliding_windows(cfg, tokens.len());
    if spans.is_empty() {
        bail!(
            "corpus is too short for perplexity: need at least 2 tokens \
             (tokens={}, context_len={}, stride={})",
            tokens.len(),
            cfg.context_len,
            cfg.stride
        );
    }
    let mut total_nll = 0.0f64;
    let mut evaluated_tokens = 0usize;
    let mut tokens_stepped = 0usize;
    let mut windows_evaluated = 0usize;
    let mut state_memory_constant = true;
    let mut max_arena_bytes = 0u64;
    for span in &spans {
        engine.reset_state()?;
        let arena_before = engine.arena_bytes();
        let span_tokens = &tokens[span.start..span.end];
        for (k, pair) in span_tokens.windows(2).enumerate() {
            let logits = engine.step_token(pair[0])?;
            tokens_stepped += 1;
            let target_pos = span.start + k + 1;
            if target_pos >= span.first_target {
                total_nll += token_nll(logits, pair[1])?;
                evaluated_tokens += 1;
            }
        }
        let arena_after = engine.arena_bytes();
        if arena_before != arena_after {
            state_memory_constant = false;
        }
        max_arena_bytes = max_arena_bytes
            .max(arena_before as u64)
            .max(arena_after as u64);
        windows_evaluated += 1;
    }
    Ok(PerplexityStats {
        total_nll,
        evaluated_tokens,
        tokens_stepped,
        windows_evaluated,
        state_memory_constant,
        max_arena_bytes,
    })
}

/// Aggregate raw [`PerplexityStats`] into the serializable [`PerplexityReport`].
///
/// `evaluated_bytes` is the UTF-8 byte length of the decoded evaluated token
/// span (see [`run_perplexity`]); `bits_per_byte` is undefined without it.
#[allow(clippy::too_many_arguments)]
pub fn build_perplexity_report(
    model_path: &Path,
    backend: &str,
    corpus_path: &Path,
    total_tokens: usize,
    total_bytes: u64,
    evaluated_bytes: u64,
    elapsed_secs: f64,
    stats: &PerplexityStats,
) -> Result<PerplexityReport> {
    if stats.evaluated_tokens == 0 {
        bail!("cannot summarize perplexity: no tokens were evaluated");
    }
    if evaluated_bytes == 0 {
        bail!("cannot summarize perplexity: evaluated span is 0 bytes (bits_per_byte undefined)");
    }
    let mean_nll = stats.total_nll / stats.evaluated_tokens as f64;
    let perplexity = mean_nll.exp();
    let bits_per_byte = (stats.total_nll / std::f64::consts::LN_2) / evaluated_bytes as f64;
    let tokens_per_sec = stats.tokens_stepped as f64 / elapsed_secs.max(1e-9);
    Ok(PerplexityReport {
        model_path: model_path.display().to_string(),
        backend: backend.to_string(),
        corpus_path: corpus_path.display().to_string(),
        total_tokens,
        evaluated_tokens: stats.evaluated_tokens,
        total_bytes,
        mean_nll,
        perplexity,
        bits_per_byte,
        elapsed_secs,
        tokens_per_sec,
        windows_evaluated: stats.windows_evaluated,
        state_memory_constant: stats.state_memory_constant,
        max_arena_bytes: stats.max_arena_bytes,
    })
}

/// Run a full perplexity measurement over a plain-text corpus file.
///
/// The corpus is tokenized without special tokens (`encode(text, false)`) so
/// `total_tokens`/`total_bytes` describe the raw corpus exactly. `evaluated_bytes`
/// is the UTF-8 length of the decoded evaluated target span — the exact data
/// the accumulated NLL is computed over.
pub fn run_perplexity<E: EvalStepper>(
    engine: &mut E,
    model_path: &Path,
    backend: &str,
    corpus_path: &Path,
    tokenizer: &Tokenizer,
    cfg: &PerplexityConfig,
) -> Result<PerplexityReport> {
    cfg.validate()?;
    let raw = std::fs::read(corpus_path)
        .map_err(|e| anyhow!("failed to read corpus {}: {e}", corpus_path.display()))?;
    let total_bytes = raw.len() as u64;
    let text = String::from_utf8(raw)
        .map_err(|e| anyhow!("corpus {} is not valid UTF-8: {e}", corpus_path.display()))?;
    let encoding = tokenizer
        .encode(text.as_str(), false)
        .map_err(|e| anyhow!("tokenizer encode error on corpus {}: {e}", corpus_path.display()))?;
    let tokens = encoding.get_ids();
    if tokens.is_empty() {
        bail!("corpus {} encoded to 0 tokens", corpus_path.display());
    }
    let spans = sliding_windows(cfg, tokens.len());
    if spans.is_empty() {
        bail!(
            "corpus {} is too short for perplexity ({} tokens)",
            corpus_path.display(),
            tokens.len()
        );
    }
    let mut evaluated_ids: Vec<u32> = Vec::new();
    for span in &spans {
        evaluated_ids.extend_from_slice(&tokens[span.first_target..span.end]);
    }
    let evaluated_text = tokenizer
        .decode(&evaluated_ids, true)
        .map_err(|e| anyhow!("tokenizer decode error on evaluated span: {e}"))?;
    let evaluated_bytes = evaluated_text.len() as u64;

    let t0 = Instant::now();
    let stats = accumulate_windowed_nll(engine, tokens, cfg)?;
    let elapsed = t0.elapsed().as_secs_f64();

    build_perplexity_report(
        model_path,
        backend,
        corpus_path,
        tokens.len(),
        total_bytes,
        evaluated_bytes,
        elapsed,
        &stats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic offline [`EvalStepper`]: fixed logits and arena size, and
    /// exact step/reset counters so window accounting can be asserted.
    struct MockStepper {
        logits: Vec<f32>,
        arena: usize,
        grow_arena: bool,
        steps: usize,
        resets: usize,
    }

    impl MockStepper {
        fn uniform(vocab_size: usize) -> Self {
            Self {
                logits: vec![0.0; vocab_size],
                arena: 4096,
                grow_arena: false,
                steps: 0,
                resets: 0,
            }
        }
    }

    impl EvalStepper for MockStepper {
        fn step_token(&mut self, _token_id: u32) -> Result<&[f32]> {
            self.steps += 1;
            if self.grow_arena {
                self.arena += 1024;
            }
            Ok(self.logits.as_slice())
        }
        fn reset_state(&mut self) -> Result<()> {
            self.resets += 1;
            Ok(())
        }
        fn arena_bytes(&self) -> usize {
            self.arena
        }
    }

    #[test]
    fn token_nll_uniform_distribution_equals_ln_vocab_size() {
        let vocab = 128usize;
        let logits = vec![0.0f32; vocab];
        for target in [0u32, 7, 127] {
            let nll = token_nll(&logits, target).expect("uniform nll");
            assert!((nll - (vocab as f64).ln()).abs() < 1e-9, "nll={nll}");
            assert!((nll.exp() - vocab as f64).abs() < 1e-6, "ppl={}", nll.exp());
        }
    }

    #[test]
    fn token_nll_survives_extreme_logits_without_nan_or_inf() {
        let mut logits = vec![-1.0e4f32; 64];
        logits[3] = 1.0e4;
        let nll_best = token_nll(&logits, 3).expect("nll best");
        let nll_worst = token_nll(&logits, 4).expect("nll worst");
        assert!(nll_best.is_finite() && nll_worst.is_finite());
        assert!(nll_best >= 0.0 && nll_worst >= 0.0);
        assert!(nll_best < 1e-3, "nll_best={nll_best}");
        assert!((nll_worst - 2.0e4).abs() < 1.0, "nll_worst={nll_worst}");

        let flipped = vec![1.0e4f32; 32];
        let nll_flat = token_nll(&flipped, 0).expect("nll flat extreme");
        // Uniform logits at extreme magnitude must stay exact: ln(32), no
        // catastrophic cancellation and no NaN/Inf.
        assert!(nll_flat.is_finite() && nll_flat >= 0.0);
        assert!((nll_flat - 32.0f64.ln()).abs() < 1e-6, "nll_flat={nll_flat}");
    }

    #[test]
    fn token_nll_perfect_logit_is_near_zero() {
        let mut logits = vec![-50.0f32; 32];
        logits[11] = 50.0;
        let nll = token_nll(&logits, 11).expect("perfect nll");
        assert!(nll.is_finite());
        assert!((0.0..1.0e-6).contains(&nll), "nll={nll}");
    }

    #[test]
    fn token_nll_rejects_empty_logits_and_out_of_range_targets() {
        assert!(token_nll(&[], 0).is_err());
        assert!(token_nll(&[0.0, 1.0, 2.0], 3).is_err());
        assert!(token_nll(&[0.0, 1.0, 2.0], 2).is_ok());
    }

    #[test]
    fn perplexity_config_defaults_and_validation() {
        let cfg = PerplexityConfig::default();
        assert_eq!(cfg.context_len, 512);
        assert_eq!(cfg.stride, 256);
        assert_eq!(cfg.max_tokens, None);
        assert!(cfg.validate().is_ok());

        assert!(PerplexityConfig {
            context_len: 1,
            stride: 1,
            max_tokens: None
        }
        .validate()
        .is_err());
        assert!(PerplexityConfig {
            context_len: 8,
            stride: 0,
            max_tokens: None
        }
        .validate()
        .is_err());
        assert!(PerplexityConfig {
            context_len: 8,
            stride: 9,
            max_tokens: None
        }
        .validate()
        .is_err());
        assert!(PerplexityConfig {
            context_len: 8,
            stride: 4,
            max_tokens: Some(1)
        }
        .validate()
        .is_err());
    }

    #[test]
    fn sliding_windows_tile_targets_exactly_once_when_stride_below_context() {
        let cfg = PerplexityConfig {
            context_len: 8,
            stride: 4,
            max_tokens: None,
        };
        let spans = sliding_windows(&cfg, 20);
        assert_eq!(
            spans,
            vec![
                WindowSpan {
                    start: 0,
                    end: 8,
                    first_target: 1
                },
                WindowSpan {
                    start: 4,
                    end: 12,
                    first_target: 8
                },
                WindowSpan {
                    start: 8,
                    end: 16,
                    first_target: 12
                },
                WindowSpan {
                    start: 12,
                    end: 20,
                    first_target: 16
                },
            ]
        );
        // Targets tile [1, 20) exactly once: every token but the very first.
        let evaluated: usize = spans.iter().map(|s| s.end - s.first_target).sum();
        assert_eq!(evaluated, 19);

        // max_tokens truncation shortens the layout consistently.
        let truncated = sliding_windows(
            &PerplexityConfig {
                context_len: 8,
                stride: 4,
                max_tokens: Some(10),
            },
            20,
        );
        let evaluated_trunc: usize = truncated.iter().map(|s| s.end - s.first_target).sum();
        assert_eq!(evaluated_trunc, 9);
        assert_eq!(truncated.len(), 2);
    }

    #[test]
    fn sliding_windows_keep_exact_counts_when_stride_equals_context() {
        let cfg = PerplexityConfig {
            context_len: 8,
            stride: 8,
            max_tokens: None,
        };
        let spans = sliding_windows(&cfg, 20);
        assert_eq!(
            spans,
            vec![
                WindowSpan {
                    start: 0,
                    end: 8,
                    first_target: 1
                },
                WindowSpan {
                    start: 8,
                    end: 16,
                    first_target: 9
                },
                WindowSpan {
                    start: 16,
                    end: 20,
                    first_target: 17
                },
            ]
        );
        // Disjoint windows: each window's first token acts as context and is
        // never a target (positions 8 and 16 here), so exactly 20 - 3 = 17
        // tokens are evaluated — matching (n - 1) - (n - 1) / context_len.
        let evaluated: usize = spans.iter().map(|s| s.end - s.first_target).sum();
        assert_eq!(evaluated, 20 - spans.len());
        assert_eq!(evaluated, 17);
    }

    #[test]
    fn windowed_nll_counts_evaluated_tokens_and_bits_per_byte_with_stride_below_context() {
        let mut engine = MockStepper::uniform(32);
        let tokens: Vec<u32> = (0..20).map(|i| i % 8).collect();
        let cfg = PerplexityConfig {
            context_len: 8,
            stride: 4,
            max_tokens: None,
        };
        let stats = accumulate_windowed_nll(&mut engine, &tokens, &cfg).expect("stats");
        assert_eq!(stats.evaluated_tokens, 19);
        assert_eq!(stats.windows_evaluated, 4);
        assert_eq!(stats.tokens_stepped, 28);
        assert_eq!(engine.resets, 4);
        assert!(stats.state_memory_constant);
        assert_eq!(stats.max_arena_bytes, 4096);

        // Uniform logits over 32 entries => NLL = ln(32) = 5 * ln(2) per token.
        assert!((stats.total_nll - 19.0 * 32.0f64.ln()).abs() < 1e-9);
        let report = build_perplexity_report(
            Path::new("tiny.bssm"),
            "cpu/mock",
            Path::new("corpus.txt"),
            20,
            100,
            76,
            0.5,
            &stats,
        )
        .expect("report");
        assert_eq!(report.evaluated_tokens, 19);
        assert!((report.mean_nll - 32.0f64.ln()).abs() < 1e-9);
        assert!((report.perplexity - 32.0).abs() < 1e-6);
        // 19 tokens * 5 bits/token = 95 bits over 76 bytes = 1.25 bits/byte.
        assert!((report.bits_per_byte - 1.25).abs() < 1e-9);
        assert!((report.tokens_per_sec - 56.0).abs() < 1e-9);
        assert!(report.state_memory_constant);
        assert_eq!(report.max_arena_bytes, 4096);
    }

    #[test]
    fn windowed_nll_counts_evaluated_tokens_and_bits_per_byte_with_stride_equal_context() {
        let mut engine = MockStepper::uniform(32);
        let tokens: Vec<u32> = (0..20).map(|i| i % 8).collect();
        let cfg = PerplexityConfig {
            context_len: 8,
            stride: 8,
            max_tokens: None,
        };
        let stats = accumulate_windowed_nll(&mut engine, &tokens, &cfg).expect("stats");
        assert_eq!(stats.evaluated_tokens, 17);
        assert_eq!(stats.windows_evaluated, 3);
        assert_eq!(stats.tokens_stepped, 17);
        assert_eq!(engine.resets, 3);
        assert!(stats.state_memory_constant);

        // 17 tokens * 5 bits/token = 85 bits over 85 bytes = 1.0 bits/byte.
        let report = build_perplexity_report(
            Path::new("tiny.bssm"),
            "cpu/mock",
            Path::new("corpus.txt"),
            20,
            100,
            85,
            0.25,
            &stats,
        )
        .expect("report");
        assert!((report.bits_per_byte - 1.0).abs() < 1e-9);
        assert!((report.perplexity - 32.0).abs() < 1e-6);
        assert!((report.tokens_per_sec - 68.0).abs() < 1e-9);
    }

    #[test]
    fn windowed_nll_detects_growing_arena_and_rejects_empty_corpora() {
        let mut engine = MockStepper::uniform(8);
        engine.grow_arena = true;
        let tokens: Vec<u32> = (0..20).map(|i| i % 8).collect();
        let cfg = PerplexityConfig {
            context_len: 8,
            stride: 4,
            max_tokens: None,
        };
        let stats = accumulate_windowed_nll(&mut engine, &tokens, &cfg).expect("stats");
        assert!(!stats.state_memory_constant);

        let mut engine = MockStepper::uniform(8);
        assert!(accumulate_windowed_nll(&mut engine, &[0], &cfg).is_err());
        assert!(accumulate_windowed_nll(&mut engine, &[], &cfg).is_err());
    }
}
