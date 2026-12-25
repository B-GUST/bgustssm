// SPDX-License-Identifier: Apache-2.0
//! Dynamic Context Profiler for `bgustssm` / `bgustinfer`.
//!
//! Continuously profiles live autoregressive inference contexts in O(1) memory:
//! - Shannon entropy of the logit distribution (EMA + last step, in nats),
//! - Sliding-window token repetition ratio,
//! - Context length processed and idle time,
//! - Ambient memory pressure (`0.0..=1.0`).
//!
//! From these signals it recommends concrete runtime actions without touching
//! model weights: keep active in `F32`, compress recurrent SSM state to `BF16`
//! or `FP16` (50% RAM), demote idle `mmap` weight pages (`MADV_COLD`/`MADV_DONTNEED`),
//! or selectively suspend idle contexts to disk.

use crate::arena::StatePrecision;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Tunable thresholds for [`DynamicContextProfiler`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ContextProfilerConfig {
    /// Exponential moving average smoothing factor for entropy (`0.0..=1.0`).
    pub entropy_ema_alpha: f32,
    /// Sliding window size (tokens) used to measure recent repetition.
    pub repetition_window: usize,
    /// Memory pressure ratio (`0.0..=1.0`) above which idle `mmap` page tuning activates.
    pub idle_page_tune_pressure: f32,
    /// Memory pressure ratio above which active/warm states are compressed to BF16/FP16.
    pub compress_pressure: f32,
    /// Idle duration (seconds) after which a context should be compressed in RAM.
    pub idle_compress_secs: u64,
    /// Idle duration (seconds) after which a context should be suspended to disk.
    pub idle_suspend_secs: u64,
    /// Context length threshold (tokens) that triggers higher sensitivity to compression.
    pub long_context_tokens: u64,
    /// Low-entropy threshold (nats): below this, BF16/FP16 state compression is extra safe.
    pub low_entropy_nats: f32,
}

impl Default for ContextProfilerConfig {
    fn default() -> Self {
        Self {
            entropy_ema_alpha: 0.2,
            repetition_window: 32,
            idle_page_tune_pressure: 0.65,
            compress_pressure: 0.78,
            idle_compress_secs: 30,
            idle_suspend_secs: 180,
            long_context_tokens: 2048,
            low_entropy_nats: 2.5,
        }
    }
}

/// Recommended runtime memory/precision action produced by [`DynamicContextProfiler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextAction {
    /// Keep the recurrent state arena hot in full `F32`.
    KeepActiveF32,
    /// Demote cold `mmap` weight pages via `madvise(MADV_COLD/MADV_DONTNEED)`.
    TuneIdlePages,
    /// Compress recurrent SSM state snapshot to `BF16` (50% RAM, wide exponent range).
    CompressStateBf16,
    /// Compress recurrent SSM state snapshot to `FP16` (50% RAM, higher mantissa precision).
    CompressStateFp16,
    /// Selectively suspend the compressed state snapshot to disk and free RAM.
    SuspendToDisk,
}

/// Immutable telemetry snapshot of a live profiled context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextProfileSnapshot {
    pub tokens_observed: u64,
    pub last_entropy_nats: f32,
    pub ema_entropy_nats: f32,
    pub recent_repetition_ratio: f32,
    pub memory_pressure: f32,
    pub idle_secs: u64,
    pub recommended_precision: StatePrecision,
    pub recommended_action: ContextAction,
}

/// Numerically stable Shannon entropy of a logit vector in nats (`H = -sum p_i ln p_i`).
///
/// Runs in O(V) with zero heap allocations. Returns `0.0` on empty or non-finite inputs.
pub fn logit_entropy_nats(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() && x > max_v {
            max_v = x;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum_exp = 0.0f64;
    let mut weighted_shift = 0.0f64;
    for &x in logits {
        if x.is_finite() {
            let shifted = (x - max_v) as f64;
            let e = shifted.exp();
            sum_exp += e;
            weighted_shift += e * shifted;
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return 0.0;
    }
    // H = ln(sum_exp) - sum(e_i * (x_i - max_v)) / sum_exp
    let h = sum_exp.ln() - (weighted_shift / sum_exp);
    h.max(0.0) as f32
}

/// Live O(1)-memory dynamic context profiler attached to a session or model instance.
#[derive(Debug, Clone)]
pub struct DynamicContextProfiler {
    cfg: ContextProfilerConfig,
    tokens_observed: u64,
    last_entropy_nats: f32,
    ema_entropy_nats: f32,
    recent_tokens: VecDeque<u32>,
}

impl DynamicContextProfiler {
    pub fn new(cfg: ContextProfilerConfig) -> Self {
        let cap = cfg.repetition_window.max(4);
        Self {
            cfg,
            tokens_observed: 0,
            last_entropy_nats: 0.0,
            ema_entropy_nats: 0.0,
            recent_tokens: VecDeque::with_capacity(cap),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(ContextProfilerConfig::default())
    }

    pub fn config(&self) -> &ContextProfilerConfig {
        &self.cfg
    }

    pub fn tokens_observed(&self) -> u64 {
        self.tokens_observed
    }

    pub fn reset(&mut self) {
        self.tokens_observed = 0;
        self.last_entropy_nats = 0.0;
        self.ema_entropy_nats = 0.0;
        self.recent_tokens.clear();
    }

    /// Observe one generated or prefilled token step and its logit distribution.
    pub fn observe_step(&mut self, logits: &[f32], token_id: u32) {
        let h = logit_entropy_nats(logits);
        self.last_entropy_nats = h;
        if self.tokens_observed == 0 {
            self.ema_entropy_nats = h;
        } else {
            let a = self.cfg.entropy_ema_alpha.clamp(0.01, 1.0);
            self.ema_entropy_nats = a * h + (1.0 - a) * self.ema_entropy_nats;
        }
        self.tokens_observed += 1;

        let win = self.cfg.repetition_window.max(4);
        if self.recent_tokens.len() >= win {
            self.recent_tokens.pop_front();
        }
        self.recent_tokens.push_back(token_id);
    }

    /// Fraction of tokens in the sliding window that repeat an earlier token in the window (`0.0..=1.0`).
    pub fn recent_repetition_ratio(&self) -> f32 {
        let n = self.recent_tokens.len();
        if n <= 1 {
            return 0.0;
        }
        let mut duplicates = 0usize;
        for i in 1..n {
            let tok = self.recent_tokens[i];
            if self.recent_tokens.iter().take(i).any(|&prev| prev == tok) {
                duplicates += 1;
            }
        }
        duplicates as f32 / (n - 1) as f32
    }

    /// Evaluate current context telemetry against ambient memory pressure (`0.0..=1.0`)
    /// and idle duration (`idle_secs`) to recommend a concrete runtime policy action.
    pub fn evaluate(&self, memory_pressure: f32, idle_secs: u64) -> ContextProfileSnapshot {
        let pressure = memory_pressure.clamp(0.0, 1.0);
        let rep = self.recent_repetition_ratio();

        // High-entropy or long-context sessions prefer BF16 (wider dynamic range);
        // low-entropy peaked contexts can safely use FP16 (higher mantissa precision).
        let preferred_compact = if self.ema_entropy_nats <= self.cfg.low_entropy_nats
            && self.tokens_observed < self.cfg.long_context_tokens
        {
            StatePrecision::Fp16
        } else {
            StatePrecision::Bf16
        };

        let (recommended_action, recommended_precision) = if idle_secs >= self.cfg.idle_suspend_secs
            || (idle_secs >= self.cfg.idle_compress_secs && pressure >= self.cfg.compress_pressure)
        {
            (ContextAction::SuspendToDisk, preferred_compact)
        } else if idle_secs >= self.cfg.idle_compress_secs || pressure >= self.cfg.compress_pressure
        {
            let act = match preferred_compact {
                StatePrecision::Fp16 => ContextAction::CompressStateFp16,
                _ => ContextAction::CompressStateBf16,
            };
            (act, preferred_compact)
        } else if pressure >= self.cfg.idle_page_tune_pressure
            || self.tokens_observed >= self.cfg.long_context_tokens
        {
            (ContextAction::TuneIdlePages, StatePrecision::F32)
        } else {
            (ContextAction::KeepActiveF32, StatePrecision::F32)
        };

        ContextProfileSnapshot {
            tokens_observed: self.tokens_observed,
            last_entropy_nats: self.last_entropy_nats,
            ema_entropy_nats: self.ema_entropy_nats,
            recent_repetition_ratio: rep,
            memory_pressure: pressure,
            idle_secs,
            recommended_precision,
            recommended_action,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_entropy_matches_uniform_and_peaked_distributions() {
        let uniform = [0.0f32; 8];
        let h_unif = logit_entropy_nats(&uniform);
        assert!(
            (h_unif - (8.0f32).ln()).abs() < 1e-5,
            "uniform entropy should equal ln(8), got {h_unif}"
        );

        let peaked = [100.0f32, -100.0, -100.0, -100.0];
        let h_peak = logit_entropy_nats(&peaked);
        assert!(h_peak < 1e-5, "peaked entropy should be ~0, got {h_peak}");
    }

    #[test]
    fn profiler_transitions_across_active_tune_compress_and_suspend() {
        let mut profiler = DynamicContextProfiler::with_defaults();
        let high_ent = [0.1f32; 32]; // ln(32) ~= 3.46 > 2.5 -> prefers BF16
        for t in 0..8u32 {
            profiler.observe_step(&high_ent, t);
        }

        let active = profiler.evaluate(0.30, 0);
        assert_eq!(active.recommended_action, ContextAction::KeepActiveF32);
        assert_eq!(active.recommended_precision, StatePrecision::F32);
        assert_eq!(active.recent_repetition_ratio, 0.0);

        let tune = profiler.evaluate(0.70, 5);
        assert_eq!(tune.recommended_action, ContextAction::TuneIdlePages);

        let compress = profiler.evaluate(0.85, 5);
        assert_eq!(compress.recommended_action, ContextAction::CompressStateBf16);
        assert_eq!(compress.recommended_precision, StatePrecision::Bf16);

        let suspend = profiler.evaluate(0.40, 200);
        assert_eq!(suspend.recommended_action, ContextAction::SuspendToDisk);
        assert_eq!(suspend.recommended_precision, StatePrecision::Bf16);
    }

    #[test]
    fn profiler_prefers_fp16_for_low_entropy_short_contexts_and_detects_repetition() {
        let mut profiler = DynamicContextProfiler::with_defaults();
        let peaked = [20.0f32, 0.0, 0.0, 0.0];
        for _ in 0..10 {
            profiler.observe_step(&peaked, 7);
        }
        let snap = profiler.evaluate(0.85, 0);
        assert_eq!(snap.recommended_action, ContextAction::CompressStateFp16);
        assert_eq!(snap.recommended_precision, StatePrecision::Fp16);
        assert!((snap.recent_repetition_ratio - 1.0).abs() < 1e-6);
    }
}
