//! Colibri-style Sparse Mixture-of-Experts (`FLAG_HAS_MOE`) routing, LFU hot-expert
//! tier tracking, and speculative NVMe `mmap` prefetching for `bgustssm`.
//!
//! Tensor naming convention inside `.bssm` v1 (4096-byte page aligned):
//! - `backbone.layers.{i}.moe.meta` (`[4]` F32): `[n_experts, top_k, n_shared_experts, expert_d_ff]`
//! - `backbone.layers.{i}.moe.post_norm.weight` (`[d_model]` F32, falls back to `mlp.post_norm.weight`)
//! - `backbone.layers.{i}.moe.router.weight` (`[n_experts, d_model]` F32)
//! - Optional shared expert (`n_shared_experts >= 1`):
//!   `backbone.layers.{i}.moe.shared.{gate,up,down}_proj.weight`
//! - Sparse experts (`0..n_experts`):
//!   `backbone.layers.{i}.moe.experts.{e}.{gate,up,down}_proj.weight`

use crate::format::BssmFile;
use crate::kernels::{matvec_f32, prefetch_mmap_slice, release_idle_mmap_slice};
use serde::{Deserialize, Serialize};

/// Execution/residency tier assigned to an individual MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoeExpertTier {
    /// Hot expert pinned in GPU VRAM (top Zipf traffic).
    HotVram,
    /// Warm expert executed in-place on DDR5 RAM via AVX-512.
    WarmRam,
    /// Cold expert streamed from NVMe `.bssm` zero-copy `mmap` with speculative prefetch.
    ColdNvme,
}

/// Tensor name bundle for a single SwiGLU MoE expert (shared or sparse).
#[derive(Debug, Clone)]
pub struct MoeExpertNames {
    pub gate_proj_w: String,
    pub up_proj_w: String,
    pub down_proj_w: String,
    pub d_ff: usize,
}

/// Validated metadata and tensor names for one Sparse MoE layer.
#[derive(Debug, Clone)]
pub struct MoeLayerNames {
    pub post_norm_w: String,
    pub router_w: String,
    pub shared: Option<MoeExpertNames>,
    pub experts: Vec<MoeExpertNames>,
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_d_ff: usize,
    pub shared_d_ff: usize,
}

/// Aggregate Colibri-MoE routing, cache hit-rate, and speculative prefetch telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeStats {
    pub total_dispatches: u64,
    pub hot_vram_hits: u64,
    pub deferred_cpu_or_nvme: u64,
    pub speculative_prefetches: u64,
}

impl MoeStats {
    /// Fraction of routed expert invocations served by the Hot-Expert LFU cache.
    pub fn hot_hit_rate(&self) -> f64 {
        if self.total_dispatches == 0 {
            0.0
        } else {
            self.hot_vram_hits as f64 / self.total_dispatches as f64
        }
    }
}

#[derive(Debug, Clone)]
struct LayerExpertTracker {
    counts: Vec<u64>,
    hot_set: Vec<bool>,
    hot_capacity: usize,
}

impl LayerExpertTracker {
    fn new(n_experts: usize, hot_capacity: usize) -> Self {
        let cap = hot_capacity.min(n_experts);
        let mut hot_set = vec![false; n_experts];
        for slot in hot_set.iter_mut().take(cap) {
            *slot = true;
        }
        Self {
            counts: vec![0; n_experts],
            hot_set,
            hot_capacity: cap,
        }
    }

    fn record_and_promote(&mut self, expert_idx: usize) -> MoeExpertTier {
        if expert_idx >= self.counts.len() {
            return MoeExpertTier::ColdNvme;
        }
        self.counts[expert_idx] += 1;
        if self.hot_set[expert_idx] {
            return MoeExpertTier::HotVram;
        }
        // LFU promotion: if this expert overtakes the coldest expert in hot_set, promote it.
        if self.hot_capacity > 0 {
            let mut min_hot_idx = None;
            let mut min_hot_cnt = u64::MAX;
            for (idx, &is_hot) in self.hot_set.iter().enumerate() {
                if is_hot && self.counts[idx] < min_hot_cnt {
                    min_hot_cnt = self.counts[idx];
                    min_hot_idx = Some(idx);
                }
            }
            if let Some(evict_idx) = min_hot_idx {
                if self.counts[expert_idx] > min_hot_cnt {
                    self.hot_set[evict_idx] = false;
                    self.hot_set[expert_idx] = true;
                }
            }
        }
        MoeExpertTier::WarmRam
    }

    fn reset(&mut self) {
        self.counts.fill(0);
        for (i, slot) in self.hot_set.iter_mut().enumerate() {
            *slot = i < self.hot_capacity;
        }
    }
}

/// Tracks Zipf hot-expert residency and speculative prefetching across all MoE layers.
#[derive(Debug, Clone)]
pub struct MoeExpertTracker {
    layers: Vec<Option<LayerExpertTracker>>,
    stats: MoeStats,
}

impl MoeExpertTracker {
    /// Build a tracker across `n_layers`, allocating `hot_fraction` (default 25%,
    /// minimum `top_k`) of each MoE layer's experts to the Hot-Expert LFU cache.
    pub fn new(layer_specs: &[Option<(usize, usize)>]) -> Self {
        let layers = layer_specs
            .iter()
            .map(|spec| {
                spec.map(|(n_experts, top_k)| {
                    let hot_cap = (n_experts / 4).max(top_k).min(n_experts);
                    LayerExpertTracker::new(n_experts, hot_cap)
                })
            })
            .collect();
        Self {
            layers,
            stats: MoeStats::default(),
        }
    }

    pub fn record_dispatch(&mut self, layer_idx: usize, experts: &[usize]) {
        let Some(Some(tracker)) = self.layers.get_mut(layer_idx) else {
            return;
        };
        for &e in experts {
            self.stats.total_dispatches += 1;
            match tracker.record_and_promote(e) {
                MoeExpertTier::HotVram => self.stats.hot_vram_hits += 1,
                MoeExpertTier::WarmRam | MoeExpertTier::ColdNvme => {
                    self.stats.deferred_cpu_or_nvme += 1;
                }
            }
        }
    }

    pub fn record_prefetch(&mut self, experts_prefetched: usize) {
        self.stats.speculative_prefetches += experts_prefetched as u64;
    }

    pub fn stats(&self) -> MoeStats {
        self.stats.clone()
    }

    /// Return the current LFU residency tier of `expert_idx` in `layer_idx`.
    pub fn tier_of(&self, layer_idx: usize, expert_idx: usize) -> MoeExpertTier {
        match self.layers.get(layer_idx).and_then(|opt| opt.as_ref()) {
            Some(tracker) if tracker.hot_set.get(expert_idx).copied().unwrap_or(false) => {
                MoeExpertTier::HotVram
            }
            Some(tracker) if tracker.counts.get(expert_idx).copied().unwrap_or(0) > 0 => {
                MoeExpertTier::WarmRam
            }
            _ => MoeExpertTier::ColdNvme,
        }
    }

    pub fn reset(&mut self) {
        for tracker in self.layers.iter_mut().flatten() {
            tracker.reset();
        }
        self.stats = MoeStats::default();
    }
}

/// Exact top-K selection + numerically stable softmax renormalization over the
/// selected `top_k` expert logits. Zero heap allocations.
pub fn route_topk_softmax(
    logits: &[f32],
    top_k: usize,
    out_indices: &mut [usize],
    out_weights: &mut [f32],
) {
    let n = logits.len();
    let k = top_k.min(n).min(out_indices.len()).min(out_weights.len());
    if k == 0 {
        return;
    }

    // Insertion-sort top-k descending (n <= 256, k <= 8 -> nanoseconds, zero alloc)
    let mut best_scores = [f32::NEG_INFINITY; 32];
    let mut best_ids = [0usize; 32];
    let cap = k.min(32);

    for (idx, &score) in logits.iter().enumerate() {
        let s = if score.is_finite() { score } else { f32::NEG_INFINITY };
        if s > best_scores[cap - 1] {
            let mut pos = cap - 1;
            while pos > 0 && s > best_scores[pos - 1] {
                best_scores[pos] = best_scores[pos - 1];
                best_ids[pos] = best_ids[pos - 1];
                pos -= 1;
            }
            best_scores[pos] = s;
            best_ids[pos] = idx;
        }
    }

    let max_s = best_scores[0];
    let mut sum_exp = 0.0f32;
    for i in 0..cap {
        let e = (best_scores[i] - max_s).exp();
        out_indices[i] = best_ids[i];
        out_weights[i] = e;
        sum_exp += e;
    }
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 / cap as f32 };
    for w in out_weights.iter_mut().take(cap) {
        *w *= inv;
    }
}

/// Speculatively predict the top-K experts of the next MoE layer using the current
/// hidden representation and issue `madvise(MADV_WILLNEED)` on their 4096-byte aligned
/// `.bssm` `mmap` slabs so NVMe pages are warmed in parallel with current compute.
pub fn speculative_prefetch_next_moe(
    file: &BssmFile,
    next_moe: &MoeLayerNames,
    h_approx: &[f32],
    d_model: usize,
    router_buf: &mut [f32],
    top_idx: &mut [usize],
    top_w: &mut [f32],
) -> usize {
    let Some(router_w) = file.tensor_f32_slice(&next_moe.router_w) else {
        return 0;
    };
    let n_e = next_moe.n_experts;
    let k = next_moe.top_k;
    if router_buf.len() < n_e || top_idx.len() < k || top_w.len() < k {
        return 0;
    }
    if matvec_f32(&mut router_buf[..n_e], router_w, h_approx, n_e, d_model).is_err() {
        return 0;
    }
    route_topk_softmax(&router_buf[..n_e], k, &mut top_idx[..k], &mut top_w[..k]);
    let mut count = 0usize;
    for &e_idx in &top_idx[..k] {
        if let Some(exp) = next_moe.experts.get(e_idx) {
            for name in [&exp.gate_proj_w, &exp.up_proj_w, &exp.down_proj_w] {
                if let Some(bytes) = file.tensor_bytes(name) {
                    prefetch_mmap_slice(bytes);
                }
            }
            count += 1;
        }
    }
    count
}

/// Advise the OS page cache (`MADV_COLD`/`MADV_DONTNEED`) to demote or drop idle
/// `.bssm` `mmap` weight slabs for MoE experts that are NOT in the LFU hot-set.
pub fn release_cold_experts_mmap(
    file: &BssmFile,
    moe: &MoeLayerNames,
    tracker: &MoeExpertTracker,
    layer_idx: usize,
    aggressive: bool,
) -> usize {
    let mut released = 0usize;
    for (e_idx, exp) in moe.experts.iter().enumerate() {
        if tracker.tier_of(layer_idx, e_idx) == MoeExpertTier::HotVram {
            continue;
        }
        for name in [&exp.gate_proj_w, &exp.up_proj_w, &exp.down_proj_w] {
            if let Some(bytes) = file.tensor_bytes(name) {
                release_idle_mmap_slice(bytes, aggressive);
            }
        }
        released += 1;
    }
    released
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_topk_softmax_picks_highest_and_sums_to_one() {
        let logits = [0.2, 2.5, -1.0, 1.5, 0.0, 3.0];
        let mut idx = [0usize; 2];
        let mut w = [0.0f32; 2];
        route_topk_softmax(&logits, 2, &mut idx, &mut w);
        assert_eq!(idx, [5, 1]);
        assert!(w[0] > w[1]);
        assert!((w[0] + w[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lfu_tracker_promotes_zipf_hot_experts() {
        let mut tracker = MoeExpertTracker::new(&[Some((8, 2))]);
        // Initially experts 0 and 1 are in hot_set; hammer expert 6 -> promoted!
        for _ in 0..5 {
            tracker.record_dispatch(0, &[6, 7]);
        }
        let stats = tracker.stats();
        assert_eq!(stats.total_dispatches, 10);
        assert!(stats.hot_vram_hits > 0, "Zipf-hot experts should promote into HotVram");
    }
}
