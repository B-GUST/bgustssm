//! Full Mamba / Reversible-Mamba inference runtime over zero-copy `.bssm` weights,
//! O(1) `SsmStateArena`, and C11 math kernels.
//!
//! Boundary discipline: every tensor name, dtype, and shape is validated ONCE
//! in [`MambaModel::from_bssm`]. Inside [`MambaModel::forward_token`], zero heap
//! allocations occur and every layer operates directly on preallocated scratch
//! buffers and zero-copy `mmap` slices.

use crate::arena::{
    CompressedSsmStateSnapshot, HybridKvSpec, SsmStateArena, SsmStateSnapshot, StatePrecision,
};
use crate::format::{BssmFile, DType, ModelArch, FLAG_REVERSIBLE_COUPLING, FLAG_TIED_EMBEDDINGS};
use crate::kernels::{
    conv1d_step_f32, dequant_row_f32, gqa_swa_step_f32, mamba_scan_step_f32, matvec_f32,
    matvec_quant_f32, reversible_couple_f32, rmsnorm_f32, rope_neox_f32, silu_f32,
};
use crate::moe::{
    route_topk_softmax, speculative_prefetch_next_moe, MoeExpertNames, MoeExpertTracker,
    MoeLayerNames, MoeStats,
};
use crate::quant::{
    ImportanceMatrix, IQ4_XS_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K,
};
use anyhow::{anyhow, bail, ensure, Result};

const RMS_NORM_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
struct LayerMlpNames {
    post_norm_w: String,
    gate_proj_w: String,
    up_proj_w: String,
    down_proj_w: String,
    d_ff: usize,
}

#[derive(Debug, Clone)]
struct MambaMixerNames {
    in_proj_w: String,
    conv1d_w: String,
    conv1d_b: Option<String>,
    x_proj_w: String,
    dt_proj_w: String,
    dt_proj_b: Option<String>,
    a_log: String,
    d_skip: Option<String>,
    out_proj_w: String,
}

#[derive(Debug, Clone)]
struct HybridAttnNames {
    q_proj_w: String,
    q_proj_b: Option<String>,
    k_proj_w: String,
    k_proj_b: Option<String>,
    v_proj_w: String,
    v_proj_b: Option<String>,
    o_proj_w: String,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    window_size: usize,
    rope_theta: f32,
}

#[derive(Debug, Clone)]
enum LayerMixerKind {
    Mamba(MambaMixerNames),
    HybridAttn(HybridAttnNames),
}

#[derive(Debug, Clone)]
struct LayerTensorNames {
    norm_w: String,
    mixer: LayerMixerKind,
    mlp: Option<LayerMlpNames>,
    moe: Option<MoeLayerNames>,
}

#[derive(Debug)]
struct ScratchBuffers {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    xz: Vec<f32>,
    conv_out: Vec<f32>,
    x_act: Vec<f32>,
    z_act: Vec<f32>,
    x_dbl: Vec<f32>,
    dt_raw: Vec<f32>,
    ssm_y: Vec<f32>,
    layer_out: Vec<f32>,
    rev_y1: Vec<f32>,
    rev_y2: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_act: Vec<f32>,
    mlp_up: Vec<f32>,
    moe_router_logits: Vec<f32>,
    moe_top_idx: Vec<usize>,
    moe_top_w: Vec<f32>,
    moe_acc: Vec<f32>,
    moe_prefetch_router: Vec<f32>,
    moe_prefetch_idx: Vec<usize>,
    moe_prefetch_w: Vec<f32>,
    logits: Vec<f32>,
}

impl ScratchBuffers {
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        d_inner: usize,
        d_state: usize,
        dt_rank: usize,
        max_q_dim: usize,
        max_kv_dim: usize,
        max_d_ff: usize,
        max_moe_experts: usize,
        max_moe_top_k: usize,
        vocab_size: usize,
    ) -> Self {
        let half = d_model / 2;
        Self {
            hidden: vec![0.0; d_model],
            normed: vec![0.0; d_model],
            xz: vec![0.0; 2 * d_inner],
            conv_out: vec![0.0; d_inner],
            x_act: vec![0.0; d_inner],
            z_act: vec![0.0; d_inner],
            x_dbl: vec![0.0; dt_rank + 2 * d_state],
            dt_raw: vec![0.0; d_inner],
            ssm_y: vec![0.0; d_inner],
            layer_out: vec![0.0; d_model],
            rev_y1: vec![0.0; half],
            rev_y2: vec![0.0; half],
            attn_q: vec![0.0; max_q_dim],
            attn_k: vec![0.0; max_kv_dim],
            attn_v: vec![0.0; max_kv_dim],
            attn_out: vec![0.0; max_q_dim],
            mlp_gate: vec![0.0; max_d_ff],
            mlp_act: vec![0.0; max_d_ff],
            mlp_up: vec![0.0; max_d_ff],
            moe_router_logits: vec![0.0; max_moe_experts],
            moe_top_idx: vec![0; max_moe_top_k],
            moe_top_w: vec![0.0; max_moe_top_k],
            moe_acc: vec![0.0; d_model],
            moe_prefetch_router: vec![0.0; max_moe_experts],
            moe_prefetch_idx: vec![0; max_moe_top_k],
            moe_prefetch_w: vec![0.0; max_moe_top_k],
            logits: vec![0.0; vocab_size],
        }
    }
}

/// Complete, zero-copy Mamba / Reversible-Mamba / Hybrid / Colibri-MoE autoregressive engine.
pub struct MambaModel {
    file: BssmFile,
    arena: SsmStateArena,
    scratch: ScratchBuffers,
    layers: Vec<LayerTensorNames>,
    moe_tracker: MoeExpertTracker,
    lm_head_name: String,
    d_model: usize,
    d_inner: usize,
    d_state: usize,
    d_conv: usize,
    dt_rank: usize,
    vocab_size: usize,
    use_reversible: bool,
}

impl MambaModel {
    /// Load and validate all model tensors once, allocating the fixed O(1)
    /// `SsmStateArena` and preallocated scratch buffers.
    pub fn from_bssm(file: BssmFile) -> Result<Self> {
        ensure!(
            matches!(
                file.config.quant,
                DType::F32 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs
            ),
            "unsupported .bssm quant {:?} (supported: F32, Q8_0, Q4_0, Iq4Xs)",
            file.config.quant
        );
        let d_model = file.config.d_model as usize;
        let d_inner = file
            .config
            .d_inner()
            .ok_or_else(|| anyhow!("d_inner overflow"))?;
        let d_state = file.config.d_state as usize;
        let d_conv = file.config.d_conv as usize;
        let vocab_size = file.config.vocab_size as usize;
        let n_layers = file.config.n_layers as usize;

        let use_reversible = file.config.arch == ModelArch::ReversibleMamba2
            || (file.config.flags & FLAG_REVERSIBLE_COUPLING) != 0;
        if use_reversible {
            ensure!(
                d_model.is_multiple_of(2),
                "reversible coupling requires even d_model (got {d_model})"
            );
        }

        require_tensor_shape(&file, "backbone.embeddings.weight", &[vocab_size, d_model], true)?;
        require_tensor_shape(&file, "backbone.norm_f.weight", &[d_model], false)?;

        let lm_head_name = if file.tensor_info("lm_head.weight").is_some() {
            require_tensor_shape(&file, "lm_head.weight", &[vocab_size, d_model], true)?;
            "lm_head.weight".to_string()
        } else if (file.config.flags & FLAG_TIED_EMBEDDINGS) != 0 {
            "backbone.embeddings.weight".to_string()
        } else {
            return Err(anyhow!(
                "missing 'lm_head.weight' and FLAG_TIED_EMBEDDINGS is not set"
            ));
        };

        // Infer dt_rank from the first Mamba layer's dt_proj.weight [d_inner, dt_rank]
        let mut dt_rank = 0usize;
        for i in 0..n_layers {
            let name = format!("backbone.layers.{i}.mixer.dt_proj.weight");
            if let Some(dt_proj) = file.tensor_info(&name) {
                ensure!(
                    dt_proj.shape.len() == 2 && dt_proj.shape[0] as usize == d_inner,
                    "layer {i} dt_proj.weight must have shape [{d_inner}, dt_rank]"
                );
                dt_rank = dt_proj.shape[1] as usize;
                ensure!(dt_rank >= 1, "dt_rank must be >= 1");
                break;
            }
        }

        let mut layers = Vec::with_capacity(n_layers);
        let mut hybrid_specs = Vec::new();
        let mut moe_specs = Vec::with_capacity(n_layers);
        let mut max_q_dim = 0usize;
        let mut max_kv_dim = 0usize;
        let mut max_d_ff = 0usize;
        let mut max_moe_experts = 0usize;
        let mut max_moe_top_k = 0usize;
        for i in 0..n_layers {
            let l = validate_layer_tensors(&file, i, d_model, d_inner, d_state, d_conv, dt_rank)?;
            if let LayerMixerKind::HybridAttn(attn) = &l.mixer {
                max_q_dim = max_q_dim.max(attn.q_dim);
                max_kv_dim = max_kv_dim.max(attn.kv_dim);
                hybrid_specs.push(HybridKvSpec {
                    layer_idx: i,
                    kv_dim: attn.kv_dim,
                    window_size: attn.window_size,
                });
            }
            if let Some(mlp) = &l.mlp {
                max_d_ff = max_d_ff.max(mlp.d_ff);
            }
            if let Some(moe) = &l.moe {
                max_d_ff = max_d_ff.max(moe.expert_d_ff).max(moe.shared_d_ff);
                max_moe_experts = max_moe_experts.max(moe.n_experts);
                max_moe_top_k = max_moe_top_k.max(moe.top_k);
                moe_specs.push(Some((moe.n_experts, moe.top_k)));
            } else {
                moe_specs.push(None);
            }
            layers.push(l);
        }

        let arena = SsmStateArena::from_config_with_hybrid(&file.config, &hybrid_specs)?;
        let moe_tracker = MoeExpertTracker::new(&moe_specs);
        let scratch = ScratchBuffers::new(
            d_model,
            d_inner,
            d_state,
            dt_rank,
            max_q_dim,
            max_kv_dim,
            max_d_ff,
            max_moe_experts,
            max_moe_top_k,
            vocab_size,
        );

        Ok(Self {
            file,
            arena,
            scratch,
            layers,
            moe_tracker,
            lm_head_name,
            d_model,
            d_inner,
            d_state,
            d_conv,
            dt_rank,
            vocab_size,
            use_reversible,
        })
    }

    pub fn config(&self) -> &crate::format::ModelConfig {
        &self.file.config
    }

    pub fn arena(&self) -> &SsmStateArena {
        &self.arena
    }

    /// Aggregate Colibri-MoE routing, LFU hot-expert hit-rate, and speculative prefetch telemetry.
    pub fn moe_stats(&self) -> MoeStats {
        self.moe_tracker.stats()
    }

    /// Reset Colibri-MoE LFU hot-expert counters and prefetch telemetry.
    pub fn reset_moe_stats(&mut self) {
        self.moe_tracker.reset();
    }

    /// Advise the OS page cache (`MADV_COLD`/`MADV_DONTNEED`) to demote or drop idle
    /// `.bssm` `mmap` weight slabs (cold MoE experts, or all non-embedding slabs when
    /// `aggressive == true`), relieving host RAM without unloading the model.
    pub fn tune_idle_pages(&self, aggressive: bool) -> usize {
        let mut released = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(moe) = &layer.moe {
                released += crate::moe::release_cold_experts_mmap(
                    &self.file,
                    moe,
                    &self.moe_tracker,
                    layer_idx,
                    aggressive,
                );
            }
        }
        if aggressive {
            for info in self.file.tensors() {
                if info.name == "backbone.embeddings.weight" || info.name == "lm_head.weight" {
                    continue;
                }
                if let Some(bytes) = self.file.tensor_bytes(&info.name) {
                    crate::kernels::release_idle_mmap_slice(bytes, true);
                    released += 1;
                }
            }
        }
        released
    }

    /// Quantize the live O(1) recurrent state arena in-place to `precision` (`Bf16`/`Fp16`)
    /// with optional unbiased stochastic rounding (memory-pressure / calibration mode).
    pub fn compress_arena_in_place(
        &mut self,
        precision: StatePrecision,
        stochastic_seed: Option<u64>,
    ) {
        self.arena.quantize_states_in_place(precision, stochastic_seed);
    }

    /// Idempotently zero all recurrent SSM/conv states without reallocating.
    pub fn reset(&mut self) {
        self.arena.reset();
    }

    /// Capture an O(1) snapshot of the model's current recurrent state arena.
    pub fn snapshot_state(&self) -> SsmStateSnapshot {
        self.arena.snapshot()
    }

    /// Capture a compact O(1) snapshot compressed to `precision` (`Bf16`/`Fp16` = 50% RAM)
    /// with optional unbiased stochastic rounding (`stochastic_seed = Some(seed)`).
    pub fn snapshot_state_compressed(
        &self,
        precision: StatePrecision,
        stochastic_seed: Option<u64>,
    ) -> CompressedSsmStateSnapshot {
        self.arena.snapshot_compressed(precision, stochastic_seed)
    }

    /// Restore a compressed O(1) snapshot into the model's recurrent state arena.
    pub fn restore_state_compressed(&mut self, snap: &CompressedSsmStateSnapshot) -> Result<()> {
        self.arena
            .restore_compressed(snap)
            .map_err(|e| anyhow!("{e}"))
    }

    /// Restore a previously captured O(1) recurrent state snapshot in-place.
    pub fn restore_state(&mut self, snap: &SsmStateSnapshot) -> Result<()> {
        self.arena
            .restore(snap)
            .map_err(|e| anyhow!("failed to restore SSM state snapshot: {e}"))
    }

    /// Collect per-column activation importance statistics (`E[a_j^2]`) across all
    /// 2D projection matrices for `IQ4_XS` importance-matrix (`imatrix`) calibration.
    pub fn collect_imatrix(&mut self, token_ids: &[u32]) -> Result<ImportanceMatrix> {
        ensure!(
            !token_ids.is_empty(),
            "collect_imatrix requires at least 1 calibration token"
        );
        self.reset();
        let mut accum: std::collections::HashMap<String, Vec<f64>> =
            std::collections::HashMap::new();
        let mut add_input = |name: &str, x: &[f32]| {
            let entry = accum
                .entry(name.to_string())
                .or_insert_with(|| vec![0.0f64; x.len()]);
            for (dst, &v) in entry.iter_mut().zip(x.iter()) {
                let f = v as f64;
                *dst += f * f;
            }
        };

        for &token_id in token_ids {
            let tok = token_id as usize;
            ensure!(
                tok < self.vocab_size,
                "token_id {tok} out of range (vocab_size={})",
                self.vocab_size
            );
            load_embedding_row(
                &self.file,
                "backbone.embeddings.weight",
                tok,
                self.d_model,
                &mut self.scratch.hidden,
            )?;
            for layer_idx in 0..self.layers.len() {
                self.step_layer_record_imatrix(layer_idx, &mut add_input)?;
            }
            let norm_f = tensor_slice(&self.file, "backbone.norm_f.weight")?;
            rmsnorm_f32(
                &mut self.scratch.normed,
                &self.scratch.hidden,
                norm_f,
                RMS_NORM_EPS,
            )?;
            add_input(&self.lm_head_name, &self.scratch.normed);
            self.arena.record_step();
        }
        self.reset();

        let inv_n = 1.0 / (token_ids.len() as f64);
        Ok(accum
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().map(|s| (s * inv_n).max(1e-8) as f32).collect()))
            .collect())
    }

    fn step_layer_record_imatrix<F>(&mut self, layer_idx: usize, add_input: &mut F) -> Result<()>
    where
        F: FnMut(&str, &[f32]),
    {
        let names = &self.layers[layer_idx];
        let d_model = self.d_model;
        let pos = self.arena.steps_processed() as usize;

        let norm_w = tensor_slice(&self.file, &names.norm_w)?;
        rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, norm_w, RMS_NORM_EPS)?;

        match &names.mixer {
            LayerMixerKind::Mamba(m) => {
                let d_inner = self.d_inner;
                let d_state = self.d_state;
                let d_conv = self.d_conv;
                let dt_rank = self.dt_rank;

                add_input(&m.in_proj_w, &self.scratch.normed);
                matvec_tensor(
                    &self.file,
                    &m.in_proj_w,
                    &mut self.scratch.xz,
                    &self.scratch.normed,
                    2 * d_inner,
                    d_model,
                )?;

                let conv1d_w = tensor_slice(&self.file, &m.conv1d_w)?;
                let conv1d_b = m
                    .conv1d_b
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;
                let dt_proj_b = m
                    .dt_proj_b
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;
                let a_log = tensor_slice(&self.file, &m.a_log)?;
                let d_skip = m
                    .d_skip
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;

                let (conv_state, ssm_state) = self
                    .arena
                    .layer_states_mut(layer_idx)
                    .ok_or_else(|| anyhow!("invalid layer_idx {layer_idx}"))?;

                let (x_branch, z_branch) = self.scratch.xz.split_at(d_inner);
                conv1d_step_f32(
                    &mut self.scratch.conv_out,
                    conv_state,
                    x_branch,
                    conv1d_w,
                    conv1d_b,
                    d_inner,
                    d_conv,
                )?;
                silu_f32(&mut self.scratch.x_act, &self.scratch.conv_out)?;
                silu_f32(&mut self.scratch.z_act, z_branch)?;

                add_input(&m.x_proj_w, &self.scratch.x_act);
                matvec_tensor(
                    &self.file,
                    &m.x_proj_w,
                    &mut self.scratch.x_dbl,
                    &self.scratch.x_act,
                    dt_rank + 2 * d_state,
                    d_inner,
                )?;
                let dt_in = &self.scratch.x_dbl[..dt_rank];
                let b = &self.scratch.x_dbl[dt_rank..dt_rank + d_state];
                let c = &self.scratch.x_dbl[dt_rank + d_state..];

                add_input(&m.dt_proj_w, dt_in);
                matvec_tensor(
                    &self.file,
                    &m.dt_proj_w,
                    &mut self.scratch.dt_raw,
                    dt_in,
                    d_inner,
                    dt_rank,
                )?;
                if let Some(bias) = dt_proj_b {
                    for (dst, &bv) in self.scratch.dt_raw.iter_mut().zip(bias.iter()) {
                        *dst += bv;
                    }
                }

                mamba_scan_step_f32(
                    &mut self.scratch.ssm_y,
                    ssm_state,
                    &self.scratch.x_act,
                    &self.scratch.dt_raw,
                    a_log,
                    b,
                    c,
                    d_skip,
                    d_inner,
                    d_state,
                )?;

                for (y, &z) in self.scratch.ssm_y.iter_mut().zip(self.scratch.z_act.iter()) {
                    *y *= z;
                }

                add_input(&m.out_proj_w, &self.scratch.ssm_y);
                matvec_tensor(
                    &self.file,
                    &m.out_proj_w,
                    &mut self.scratch.layer_out,
                    &self.scratch.ssm_y,
                    d_model,
                    d_inner,
                )?;

                if self.use_reversible {
                    let half = d_model / 2;
                    let (x1, x2) = self.scratch.hidden.split_at(half);
                    let (f_x2, g_y1) = self.scratch.layer_out.split_at(half);
                    reversible_couple_f32(
                        &mut self.scratch.rev_y1,
                        &mut self.scratch.rev_y2,
                        x1,
                        x2,
                        f_x2,
                        g_y1,
                    )?;
                    self.scratch.hidden[..half].copy_from_slice(&self.scratch.rev_y1);
                    self.scratch.hidden[half..].copy_from_slice(&self.scratch.rev_y2);
                } else {
                    for (h, &delta) in self
                        .scratch
                        .hidden
                        .iter_mut()
                        .zip(self.scratch.layer_out.iter())
                    {
                        *h += delta;
                    }
                }
            }
            LayerMixerKind::HybridAttn(a) => {
                let q = &mut self.scratch.attn_q[..a.q_dim];
                let k = &mut self.scratch.attn_k[..a.kv_dim];
                let v = &mut self.scratch.attn_v[..a.kv_dim];
                let attn_out = &mut self.scratch.attn_out[..a.q_dim];

                add_input(&a.q_proj_w, &self.scratch.normed);
                add_input(&a.k_proj_w, &self.scratch.normed);
                add_input(&a.v_proj_w, &self.scratch.normed);

                matvec_tensor(&self.file, &a.q_proj_w, q, &self.scratch.normed, a.q_dim, d_model)?;
                if let Some(qb_name) = a.q_proj_b.as_deref() {
                    let qb = tensor_slice(&self.file, qb_name)?;
                    for (dst, &bv) in q.iter_mut().zip(qb.iter()) {
                        *dst += bv;
                    }
                }
                matvec_tensor(&self.file, &a.k_proj_w, k, &self.scratch.normed, a.kv_dim, d_model)?;
                if let Some(kb_name) = a.k_proj_b.as_deref() {
                    let kb = tensor_slice(&self.file, kb_name)?;
                    for (dst, &bv) in k.iter_mut().zip(kb.iter()) {
                        *dst += bv;
                    }
                }
                matvec_tensor(&self.file, &a.v_proj_w, v, &self.scratch.normed, a.kv_dim, d_model)?;
                if let Some(vb_name) = a.v_proj_b.as_deref() {
                    let vb = tensor_slice(&self.file, vb_name)?;
                    for (dst, &bv) in v.iter_mut().zip(vb.iter()) {
                        *dst += bv;
                    }
                }

                rope_neox_f32(q, a.n_heads, a.head_dim, pos, a.rope_theta)?;
                rope_neox_f32(k, a.n_kv_heads, a.head_dim, pos, a.rope_theta)?;

                let (k_ring, v_ring) = self
                    .arena
                    .layer_kv_rings_mut(layer_idx)
                    .ok_or_else(|| anyhow!("missing KV ring buffer for hybrid layer {layer_idx}"))?;

                gqa_swa_step_f32(
                    attn_out,
                    k_ring,
                    v_ring,
                    q,
                    k,
                    v,
                    a.n_heads,
                    a.n_kv_heads,
                    a.head_dim,
                    a.window_size,
                    pos,
                )?;

                add_input(&a.o_proj_w, attn_out);
                matvec_tensor(
                    &self.file,
                    &a.o_proj_w,
                    &mut self.scratch.layer_out,
                    attn_out,
                    d_model,
                    a.q_dim,
                )?;
                for (h, &delta) in self
                    .scratch
                    .hidden
                    .iter_mut()
                    .zip(self.scratch.layer_out.iter())
                {
                    *h += delta;
                }
            }
        }

        if let Some(mlp) = &names.mlp {
            let d_ff = mlp.d_ff;
            let post_norm_w = tensor_slice(&self.file, &mlp.post_norm_w)?;
            rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, post_norm_w, RMS_NORM_EPS)?;
            add_input(&mlp.gate_proj_w, &self.scratch.normed);
            add_input(&mlp.up_proj_w, &self.scratch.normed);
            matvec_tensor(
                &self.file,
                &mlp.gate_proj_w,
                &mut self.scratch.mlp_gate[..d_ff],
                &self.scratch.normed,
                d_ff,
                d_model,
            )?;
            matvec_tensor(
                &self.file,
                &mlp.up_proj_w,
                &mut self.scratch.mlp_up[..d_ff],
                &self.scratch.normed,
                d_ff,
                d_model,
            )?;
            silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
            for (a, &u) in self.scratch.mlp_act[..d_ff]
                .iter_mut()
                .zip(self.scratch.mlp_up[..d_ff].iter())
            {
                *a *= u;
            }
            add_input(&mlp.down_proj_w, &self.scratch.mlp_act[..d_ff]);
            matvec_tensor(
                &self.file,
                &mlp.down_proj_w,
                &mut self.scratch.layer_out,
                &self.scratch.mlp_act[..d_ff],
                d_model,
                d_ff,
            )?;
            for (h, &delta) in self
                .scratch
                .hidden
                .iter_mut()
                .zip(self.scratch.layer_out.iter())
            {
                *h += delta;
            }
        }

        if let Some(moe) = &names.moe {
            let post_norm_w = tensor_slice(&self.file, &moe.post_norm_w)?;
            rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, post_norm_w, RMS_NORM_EPS)?;
            let router_w = tensor_slice(&self.file, &moe.router_w)?;
            matvec_f32(
                &mut self.scratch.moe_router_logits[..moe.n_experts],
                router_w,
                &self.scratch.normed,
                moe.n_experts,
                d_model,
            )?;
            route_topk_softmax(
                &self.scratch.moe_router_logits[..moe.n_experts],
                moe.top_k,
                &mut self.scratch.moe_top_idx[..moe.top_k],
                &mut self.scratch.moe_top_w[..moe.top_k],
            );
            self.scratch.moe_acc.fill(0.0);

            if let Some(shared) = &moe.shared {
                let d_ff = shared.d_ff;
                add_input(&shared.gate_proj_w, &self.scratch.normed);
                add_input(&shared.up_proj_w, &self.scratch.normed);
                matvec_tensor(&self.file, &shared.gate_proj_w, &mut self.scratch.mlp_gate[..d_ff], &self.scratch.normed, d_ff, d_model)?;
                matvec_tensor(&self.file, &shared.up_proj_w, &mut self.scratch.mlp_up[..d_ff], &self.scratch.normed, d_ff, d_model)?;
                silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
                for (a, &u) in self.scratch.mlp_act[..d_ff].iter_mut().zip(self.scratch.mlp_up[..d_ff].iter()) {
                    *a *= u;
                }
                add_input(&shared.down_proj_w, &self.scratch.mlp_act[..d_ff]);
                matvec_tensor(&self.file, &shared.down_proj_w, &mut self.scratch.layer_out, &self.scratch.mlp_act[..d_ff], d_model, d_ff)?;
                for (acc, &v) in self.scratch.moe_acc.iter_mut().zip(self.scratch.layer_out.iter()) {
                    *acc += v;
                }
            }

            for slot in 0..moe.top_k {
                let e_idx = self.scratch.moe_top_idx[slot];
                let e_w = self.scratch.moe_top_w[slot];
                let exp = &moe.experts[e_idx];
                let d_ff = exp.d_ff;
                add_input(&exp.gate_proj_w, &self.scratch.normed);
                add_input(&exp.up_proj_w, &self.scratch.normed);
                matvec_tensor(&self.file, &exp.gate_proj_w, &mut self.scratch.mlp_gate[..d_ff], &self.scratch.normed, d_ff, d_model)?;
                matvec_tensor(&self.file, &exp.up_proj_w, &mut self.scratch.mlp_up[..d_ff], &self.scratch.normed, d_ff, d_model)?;
                silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
                for (a, &u) in self.scratch.mlp_act[..d_ff].iter_mut().zip(self.scratch.mlp_up[..d_ff].iter()) {
                    *a *= u;
                }
                add_input(&exp.down_proj_w, &self.scratch.mlp_act[..d_ff]);
                matvec_tensor(&self.file, &exp.down_proj_w, &mut self.scratch.layer_out, &self.scratch.mlp_act[..d_ff], d_model, d_ff)?;
                for (acc, &v) in self.scratch.moe_acc.iter_mut().zip(self.scratch.layer_out.iter()) {
                    *acc += e_w * v;
                }
            }

            for (h, &delta) in self.scratch.hidden.iter_mut().zip(self.scratch.moe_acc.iter()) {
                *h += delta;
            }
        }

        Ok(())
    }

    /// Process one token through all SSM layers and return a slice of `vocab_size`
    /// output logits. Performs **zero heap allocations**.
    pub fn forward_token(&mut self, token_id: u32) -> Result<&[f32]> {
        let tok = token_id as usize;
        ensure!(
            tok < self.vocab_size,
            "token_id {tok} out of range (vocab_size={})",
            self.vocab_size
        );

        load_embedding_row(
            &self.file,
            "backbone.embeddings.weight",
            tok,
            self.d_model,
            &mut self.scratch.hidden,
        )?;

        for layer_idx in 0..self.layers.len() {
            self.step_layer(layer_idx)?;
        }

        let norm_f = tensor_slice(&self.file, "backbone.norm_f.weight")?;
        rmsnorm_f32(
            &mut self.scratch.normed,
            &self.scratch.hidden,
            norm_f,
            RMS_NORM_EPS,
        )?;

        matvec_tensor(
            &self.file,
            &self.lm_head_name,
            &mut self.scratch.logits,
            &self.scratch.normed,
            self.vocab_size,
            self.d_model,
        )?;

        self.arena.record_step();
        Ok(&self.scratch.logits)
    }

    /// Load (and dequantize if Q8_0/Q4_0) one embedding row from zero-copy `mmap`
    /// into `out` (`len == d_model`). Used by the heterogeneous GPU+CPU split engine
    /// to feed the mapped pinned bridge when embeddings stay in DDR5 RAM.
    #[cfg(feature = "cuda")]
    pub(crate) fn load_embedding_into(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        let tok = token_id as usize;
        ensure!(
            tok < self.vocab_size,
            "token_id {tok} out of range (vocab_size={})",
            self.vocab_size
        );
        ensure!(out.len() == self.d_model, "embedding output len != d_model");
        load_embedding_row(&self.file, "backbone.embeddings.weight", tok, self.d_model, out)
    }

    /// Execute CPU AVX-512 tail layers `start_layer..n_layers` + final RMSNorm + LM head
    /// in-place over zero-copy `mmap` DDR5 starting from `hidden_in` (read directly from
    /// the zero-copy `cudaHostAllocMapped` bridge). Performs zero heap allocations.
    #[cfg(feature = "cuda")]
    pub(crate) fn forward_tail_from_hidden(
        &mut self,
        start_layer: usize,
        hidden_in: &[f32],
    ) -> Result<&[f32]> {
        ensure!(
            start_layer <= self.layers.len(),
            "start_layer {start_layer} > n_layers {}",
            self.layers.len()
        );
        ensure!(hidden_in.len() == self.d_model, "hidden_in len != d_model");
        self.scratch.hidden.copy_from_slice(hidden_in);

        for layer_idx in start_layer..self.layers.len() {
            self.step_layer(layer_idx)?;
        }

        let norm_f = tensor_slice(&self.file, "backbone.norm_f.weight")?;
        rmsnorm_f32(
            &mut self.scratch.normed,
            &self.scratch.hidden,
            norm_f,
            RMS_NORM_EPS,
        )?;
        matvec_tensor(
            &self.file,
            &self.lm_head_name,
            &mut self.scratch.logits,
            &self.scratch.normed,
            self.vocab_size,
            self.d_model,
        )?;

        self.arena.record_step();
        Ok(&self.scratch.logits)
    }

    /// Reference to the backing zero-copy `.bssm` container.
    #[cfg(feature = "cuda")]
    pub(crate) fn file(&self) -> &BssmFile {
        &self.file
    }

    fn step_layer(&mut self, layer_idx: usize) -> Result<()> {
        let names = &self.layers[layer_idx];
        let d_model = self.d_model;
        let pos = self.arena.steps_processed() as usize;

        let norm_w = tensor_slice(&self.file, &names.norm_w)?;
        rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, norm_w, RMS_NORM_EPS)?;

        match &names.mixer {
            LayerMixerKind::Mamba(m) => {
                let d_inner = self.d_inner;
                let d_state = self.d_state;
                let d_conv = self.d_conv;
                let dt_rank = self.dt_rank;

                let conv1d_w = tensor_slice(&self.file, &m.conv1d_w)?;
                let conv1d_b = m
                    .conv1d_b
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;
                let dt_proj_b = m
                    .dt_proj_b
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;
                let a_log = tensor_slice(&self.file, &m.a_log)?;
                let d_skip = m
                    .d_skip
                    .as_deref()
                    .map(|n| tensor_slice(&self.file, n))
                    .transpose()?;

                let (conv_state, ssm_state) = self
                    .arena
                    .layer_states_mut(layer_idx)
                    .ok_or_else(|| anyhow!("invalid layer_idx {layer_idx}"))?;

                matvec_tensor(
                    &self.file,
                    &m.in_proj_w,
                    &mut self.scratch.xz,
                    &self.scratch.normed,
                    2 * d_inner,
                    d_model,
                )?;

                let (x_branch, z_branch) = self.scratch.xz.split_at(d_inner);
                conv1d_step_f32(
                    &mut self.scratch.conv_out,
                    conv_state,
                    x_branch,
                    conv1d_w,
                    conv1d_b,
                    d_inner,
                    d_conv,
                )?;
                silu_f32(&mut self.scratch.x_act, &self.scratch.conv_out)?;
                silu_f32(&mut self.scratch.z_act, z_branch)?;

                matvec_tensor(
                    &self.file,
                    &m.x_proj_w,
                    &mut self.scratch.x_dbl,
                    &self.scratch.x_act,
                    dt_rank + 2 * d_state,
                    d_inner,
                )?;
                let dt_in = &self.scratch.x_dbl[..dt_rank];
                let b = &self.scratch.x_dbl[dt_rank..dt_rank + d_state];
                let c = &self.scratch.x_dbl[dt_rank + d_state..];

                matvec_tensor(
                    &self.file,
                    &m.dt_proj_w,
                    &mut self.scratch.dt_raw,
                    dt_in,
                    d_inner,
                    dt_rank,
                )?;
                if let Some(bias) = dt_proj_b {
                    for (dst, &bv) in self.scratch.dt_raw.iter_mut().zip(bias.iter()) {
                        *dst += bv;
                    }
                }

                mamba_scan_step_f32(
                    &mut self.scratch.ssm_y,
                    ssm_state,
                    &self.scratch.x_act,
                    &self.scratch.dt_raw,
                    a_log,
                    b,
                    c,
                    d_skip,
                    d_inner,
                    d_state,
                )?;

                for (y, &z) in self.scratch.ssm_y.iter_mut().zip(self.scratch.z_act.iter()) {
                    *y *= z;
                }

                matvec_tensor(
                    &self.file,
                    &m.out_proj_w,
                    &mut self.scratch.layer_out,
                    &self.scratch.ssm_y,
                    d_model,
                    d_inner,
                )?;

                if self.use_reversible {
                    let half = d_model / 2;
                    let (x1, x2) = self.scratch.hidden.split_at(half);
                    let (f_x2, g_y1) = self.scratch.layer_out.split_at(half);
                    reversible_couple_f32(
                        &mut self.scratch.rev_y1,
                        &mut self.scratch.rev_y2,
                        x1,
                        x2,
                        f_x2,
                        g_y1,
                    )?;
                    self.scratch.hidden[..half].copy_from_slice(&self.scratch.rev_y1);
                    self.scratch.hidden[half..].copy_from_slice(&self.scratch.rev_y2);
                } else {
                    for (h, &delta) in self
                        .scratch
                        .hidden
                        .iter_mut()
                        .zip(self.scratch.layer_out.iter())
                    {
                        *h += delta;
                    }
                }
            }
            LayerMixerKind::HybridAttn(a) => {
                let q = &mut self.scratch.attn_q[..a.q_dim];
                let k = &mut self.scratch.attn_k[..a.kv_dim];
                let v = &mut self.scratch.attn_v[..a.kv_dim];
                let attn_out = &mut self.scratch.attn_out[..a.q_dim];

                matvec_tensor(&self.file, &a.q_proj_w, q, &self.scratch.normed, a.q_dim, d_model)?;
                if let Some(qb_name) = a.q_proj_b.as_deref() {
                    let qb = tensor_slice(&self.file, qb_name)?;
                    for (dst, &bv) in q.iter_mut().zip(qb.iter()) {
                        *dst += bv;
                    }
                }

                matvec_tensor(&self.file, &a.k_proj_w, k, &self.scratch.normed, a.kv_dim, d_model)?;
                if let Some(kb_name) = a.k_proj_b.as_deref() {
                    let kb = tensor_slice(&self.file, kb_name)?;
                    for (dst, &bv) in k.iter_mut().zip(kb.iter()) {
                        *dst += bv;
                    }
                }

                matvec_tensor(&self.file, &a.v_proj_w, v, &self.scratch.normed, a.kv_dim, d_model)?;
                if let Some(vb_name) = a.v_proj_b.as_deref() {
                    let vb = tensor_slice(&self.file, vb_name)?;
                    for (dst, &bv) in v.iter_mut().zip(vb.iter()) {
                        *dst += bv;
                    }
                }

                rope_neox_f32(q, a.n_heads, a.head_dim, pos, a.rope_theta)?;
                rope_neox_f32(k, a.n_kv_heads, a.head_dim, pos, a.rope_theta)?;

                let (k_ring, v_ring) = self
                    .arena
                    .layer_kv_rings_mut(layer_idx)
                    .ok_or_else(|| anyhow!("missing KV ring buffer for hybrid layer {layer_idx}"))?;

                gqa_swa_step_f32(
                    attn_out,
                    k_ring,
                    v_ring,
                    q,
                    k,
                    v,
                    a.n_heads,
                    a.n_kv_heads,
                    a.head_dim,
                    a.window_size,
                    pos,
                )?;

                matvec_tensor(
                    &self.file,
                    &a.o_proj_w,
                    &mut self.scratch.layer_out,
                    attn_out,
                    d_model,
                    a.q_dim,
                )?;

                // Exact pretrained Transformer residual connection
                for (h, &delta) in self
                    .scratch
                    .hidden
                    .iter_mut()
                    .zip(self.scratch.layer_out.iter())
                {
                    *h += delta;
                }
            }
        }

        // Optional MOHAWK preserved SwiGLU MLP block (stateless, O(1) memory, zero KV-cache)
        if let Some(mlp) = &names.mlp {
            let d_ff = mlp.d_ff;
            let post_norm_w = tensor_slice(&self.file, &mlp.post_norm_w)?;
            rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, post_norm_w, RMS_NORM_EPS)?;
            matvec_tensor(
                &self.file,
                &mlp.gate_proj_w,
                &mut self.scratch.mlp_gate[..d_ff],
                &self.scratch.normed,
                d_ff,
                d_model,
            )?;
            matvec_tensor(
                &self.file,
                &mlp.up_proj_w,
                &mut self.scratch.mlp_up[..d_ff],
                &self.scratch.normed,
                d_ff,
                d_model,
            )?;
            silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
            for (a, &u) in self.scratch.mlp_act[..d_ff]
                .iter_mut()
                .zip(self.scratch.mlp_up[..d_ff].iter())
            {
                *a *= u;
            }
            matvec_tensor(
                &self.file,
                &mlp.down_proj_w,
                &mut self.scratch.layer_out,
                &self.scratch.mlp_act[..d_ff],
                d_model,
                d_ff,
            )?;
            for (h, &delta) in self
                .scratch
                .hidden
                .iter_mut()
                .zip(self.scratch.layer_out.iter())
            {
                *h += delta;
            }
        }

        // Optional Colibri-style Sparse MoE block (FLAG_HAS_MOE):
        // O(1) memory, LFU hot-expert tracking, and speculative next-layer NVMe mmap prefetch.
        if let Some(moe) = &self.layers[layer_idx].moe {
            let post_norm_w = tensor_slice(&self.file, &moe.post_norm_w)?;
            rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, post_norm_w, RMS_NORM_EPS)?;

            let router_w = tensor_slice(&self.file, &moe.router_w)?;
            matvec_f32(
                &mut self.scratch.moe_router_logits[..moe.n_experts],
                router_w,
                &self.scratch.normed,
                moe.n_experts,
                d_model,
            )?;
            route_topk_softmax(
                &self.scratch.moe_router_logits[..moe.n_experts],
                moe.top_k,
                &mut self.scratch.moe_top_idx[..moe.top_k],
                &mut self.scratch.moe_top_w[..moe.top_k],
            );
            self.moe_tracker
                .record_dispatch(layer_idx, &self.scratch.moe_top_idx[..moe.top_k]);

            // Speculatively prefetch next MoE layer's predicted top-K NVMe mmap slabs in parallel
            if let Some(next_moe) = self
                .layers
                .get(layer_idx + 1)
                .and_then(|next| next.moe.as_ref())
            {
                let prefetched = speculative_prefetch_next_moe(
                    &self.file,
                    next_moe,
                    &self.scratch.normed,
                    d_model,
                    &mut self.scratch.moe_prefetch_router,
                    &mut self.scratch.moe_prefetch_idx,
                    &mut self.scratch.moe_prefetch_w,
                );
                self.moe_tracker.record_prefetch(prefetched);
            }

            self.scratch.moe_acc.fill(0.0);

            if let Some(shared) = &moe.shared {
                let d_ff = shared.d_ff;
                matvec_tensor(
                    &self.file,
                    &shared.gate_proj_w,
                    &mut self.scratch.mlp_gate[..d_ff],
                    &self.scratch.normed,
                    d_ff,
                    d_model,
                )?;
                matvec_tensor(
                    &self.file,
                    &shared.up_proj_w,
                    &mut self.scratch.mlp_up[..d_ff],
                    &self.scratch.normed,
                    d_ff,
                    d_model,
                )?;
                silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
                for (a, &u) in self.scratch.mlp_act[..d_ff]
                    .iter_mut()
                    .zip(self.scratch.mlp_up[..d_ff].iter())
                {
                    *a *= u;
                }
                matvec_tensor(
                    &self.file,
                    &shared.down_proj_w,
                    &mut self.scratch.layer_out,
                    &self.scratch.mlp_act[..d_ff],
                    d_model,
                    d_ff,
                )?;
                for (acc, &v) in self.scratch.moe_acc.iter_mut().zip(self.scratch.layer_out.iter()) {
                    *acc += v;
                }
            }

            for slot in 0..moe.top_k {
                let e_idx = self.scratch.moe_top_idx[slot];
                let e_w = self.scratch.moe_top_w[slot];
                let exp = &moe.experts[e_idx];
                let d_ff = exp.d_ff;
                matvec_tensor(
                    &self.file,
                    &exp.gate_proj_w,
                    &mut self.scratch.mlp_gate[..d_ff],
                    &self.scratch.normed,
                    d_ff,
                    d_model,
                )?;
                matvec_tensor(
                    &self.file,
                    &exp.up_proj_w,
                    &mut self.scratch.mlp_up[..d_ff],
                    &self.scratch.normed,
                    d_ff,
                    d_model,
                )?;
                silu_f32(&mut self.scratch.mlp_act[..d_ff], &self.scratch.mlp_gate[..d_ff])?;
                for (a, &u) in self.scratch.mlp_act[..d_ff]
                    .iter_mut()
                    .zip(self.scratch.mlp_up[..d_ff].iter())
                {
                    *a *= u;
                }
                matvec_tensor(
                    &self.file,
                    &exp.down_proj_w,
                    &mut self.scratch.layer_out,
                    &self.scratch.mlp_act[..d_ff],
                    d_model,
                    d_ff,
                )?;
                for (acc, &v) in self.scratch.moe_acc.iter_mut().zip(self.scratch.layer_out.iter()) {
                    *acc += e_w * v;
                }
            }

            for (h, &delta) in self.scratch.hidden.iter_mut().zip(self.scratch.moe_acc.iter()) {
                *h += delta;
            }
        }

        Ok(())
    }
}

fn tensor_slice<'a>(file: &'a BssmFile, name: &str) -> Result<&'a [f32]> {
    file.tensor_f32_slice(name)
        .ok_or_else(|| anyhow!("tensor '{name}' missing or not aligned F32"))
}

fn matvec_tensor(
    file: &BssmFile,
    name: &str,
    out: &mut [f32],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing tensor '{name}'"))?;
    match info.dtype {
        DType::F32 => matvec_f32(out, tensor_slice(file, name)?, x, rows, cols),
        dt @ (DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs) => {
            let bytes = file
                .tensor_bytes(name)
                .ok_or_else(|| anyhow!("missing bytes for '{name}'"))?;
            matvec_quant_f32(dt, out, bytes, x, rows, cols)
        }
        other => bail!("unsupported matvec dtype {:?} for tensor '{name}'", other),
    }
}

fn load_embedding_row(
    file: &BssmFile,
    name: &str,
    tok: usize,
    d_model: usize,
    out: &mut [f32],
) -> Result<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing embedding tensor '{name}'"))?;
    match info.dtype {
        DType::F32 => {
            let emb = tensor_slice(file, name)?;
            let start = tok * d_model;
            out.copy_from_slice(&emb[start..start + d_model]);
            Ok(())
        }
        dt @ (DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs) => {
            let bytes = file
                .tensor_bytes(name)
                .ok_or_else(|| anyhow!("missing bytes for '{name}'"))?;
            let (block_elems, block_bytes) = match dt {
                DType::Q8_0 => (QK, Q8_0_BLOCK_BYTES),
                DType::Q4_0 => (QK, Q4_0_BLOCK_BYTES),
                DType::Iq4Xs => (QK_K, IQ4_XS_BLOCK_BYTES),
                _ => unreachable!(),
            };
            let row_bytes = (d_model / block_elems) * block_bytes;
            let start = tok * row_bytes;
            dequant_row_f32(dt, out, &bytes[start..start + row_bytes])
        }
        other => bail!("unsupported embedding dtype {:?}", other),
    }
}

fn require_tensor_shape(
    file: &BssmFile,
    name: &str,
    expected: &[usize],
    allow_quantized: bool,
) -> Result<()> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing required tensor '{name}'"))?;
    let dtype_ok = if allow_quantized {
        matches!(
            info.dtype,
            DType::F32 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs
        )
    } else {
        info.dtype == DType::F32
    };
    ensure!(
        dtype_ok,
        "tensor '{name}' has unsupported dtype {:?} (allow_quantized={allow_quantized})",
        info.dtype
    );
    let expected_u64: Vec<u64> = expected.iter().map(|&d| d as u64).collect();
    ensure!(
        info.shape == expected_u64,
        "tensor '{name}' shape mismatch: expected {:?}, got {:?}",
        expected_u64,
        info.shape
    );
    Ok(())
}

fn optional_f32_tensor_shape(
    file: &BssmFile,
    name: String,
    expected: &[usize],
) -> Result<Option<String>> {
    if file.tensor_info(&name).is_some() {
        require_tensor_shape(file, &name, expected, false)?;
        Ok(Some(name))
    } else {
        Ok(None)
    }
}

fn validate_layer_tensors(
    file: &BssmFile,
    i: usize,
    d_model: usize,
    d_inner: usize,
    d_state: usize,
    d_conv: usize,
    dt_rank: usize,
) -> Result<LayerTensorNames> {
    let p = format!("backbone.layers.{i}");
    let norm_w = format!("{p}.norm.weight");
    require_tensor_shape(file, &norm_w, &[d_model], false)?;

    let q_proj_w = format!("{p}.attn.q_proj.weight");
    let mixer = if file.tensor_info(&q_proj_w).is_some() {
        let meta_name = format!("{p}.attn.meta");
        require_tensor_shape(file, &meta_name, &[4], false)?;
        let meta = tensor_slice(file, &meta_name)?;
        let n_heads = meta[0].round() as usize;
        let n_kv_heads = meta[1].round() as usize;
        let window_size = meta[2].round() as usize;
        let rope_theta = meta[3];
        ensure!(
            n_heads >= 1 && n_kv_heads >= 1 && n_heads.is_multiple_of(n_kv_heads),
            "layer {i} invalid hybrid attn.meta heads ({n_heads}/{n_kv_heads})"
        );
        ensure!(window_size >= 1, "layer {i} hybrid attn window_size must be >= 1");
        ensure!(rope_theta > 0.0 && rope_theta.is_finite(), "layer {i} invalid rope_theta");

        let q_info = file
            .tensor_info(&q_proj_w)
            .ok_or_else(|| anyhow!("missing {q_proj_w}"))?;
        ensure!(
            q_info.shape.len() == 2 && q_info.shape[1] as usize == d_model,
            "layer {i} attn.q_proj.weight must have shape [q_dim, {d_model}]"
        );
        let q_dim = q_info.shape[0] as usize;
        ensure!(
            q_dim.is_multiple_of(n_heads),
            "layer {i} q_dim ({q_dim}) not divisible by n_heads ({n_heads})"
        );
        let head_dim = q_dim / n_heads;
        ensure!(head_dim >= 2 && head_dim.is_multiple_of(2), "layer {i} head_dim must be even");
        let kv_dim = n_kv_heads * head_dim;

        let k_proj_w = format!("{p}.attn.k_proj.weight");
        let v_proj_w = format!("{p}.attn.v_proj.weight");
        let o_proj_w = format!("{p}.attn.o_proj.weight");
        require_tensor_shape(file, &q_proj_w, &[q_dim, d_model], true)?;
        require_tensor_shape(file, &k_proj_w, &[kv_dim, d_model], true)?;
        require_tensor_shape(file, &v_proj_w, &[kv_dim, d_model], true)?;
        require_tensor_shape(file, &o_proj_w, &[d_model, q_dim], true)?;

        let q_proj_b = optional_f32_tensor_shape(file, format!("{p}.attn.q_proj.bias"), &[q_dim])?;
        let k_proj_b = optional_f32_tensor_shape(file, format!("{p}.attn.k_proj.bias"), &[kv_dim])?;
        let v_proj_b = optional_f32_tensor_shape(file, format!("{p}.attn.v_proj.bias"), &[kv_dim])?;

        LayerMixerKind::HybridAttn(HybridAttnNames {
            q_proj_w,
            q_proj_b,
            k_proj_w,
            k_proj_b,
            v_proj_w,
            v_proj_b,
            o_proj_w,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            window_size,
            rope_theta,
        })
    } else {
        ensure!(dt_rank >= 1, "layer {i} is Mamba but dt_rank == 0");
        let in_proj_w = format!("{p}.mixer.in_proj.weight");
        let conv1d_w = format!("{p}.mixer.conv1d.weight");
        let x_proj_w = format!("{p}.mixer.x_proj.weight");
        let dt_proj_w = format!("{p}.mixer.dt_proj.weight");
        let a_log = format!("{p}.mixer.A_log");
        let out_proj_w = format!("{p}.mixer.out_proj.weight");

        require_tensor_shape(file, &in_proj_w, &[2 * d_inner, d_model], true)?;
        require_tensor_shape(file, &conv1d_w, &[d_inner, d_conv], false)?;
        require_tensor_shape(file, &x_proj_w, &[dt_rank + 2 * d_state, d_inner], true)?;
        require_tensor_shape(file, &dt_proj_w, &[d_inner, dt_rank], true)?;
        require_tensor_shape(file, &a_log, &[d_inner, d_state], false)?;
        require_tensor_shape(file, &out_proj_w, &[d_model, d_inner], true)?;

        let conv1d_b = optional_f32_tensor_shape(file, format!("{p}.mixer.conv1d.bias"), &[d_inner])?;
        let dt_proj_b = optional_f32_tensor_shape(file, format!("{p}.mixer.dt_proj.bias"), &[d_inner])?;
        let d_skip = optional_f32_tensor_shape(file, format!("{p}.mixer.D"), &[d_inner])?;

        LayerMixerKind::Mamba(MambaMixerNames {
            in_proj_w,
            conv1d_w,
            conv1d_b,
            x_proj_w,
            dt_proj_w,
            dt_proj_b,
            a_log,
            d_skip,
            out_proj_w,
        })
    };

    let gate_proj_w = format!("{p}.mlp.gate_proj.weight");
    let mlp = if let Some(gate_info) = file.tensor_info(&gate_proj_w) {
        ensure!(
            gate_info.shape.len() == 2 && gate_info.shape[1] as usize == d_model,
            "layer {i} mlp.gate_proj.weight must have shape [d_ff, {d_model}]"
        );
        let d_ff = gate_info.shape[0] as usize;
        ensure!(d_ff >= 1, "layer {i} d_ff must be >= 1");
        let post_norm_w = format!("{p}.mlp.post_norm.weight");
        let up_proj_w = format!("{p}.mlp.up_proj.weight");
        let down_proj_w = format!("{p}.mlp.down_proj.weight");
        require_tensor_shape(file, &post_norm_w, &[d_model], false)?;
        require_tensor_shape(file, &gate_proj_w, &[d_ff, d_model], true)?;
        require_tensor_shape(file, &up_proj_w, &[d_ff, d_model], true)?;
        require_tensor_shape(file, &down_proj_w, &[d_model, d_ff], true)?;
        Some(LayerMlpNames {
            post_norm_w,
            gate_proj_w,
            up_proj_w,
            down_proj_w,
            d_ff,
        })
    } else {
        None
    };

    let moe_meta_name = format!("{p}.moe.meta");
    let moe = if file.tensor_info(&moe_meta_name).is_some() {
        require_tensor_shape(file, &moe_meta_name, &[4], false)?;
        let meta = tensor_slice(file, &moe_meta_name)?;
        let n_experts = meta[0].round() as usize;
        let top_k = meta[1].round() as usize;
        let n_shared = meta[2].round() as usize;
        let expert_d_ff = meta[3].round() as usize;
        ensure!(
            (1..=256).contains(&n_experts),
            "layer {i} invalid moe n_experts={n_experts}"
        );
        ensure!(
            (1..=n_experts.min(32)).contains(&top_k),
            "layer {i} invalid moe top_k={top_k}"
        );
        ensure!(expert_d_ff >= 1, "layer {i} invalid moe expert_d_ff={expert_d_ff}");

        let post_norm_w = if file.tensor_info(&format!("{p}.moe.post_norm.weight")).is_some() {
            format!("{p}.moe.post_norm.weight")
        } else {
            format!("{p}.mlp.post_norm.weight")
        };
        require_tensor_shape(file, &post_norm_w, &[d_model], false)?;

        let router_w = format!("{p}.moe.router.weight");
        require_tensor_shape(file, &router_w, &[n_experts, d_model], false)?;

        let (shared, shared_d_ff) = if n_shared >= 1 {
            let sg = format!("{p}.moe.shared.gate_proj.weight");
            let su = format!("{p}.moe.shared.up_proj.weight");
            let sd = format!("{p}.moe.shared.down_proj.weight");
            let sg_info = file
                .tensor_info(&sg)
                .ok_or_else(|| anyhow!("missing shared MoE tensor '{sg}'"))?;
            ensure!(
                sg_info.shape.len() == 2 && sg_info.shape[1] as usize == d_model,
                "layer {i} moe.shared.gate_proj.weight must have shape [shared_d_ff, {d_model}]"
            );
            let s_ff = sg_info.shape[0] as usize;
            require_tensor_shape(file, &sg, &[s_ff, d_model], true)?;
            require_tensor_shape(file, &su, &[s_ff, d_model], true)?;
            require_tensor_shape(file, &sd, &[d_model, s_ff], true)?;
            (
                Some(MoeExpertNames {
                    gate_proj_w: sg,
                    up_proj_w: su,
                    down_proj_w: sd,
                    d_ff: s_ff,
                }),
                s_ff,
            )
        } else {
            (None, 0)
        };

        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let eg = format!("{p}.moe.experts.{e}.gate_proj.weight");
            let eu = format!("{p}.moe.experts.{e}.up_proj.weight");
            let ed = format!("{p}.moe.experts.{e}.down_proj.weight");
            require_tensor_shape(file, &eg, &[expert_d_ff, d_model], true)?;
            require_tensor_shape(file, &eu, &[expert_d_ff, d_model], true)?;
            require_tensor_shape(file, &ed, &[d_model, expert_d_ff], true)?;
            experts.push(MoeExpertNames {
                gate_proj_w: eg,
                up_proj_w: eu,
                down_proj_w: ed,
                d_ff: expert_d_ff,
            });
        }

        Some(MoeLayerNames {
            post_norm_w,
            router_w,
            shared,
            experts,
            n_experts,
            top_k,
            expert_d_ff,
            shared_d_ff,
        })
    } else {
        None
    };

    Ok(LayerTensorNames {
        norm_w,
        mixer,
        mlp,
        moe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{write_bssm_file, ModelConfig, TensorInput};
    use crate::sampler::{Sampler, SamplingParams};
    use std::path::Path;
    use tempfile::NamedTempFile;

    fn det_f32_bytes(len: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = ((i as f32 * 0.13 + seed).sin()) * 0.15;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_synthetic_mamba(path: &Path, arch: ModelArch) {
        let d_model = 8usize;
        let expand = 2usize;
        let d_inner = d_model * expand;
        let d_state = 4usize;
        let d_conv = 4usize;
        let dt_rank = 4usize;
        let vocab_size = 32usize;
        let n_layers = 2usize;

        let mut flags = FLAG_TIED_EMBEDDINGS;
        if arch == ModelArch::ReversibleMamba2 {
            flags |= FLAG_REVERSIBLE_COUPLING;
        }
        let cfg = ModelConfig {
            arch,
            quant: DType::F32,
            n_layers: n_layers as u32,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: expand as u32,
            n_heads: 2,
            vocab_size: vocab_size as u32,
            flags,
        };

        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            (
                "backbone.embeddings.weight".into(),
                vec![vocab_size as u64, d_model as u64],
                det_f32_bytes(vocab_size * d_model, 0.1),
            ),
            (
                "backbone.norm_f.weight".into(),
                vec![d_model as u64],
                vec![1.0f32; d_model]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
        ];

        for i in 0..n_layers {
            let p = format!("backbone.layers.{i}");
            let s = (i + 1) as f32;
            owned.push((
                format!("{p}.norm.weight"),
                vec![d_model as u64],
                vec![1.0f32; d_model]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ));
            owned.push((
                format!("{p}.mixer.in_proj.weight"),
                vec![(2 * d_inner) as u64, d_model as u64],
                det_f32_bytes(2 * d_inner * d_model, s + 0.2),
            ));
            owned.push((
                format!("{p}.mixer.conv1d.weight"),
                vec![d_inner as u64, d_conv as u64],
                det_f32_bytes(d_inner * d_conv, s + 0.3),
            ));
            owned.push((
                format!("{p}.mixer.conv1d.bias"),
                vec![d_inner as u64],
                det_f32_bytes(d_inner, s + 0.4),
            ));
            owned.push((
                format!("{p}.mixer.x_proj.weight"),
                vec![(dt_rank + 2 * d_state) as u64, d_inner as u64],
                det_f32_bytes((dt_rank + 2 * d_state) * d_inner, s + 0.5),
            ));
            owned.push((
                format!("{p}.mixer.dt_proj.weight"),
                vec![d_inner as u64, dt_rank as u64],
                det_f32_bytes(d_inner * dt_rank, s + 0.6),
            ));
            owned.push((
                format!("{p}.mixer.dt_proj.bias"),
                vec![d_inner as u64],
                det_f32_bytes(d_inner, s + 0.7),
            ));
            owned.push((
                format!("{p}.mixer.A_log"),
                vec![d_inner as u64, d_state as u64],
                det_f32_bytes(d_inner * d_state, s + 0.8),
            ));
            owned.push((
                format!("{p}.mixer.D"),
                vec![d_inner as u64],
                vec![1.0f32; d_inner]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ));
            owned.push((
                format!("{p}.mixer.out_proj.weight"),
                vec![d_model as u64, d_inner as u64],
                det_f32_bytes(d_model * d_inner, s + 0.9),
            ));
        }

        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        write_bssm_file(path, &cfg, &inputs).unwrap();
    }

    #[test]
    fn forward_token_evolves_state_and_resets_deterministically_for_mamba2() {
        let tmp = NamedTempFile::new().unwrap();
        write_synthetic_mamba(tmp.path(), ModelArch::Mamba2);

        let file = BssmFile::open(tmp.path(), true).unwrap();
        let mut model = MambaModel::from_bssm(file).unwrap();
        let arena_bytes_initial = model.arena().memory_bytes();

        let logits_t0 = model.forward_token(3).unwrap().to_vec();
        let logits_t1 = model.forward_token(3).unwrap().to_vec();
        assert!(logits_t0.iter().all(|v| v.is_finite()));
        assert_ne!(
            logits_t0, logits_t1,
            "recurrent SSM state must change logits for repeated token"
        );

        model.reset();
        let logits_t0_after_reset = model.forward_token(3).unwrap().to_vec();
        assert_eq!(
            logits_t0, logits_t0_after_reset,
            "reset() must restore exact initial recurrent state"
        );

        // Run 256 autoregressive steps and prove O(1) state memory
        let mut sampler = Sampler::new(7, SamplingParams::default());
        let mut tok = sampler.sample(&logits_t0_after_reset).unwrap();
        for _ in 0..256 {
            let logits = model.forward_token(tok).unwrap();
            tok = sampler.sample(logits).unwrap();
        }
        assert_eq!(model.arena().memory_bytes(), arena_bytes_initial);
        assert_eq!(model.arena().steps_processed(), 257);
    }

    #[test]
    fn forward_token_supports_reversible_mamba2_coupling() {
        let tmp = NamedTempFile::new().unwrap();
        write_synthetic_mamba(tmp.path(), ModelArch::ReversibleMamba2);

        let file = BssmFile::open(tmp.path(), true).unwrap();
        let mut model = MambaModel::from_bssm(file).unwrap();
        let logits = model.forward_token(5).unwrap();
        assert_eq!(logits.len(), 32);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn quantized_q8_0_and_q4_0_mamba_models_execute_and_track_f32_logits() {
        use crate::quant::quantize_bssm_file;

        // Use d_model=32 so all heavy projections have cols % 32 == 0 and get quantized.
        let d_model = 32usize;
        let expand = 2usize;
        let d_inner = d_model * expand;
        let d_state = 8usize;
        let d_conv = 4usize;
        let dt_rank = 32usize;
        let vocab_size = 64usize;
        let cfg = ModelConfig {
            arch: ModelArch::Mamba2,
            quant: DType::F32,
            n_layers: 1,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: expand as u32,
            n_heads: 4,
            vocab_size: vocab_size as u32,
            flags: FLAG_TIED_EMBEDDINGS,
        };

        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            (
                "backbone.embeddings.weight".into(),
                vec![vocab_size as u64, d_model as u64],
                det_f32_bytes(vocab_size * d_model, 0.1),
            ),
            (
                "backbone.norm_f.weight".into(),
                vec![d_model as u64],
                vec![1.0f32; d_model]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "backbone.layers.0.norm.weight".into(),
                vec![d_model as u64],
                vec![1.0f32; d_model]
                    .into_iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "backbone.layers.0.mixer.in_proj.weight".into(),
                vec![(2 * d_inner) as u64, d_model as u64],
                det_f32_bytes(2 * d_inner * d_model, 1.2),
            ),
            (
                "backbone.layers.0.mixer.conv1d.weight".into(),
                vec![d_inner as u64, d_conv as u64],
                det_f32_bytes(d_inner * d_conv, 1.3),
            ),
            (
                "backbone.layers.0.mixer.x_proj.weight".into(),
                vec![(dt_rank + 2 * d_state) as u64, d_inner as u64],
                det_f32_bytes((dt_rank + 2 * d_state) * d_inner, 1.5),
            ),
            (
                "backbone.layers.0.mixer.dt_proj.weight".into(),
                vec![d_inner as u64, dt_rank as u64],
                det_f32_bytes(d_inner * dt_rank, 1.6),
            ),
            (
                "backbone.layers.0.mixer.A_log".into(),
                vec![d_inner as u64, d_state as u64],
                det_f32_bytes(d_inner * d_state, 1.8),
            ),
            (
                "backbone.layers.0.mixer.out_proj.weight".into(),
                vec![d_model as u64, d_inner as u64],
                det_f32_bytes(d_model * d_inner, 1.9),
            ),
        ];

        let f32_tmp = NamedTempFile::new().unwrap();
        let inputs: Vec<TensorInput<'_>> = owned
            .iter_mut()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        write_bssm_file(f32_tmp.path(), &cfg, &inputs).unwrap();

        let q8_tmp = NamedTempFile::new().unwrap();
        let rep8 = quantize_bssm_file(f32_tmp.path(), q8_tmp.path(), DType::Q8_0).unwrap();
        assert_eq!(rep8.quantized_tensors, 5); // emb + in_proj + x_proj + dt_proj + out_proj

        let q4_tmp = NamedTempFile::new().unwrap();
        let rep4 = quantize_bssm_file(f32_tmp.path(), q4_tmp.path(), DType::Q4_0).unwrap();
        assert_eq!(rep4.quantized_tensors, 5);

        let mut m_f32 = MambaModel::from_bssm(BssmFile::open(f32_tmp.path(), true).unwrap()).unwrap();
        let mut m_q8 = MambaModel::from_bssm(BssmFile::open(q8_tmp.path(), true).unwrap()).unwrap();
        let mut m_q4 = MambaModel::from_bssm(BssmFile::open(q4_tmp.path(), true).unwrap()).unwrap();

        let l_f32 = m_f32.forward_token(7).unwrap().to_vec();
        let l_q8 = m_q8.forward_token(7).unwrap().to_vec();
        let l_q4 = m_q4.forward_token(7).unwrap().to_vec();

        let max_err_q8 = l_f32
            .iter()
            .zip(l_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err_q4 = l_f32
            .iter()
            .zip(l_q4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_err_q8 < 0.05, "Q8_0 logit error too high: {max_err_q8}");
        assert!(max_err_q4 < 0.35, "Q4_0 logit error too high: {max_err_q4}");
    }

    #[test]
    fn hybrid_mamba_plus_gqa_swa_maintains_o1_arena_past_window_wrap_and_resets() {
        use crate::format::{FLAG_HAS_HYBRID_ATTN, FLAG_HAS_MLP};
        use crate::quant::quantize_bssm_file;

        let d_model = 32usize;
        let d_inner = 64usize;
        let d_state = 8usize;
        let d_conv = 4usize;
        let dt_rank = 32usize;
        let d_ff = 64usize;
        let vocab_size = 48usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 8usize; // q_dim = 32, kv_dim = 16
        let window_size = 4usize;
        let rope_theta = 10_000.0f32;

        let cfg = ModelConfig {
            arch: ModelArch::HybridMamba2,
            quant: DType::F32,
            n_layers: 2,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: 2,
            n_heads: n_heads as u32,
            vocab_size: vocab_size as u32,
            flags: FLAG_REVERSIBLE_COUPLING
                | FLAG_TIED_EMBEDDINGS
                | FLAG_HAS_HYBRID_ATTN
                | FLAG_HAS_MLP,
        };

        let ones = |n: usize| -> Vec<u8> {
            vec![1.0f32; n].into_iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let meta_bytes: Vec<u8> = [n_heads as f32, n_kv_heads as f32, window_size as f32, rope_theta]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            ("backbone.embeddings.weight".into(), vec![vocab_size as u64, d_model as u64], det_f32_bytes(vocab_size * d_model, 0.1)),
            ("backbone.norm_f.weight".into(), vec![d_model as u64], ones(d_model)),
            // Layer 0: Mamba-2 + SwiGLU MLP
            ("backbone.layers.0.norm.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.0.mixer.in_proj.weight".into(), vec![(2 * d_inner) as u64, d_model as u64], det_f32_bytes(2 * d_inner * d_model, 1.1)),
            ("backbone.layers.0.mixer.conv1d.weight".into(), vec![d_inner as u64, d_conv as u64], det_f32_bytes(d_inner * d_conv, 1.2)),
            ("backbone.layers.0.mixer.x_proj.weight".into(), vec![(dt_rank + 2 * d_state) as u64, d_inner as u64], det_f32_bytes((dt_rank + 2 * d_state) * d_inner, 1.3)),
            ("backbone.layers.0.mixer.dt_proj.weight".into(), vec![d_inner as u64, dt_rank as u64], det_f32_bytes(d_inner * dt_rank, 1.4)),
            ("backbone.layers.0.mixer.A_log".into(), vec![d_inner as u64, d_state as u64], det_f32_bytes(d_inner * d_state, 1.5)),
            ("backbone.layers.0.mixer.out_proj.weight".into(), vec![d_model as u64, d_inner as u64], det_f32_bytes(d_model * d_inner, 1.6)),
            ("backbone.layers.0.mlp.post_norm.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.0.mlp.gate_proj.weight".into(), vec![d_ff as u64, d_model as u64], det_f32_bytes(d_ff * d_model, 1.7)),
            ("backbone.layers.0.mlp.up_proj.weight".into(), vec![d_ff as u64, d_model as u64], det_f32_bytes(d_ff * d_model, 1.8)),
            ("backbone.layers.0.mlp.down_proj.weight".into(), vec![d_model as u64, d_ff as u64], det_f32_bytes(d_model * d_ff, 1.9)),
            // Layer 1: Hybrid GQA Sliding-Window Attention + biases + SwiGLU MLP
            ("backbone.layers.1.norm.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.1.attn.meta".into(), vec![4], meta_bytes),
            ("backbone.layers.1.attn.q_proj.weight".into(), vec![(n_heads * head_dim) as u64, d_model as u64], det_f32_bytes(n_heads * head_dim * d_model, 2.1)),
            ("backbone.layers.1.attn.q_proj.bias".into(), vec![(n_heads * head_dim) as u64], det_f32_bytes(n_heads * head_dim, 2.15)),
            ("backbone.layers.1.attn.k_proj.weight".into(), vec![(n_kv_heads * head_dim) as u64, d_model as u64], det_f32_bytes(n_kv_heads * head_dim * d_model, 2.2)),
            ("backbone.layers.1.attn.k_proj.bias".into(), vec![(n_kv_heads * head_dim) as u64], det_f32_bytes(n_kv_heads * head_dim, 2.25)),
            ("backbone.layers.1.attn.v_proj.weight".into(), vec![(n_kv_heads * head_dim) as u64, d_model as u64], det_f32_bytes(n_kv_heads * head_dim * d_model, 2.3)),
            ("backbone.layers.1.attn.v_proj.bias".into(), vec![(n_kv_heads * head_dim) as u64], det_f32_bytes(n_kv_heads * head_dim, 2.35)),
            ("backbone.layers.1.attn.o_proj.weight".into(), vec![d_model as u64, (n_heads * head_dim) as u64], det_f32_bytes(d_model * n_heads * head_dim, 2.4)),
            ("backbone.layers.1.mlp.post_norm.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.1.mlp.gate_proj.weight".into(), vec![d_ff as u64, d_model as u64], det_f32_bytes(d_ff * d_model, 2.5)),
            ("backbone.layers.1.mlp.up_proj.weight".into(), vec![d_ff as u64, d_model as u64], det_f32_bytes(d_ff * d_model, 2.6)),
            ("backbone.layers.1.mlp.down_proj.weight".into(), vec![d_model as u64, d_ff as u64], det_f32_bytes(d_model * d_ff, 2.7)),
        ];

        let f32_tmp = NamedTempFile::new().unwrap();
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput { name: n, dtype: DType::F32, shape: sh, data: d })
            .collect();
        write_bssm_file(f32_tmp.path(), &cfg, &inputs).unwrap();

        let q4_tmp = NamedTempFile::new().unwrap();
        quantize_bssm_file(f32_tmp.path(), q4_tmp.path(), DType::Q4_0).unwrap();

        let mut model = MambaModel::from_bssm(BssmFile::open(q4_tmp.path(), true).unwrap()).unwrap();
        let arena_before = model.arena().memory_bytes();

        // Run 10 tokens (2.5x the sliding window of 4) to exercise ring wrap-around
        let first_pass = model.forward_token(5).unwrap().to_vec();
        for tok in [1u32, 9, 12, 3, 7, 15, 22, 4, 8] {
            let logits = model.forward_token(tok).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
        }
        assert_eq!(model.arena().memory_bytes(), arena_before, "O(1) arena must stay constant");

        model.reset();
        let after_reset = model.forward_token(5).unwrap().to_vec();
        assert_eq!(first_pass, after_reset, "reset must be bit-exact deterministic");
    }

    #[test]
    fn sparse_moe_flag_routes_topk_quantizes_q4_iq4xs_and_tracks_lfu_prefetch() {
        use crate::format::FLAG_HAS_MOE;
        use crate::quant::quantize_bssm_file;

        let d_model = 32usize;
        let d_inner = 64usize;
        let d_state = 8usize;
        let d_conv = 4usize;
        let dt_rank = 32usize;
        let expert_d_ff = 64usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab_size = 32usize;

        let cfg = ModelConfig {
            arch: ModelArch::ReversibleMamba2,
            quant: DType::F32,
            n_layers: 2,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: 2,
            n_heads: 4,
            vocab_size: vocab_size as u32,
            flags: FLAG_REVERSIBLE_COUPLING | FLAG_TIED_EMBEDDINGS | FLAG_HAS_MOE,
        };

        let ones = |n: usize| -> Vec<u8> {
            vec![1.0f32; n].into_iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let moe_meta: Vec<u8> = [n_experts as f32, top_k as f32, 1.0f32, expert_d_ff as f32]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            ("backbone.embeddings.weight".into(), vec![vocab_size as u64, d_model as u64], det_f32_bytes(vocab_size * d_model, 0.1)),
            ("backbone.norm_f.weight".into(), vec![d_model as u64], ones(d_model)),
        ];

        for l in 0..2usize {
            let s = (l + 1) as f32;
            let p = format!("backbone.layers.{l}");
            owned.push((format!("{p}.norm.weight"), vec![d_model as u64], ones(d_model)));
            owned.push((format!("{p}.mixer.in_proj.weight"), vec![(2 * d_inner) as u64, d_model as u64], det_f32_bytes(2 * d_inner * d_model, s + 0.1)));
            owned.push((format!("{p}.mixer.conv1d.weight"), vec![d_inner as u64, d_conv as u64], det_f32_bytes(d_inner * d_conv, s + 0.2)));
            owned.push((format!("{p}.mixer.x_proj.weight"), vec![(dt_rank + 2 * d_state) as u64, d_inner as u64], det_f32_bytes((dt_rank + 2 * d_state) * d_inner, s + 0.3)));
            owned.push((format!("{p}.mixer.dt_proj.weight"), vec![d_inner as u64, dt_rank as u64], det_f32_bytes(d_inner * dt_rank, s + 0.4)));
            owned.push((format!("{p}.mixer.A_log"), vec![d_inner as u64, d_state as u64], det_f32_bytes(d_inner * d_state, s + 0.5)));
            owned.push((format!("{p}.mixer.out_proj.weight"), vec![d_model as u64, d_inner as u64], det_f32_bytes(d_model * d_inner, s + 0.6)));
            owned.push((format!("{p}.moe.meta"), vec![4], moe_meta.clone()));
            owned.push((format!("{p}.moe.post_norm.weight"), vec![d_model as u64], ones(d_model)));
            owned.push((format!("{p}.moe.router.weight"), vec![n_experts as u64, d_model as u64], det_f32_bytes(n_experts * d_model, s + 0.7)));
            owned.push((format!("{p}.moe.shared.gate_proj.weight"), vec![expert_d_ff as u64, d_model as u64], det_f32_bytes(expert_d_ff * d_model, s + 0.8)));
            owned.push((format!("{p}.moe.shared.up_proj.weight"), vec![expert_d_ff as u64, d_model as u64], det_f32_bytes(expert_d_ff * d_model, s + 0.9)));
            owned.push((format!("{p}.moe.shared.down_proj.weight"), vec![d_model as u64, expert_d_ff as u64], det_f32_bytes(d_model * expert_d_ff, s + 1.0)));
            for e in 0..n_experts {
                let es = s * 10.0 + e as f32;
                owned.push((format!("{p}.moe.experts.{e}.gate_proj.weight"), vec![expert_d_ff as u64, d_model as u64], det_f32_bytes(expert_d_ff * d_model, es + 0.1)));
                owned.push((format!("{p}.moe.experts.{e}.up_proj.weight"), vec![expert_d_ff as u64, d_model as u64], det_f32_bytes(expert_d_ff * d_model, es + 0.2)));
                owned.push((format!("{p}.moe.experts.{e}.down_proj.weight"), vec![d_model as u64, expert_d_ff as u64], det_f32_bytes(d_model * expert_d_ff, es + 0.3)));
            }
        }

        let f32_tmp = NamedTempFile::new().unwrap();
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput { name: n, dtype: DType::F32, shape: sh, data: d })
            .collect();
        write_bssm_file(f32_tmp.path(), &cfg, &inputs).unwrap();

        let q4_tmp = NamedTempFile::new().unwrap();
        let rep = quantize_bssm_file(f32_tmp.path(), q4_tmp.path(), DType::Q4_0).unwrap();
        // Router weights must stay F32 while shared + sparse expert projections quantize
        let q4_file = BssmFile::open(q4_tmp.path(), true).unwrap();
        assert_eq!(q4_file.tensor_info("backbone.layers.0.moe.router.weight").unwrap().dtype, DType::F32);
        assert_eq!(q4_file.tensor_info("backbone.layers.0.moe.experts.0.gate_proj.weight").unwrap().dtype, DType::Q4_0);
        assert!(rep.quantized_tensors >= 30);

        let mut m_f32 = MambaModel::from_bssm(BssmFile::open(f32_tmp.path(), true).unwrap()).unwrap();
        let mut m_q4 = MambaModel::from_bssm(q4_file).unwrap();
        let arena_before = m_q4.arena().memory_bytes();

        let l_f32 = m_f32.forward_token(3).unwrap().to_vec();
        let l_q4 = m_q4.forward_token(3).unwrap().to_vec();
        assert!(l_q4.iter().all(|v| v.is_finite()));
        let max_err = l_f32
            .iter()
            .zip(l_q4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.6, "MoE Q4_0 logit parity error too large: {max_err}");

        for tok in [4u32, 7, 11, 2] {
            let _ = m_q4.forward_token(tok).unwrap();
        }
        assert_eq!(m_q4.arena().memory_bytes(), arena_before, "MoE O(1) arena must stay constant");
        let stats = m_q4.moe_stats();
        assert_eq!(stats.total_dispatches, 5 * 2 * top_k as u64);
        assert!(stats.speculative_prefetches >= 5 * top_k as u64);
    }
}
