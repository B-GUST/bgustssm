//! Full Mamba / Reversible-Mamba inference runtime over zero-copy `.bssm` weights,
//! O(1) `SsmStateArena`, and C11 math kernels.
//!
//! Boundary discipline: every tensor name, dtype, and shape is validated ONCE
//! in [`MambaModel::from_bssm`]. Inside [`MambaModel::forward_token`], zero heap
//! allocations occur and every layer operates directly on preallocated scratch
//! buffers and zero-copy `mmap` slices.

use crate::arena::SsmStateArena;
use crate::format::{BssmFile, DType, ModelArch, FLAG_REVERSIBLE_COUPLING, FLAG_TIED_EMBEDDINGS};
use crate::kernels::{
    conv1d_step_f32, dequant_row_f32, mamba_scan_step_f32, matvec_f32, matvec_quant_f32,
    reversible_couple_f32, rmsnorm_f32, silu_f32,
};
use crate::quant::{Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK};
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
struct LayerTensorNames {
    norm_w: String,
    in_proj_w: String,
    conv1d_w: String,
    conv1d_b: Option<String>,
    x_proj_w: String,
    dt_proj_w: String,
    dt_proj_b: Option<String>,
    a_log: String,
    d_skip: Option<String>,
    out_proj_w: String,
    mlp: Option<LayerMlpNames>,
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
    mlp_gate: Vec<f32>,
    mlp_act: Vec<f32>,
    mlp_up: Vec<f32>,
    logits: Vec<f32>,
}

impl ScratchBuffers {
    fn new(
        d_model: usize,
        d_inner: usize,
        d_state: usize,
        dt_rank: usize,
        max_d_ff: usize,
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
            mlp_gate: vec![0.0; max_d_ff],
            mlp_act: vec![0.0; max_d_ff],
            mlp_up: vec![0.0; max_d_ff],
            logits: vec![0.0; vocab_size],
        }
    }
}

/// Complete, zero-copy Mamba / Reversible-Mamba autoregressive engine.
pub struct MambaModel {
    file: BssmFile,
    arena: SsmStateArena,
    scratch: ScratchBuffers,
    layers: Vec<LayerTensorNames>,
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
            matches!(file.config.quant, DType::F32 | DType::Q8_0 | DType::Q4_0),
            "unsupported .bssm quant {:?} (supported: F32, Q8_0, Q4_0)",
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

        // Infer dt_rank from layer 0's dt_proj.weight [d_inner, dt_rank]
        let dt_proj0 = file
            .tensor_info("backbone.layers.0.mixer.dt_proj.weight")
            .ok_or_else(|| anyhow!("missing backbone.layers.0.mixer.dt_proj.weight"))?;
        ensure!(
            dt_proj0.shape.len() == 2 && dt_proj0.shape[0] as usize == d_inner,
            "layer 0 dt_proj.weight must have shape [{d_inner}, dt_rank]"
        );
        let dt_rank = dt_proj0.shape[1] as usize;
        ensure!(dt_rank >= 1, "dt_rank must be >= 1");

        let mut layers = Vec::with_capacity(n_layers);
        let mut max_d_ff = 0usize;
        for i in 0..n_layers {
            let l = validate_layer_tensors(&file, i, d_model, d_inner, d_state, d_conv, dt_rank)?;
            if let Some(mlp) = &l.mlp {
                max_d_ff = max_d_ff.max(mlp.d_ff);
            }
            layers.push(l);
        }

        let arena = SsmStateArena::from_config(&file.config)?;
        let scratch = ScratchBuffers::new(d_model, d_inner, d_state, dt_rank, max_d_ff, vocab_size);

        Ok(Self {
            file,
            arena,
            scratch,
            layers,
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

    /// Idempotently zero all recurrent SSM/conv states without reallocating.
    pub fn reset(&mut self) {
        self.arena.reset();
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

    fn step_layer(&mut self, layer_idx: usize) -> Result<()> {
        let names = &self.layers[layer_idx];
        let d_model = self.d_model;
        let d_inner = self.d_inner;
        let d_state = self.d_state;
        let d_conv = self.d_conv;
        let dt_rank = self.dt_rank;

        let norm_w = tensor_slice(&self.file, &names.norm_w)?;
        let conv1d_w = tensor_slice(&self.file, &names.conv1d_w)?;
        let conv1d_b = names
            .conv1d_b
            .as_deref()
            .map(|n| tensor_slice(&self.file, n))
            .transpose()?;
        let dt_proj_b = names
            .dt_proj_b
            .as_deref()
            .map(|n| tensor_slice(&self.file, n))
            .transpose()?;
        let a_log = tensor_slice(&self.file, &names.a_log)?;
        let d_skip = names
            .d_skip
            .as_deref()
            .map(|n| tensor_slice(&self.file, n))
            .transpose()?;

        let (conv_state, ssm_state) = self
            .arena
            .layer_states_mut(layer_idx)
            .ok_or_else(|| anyhow!("invalid layer_idx {layer_idx}"))?;

        rmsnorm_f32(&mut self.scratch.normed, &self.scratch.hidden, norm_w, RMS_NORM_EPS)?;
        matvec_tensor(
            &self.file,
            &names.in_proj_w,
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
            &names.x_proj_w,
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
            &names.dt_proj_w,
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
            &names.out_proj_w,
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
        dt @ (DType::Q8_0 | DType::Q4_0) => {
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
        dt @ (DType::Q8_0 | DType::Q4_0) => {
            let bytes = file
                .tensor_bytes(name)
                .ok_or_else(|| anyhow!("missing bytes for '{name}'"))?;
            let block_bytes = if dt == DType::Q8_0 {
                Q8_0_BLOCK_BYTES
            } else {
                Q4_0_BLOCK_BYTES
            };
            let row_bytes = (d_model / QK) * block_bytes;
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
        matches!(info.dtype, DType::F32 | DType::Q8_0 | DType::Q4_0)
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
    let in_proj_w = format!("{p}.mixer.in_proj.weight");
    let conv1d_w = format!("{p}.mixer.conv1d.weight");
    let x_proj_w = format!("{p}.mixer.x_proj.weight");
    let dt_proj_w = format!("{p}.mixer.dt_proj.weight");
    let a_log = format!("{p}.mixer.A_log");
    let out_proj_w = format!("{p}.mixer.out_proj.weight");

    require_tensor_shape(file, &norm_w, &[d_model], false)?;
    require_tensor_shape(file, &in_proj_w, &[2 * d_inner, d_model], true)?;
    require_tensor_shape(file, &conv1d_w, &[d_inner, d_conv], false)?;
    require_tensor_shape(file, &x_proj_w, &[dt_rank + 2 * d_state, d_inner], true)?;
    require_tensor_shape(file, &dt_proj_w, &[d_inner, dt_rank], true)?;
    require_tensor_shape(file, &a_log, &[d_inner, d_state], false)?;
    require_tensor_shape(file, &out_proj_w, &[d_model, d_inner], true)?;

    let conv1d_b = optional_f32_tensor_shape(file, format!("{p}.mixer.conv1d.bias"), &[d_inner])?;
    let dt_proj_b = optional_f32_tensor_shape(file, format!("{p}.mixer.dt_proj.bias"), &[d_inner])?;
    let d_skip = optional_f32_tensor_shape(file, format!("{p}.mixer.D"), &[d_inner])?;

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

    Ok(LayerTensorNames {
        norm_w,
        in_proj_w,
        conv1d_w,
        conv1d_b,
        x_proj_w,
        dt_proj_w,
        dt_proj_b,
        a_log,
        d_skip,
        out_proj_w,
        mlp,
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
}
