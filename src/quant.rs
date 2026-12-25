//! Pure Rust block-wise `Q8_0`, `Q4_0`, and non-linear `IQ4_XS` quantization for `.bssm` v1 containers.
//!
//! Supported formats:
//! - `Q8_0` (block size 32): 34 bytes/block (`f16` scale + 32 × `i8`), ~3.76× compression vs F32.
//! - `Q4_0` (block size 32): 18 bytes/block (`f16` scale + 16 packed bytes, split-half layout), ~7.11× compression vs F32.
//! - `IQ4_XS` (super-block size 256, 4.25 bpw): 136 bytes/super-block (`f16` super-scale +
//!   `u16` high scale bits + `[u8; 4]` low scale nibbles + `[u8; 128]` non-linear 4-bit codes
//!   indexed into the Gaussian-optimal `KVALUES_IQ4NL` codebook, inspired by `ik_llama.cpp` MIT),
//!   ~7.53× compression vs F32 with substantially lower perplexity degradation than `Q4_0`.
//!
//! Smart mixed precision: sensitive 1D norms, `conv1d` weights/biases, `A_log`, `D`,
//! and projection biases stay in `F32`, while heavy 2D projections (`in_proj`, `x_proj`,
//! `dt_proj`, `out_proj`, hybrid `q/k/v/o_proj`, SwiGLU `gate/up/down_proj`,
//! `embeddings`, `lm_head`) quantize to `IQ4_XS` (when `cols % 256 == 0`, with graceful
//! fallback to `Q4_0` when `cols % 32 == 0`), `Q8_0`, or `Q4_0`.

use crate::convert::f16_bits_to_f32;
use crate::format::{BssmFile, BssmStreamWriter, DType};
use anyhow::{bail, ensure, Result};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

/// Per-tensor column importance statistics (`E[a_j^2]` collected from calibration activations)
/// used by `IQ4_XS` importance-weighted quantization (`imatrix`).
pub type ImportanceMatrix = HashMap<String, Vec<f32>>;

pub const QK: usize = 32;
pub const QK_K: usize = 256;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Non-linear 4-bit Gaussian-optimal codebook (`ik_llama.cpp` / `ggml` MIT reference).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Convert `f32` to IEEE-754 binary16 (half precision) bits with round-to-nearest-even.
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00 // Inf
        } else {
            sign | 0x7E00 // NaN
        };
    }

    let half_exp = exp - 112; // 127 - 15
    if half_exp >= 31 {
        return sign | 0x7BFF; // saturate to max finite f16 (65504.0)
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign; // underflow to signed zero
        }
        let m = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | (m as u16);
    }

    let rounded_mant = mant + 0x0000_1000;
    if rounded_mant >= 0x0080_0000 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

fn quantize_q8_0_into(src: &[f32], dst: &mut [u8]) {
    for (block, out) in src.chunks_exact(QK).zip(dst.chunks_exact_mut(Q8_0_BLOCK_BYTES)) {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = max_abs / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let scale_f16 = f32_to_f16_bits(scale);
        out[0..2].copy_from_slice(&scale_f16.to_le_bytes());
        for (slot, &v) in out[2..].iter_mut().zip(block.iter()) {
            *slot = (v * inv_scale).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

fn quantize_q4_0_into(src: &[f32], dst: &mut [u8]) {
    for (block, out) in src.chunks_exact(QK).zip(dst.chunks_exact_mut(Q4_0_BLOCK_BYTES)) {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = max_abs / 7.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let scale_f16 = f32_to_f16_bits(scale);
        out[0..2].copy_from_slice(&scale_f16.to_le_bytes());
        for i in 0..16 {
            let q_lo = ((block[i] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q_hi = ((block[i + 16] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            out[2 + i] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
        }
    }
}

#[inline]
fn nearest_iq4nl_index(v: f32) -> u8 {
    // Exact midpoints between consecutive KVALUES_IQ4NL entries (4-step branchless-friendly search).
    const MIDS: [f32; 15] = [
        -115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5, 7.0, 19.0, 31.5, 45.5, 61.0,
        79.0, 101.0,
    ];
    let mut lo = 0usize;
    if v >= MIDS[lo + 7] {
        lo += 8;
    }
    if v >= MIDS[lo + 3] {
        lo += 4;
    }
    if v >= MIDS[lo + 1] {
        lo += 2;
    }
    if lo < 15 && v >= MIDS[lo] {
        lo += 1;
    }
    lo as u8
}

/// Find the optimal sub-block scale `d_sub` for 32 weights using outlier-preserving
/// weighted least-squares (`w_j = sigma2 + x_j^2`, matching `ik_llama.cpp` `IQ4_XS`
/// philosophy) or explicit `imatrix` importance weights against `KVALUES_IQ4NL`.
#[inline]
fn fit_iq4nl_subblock_scale(x: &[f32], imp: Option<&[f32]>) -> f32 {
    let mut max_abs = 0.0f32;
    let mut max_signed = 0.0f32;
    let mut sum_sq = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
            max_signed = v;
        }
        sum_sq += v * v;
    }
    if max_abs == 0.0 {
        return 0.0;
    }

    // Outlier-preserving importance weight: protects heavy-tail weights (e.g. SwiGLU down_proj)
    // while keeping small weights accurately quantized.
    let sigma2 = (sum_sq / (x.len() as f32)).max(1e-12);
    let weight_at = |j: usize, xv: f32| -> f32 {
        match imp {
            Some(im) => im[j].max(1e-6),
            None => sigma2 + xv * xv,
        }
    };

    let eval_err = |d_cand: f32| -> f32 {
        if d_cand.abs() < 1e-30 {
            return f32::INFINITY;
        }
        let inv_d = 1.0 / d_cand;
        let mut err = 0.0f32;
        for (j, &xv) in x.iter().enumerate() {
            let q = nearest_iq4nl_index(xv * inv_d);
            let diff = xv - d_cand * (KVALUES_IQ4NL[q as usize] as f32);
            err += weight_at(j, xv) * diff * diff;
        }
        err
    };

    // Test both sign orientations (because KVALUES_IQ4NL spans [-127, +113]) + grid around max
    let mut best_d = -max_signed / 127.0;
    let mut best_err = eval_err(best_d);
    for &base_d in &[-max_signed / 127.0, max_signed / 113.0] {
        for &mult in &[0.85f32, 0.92, 1.0, 1.06] {
            let mut d = base_d * mult;
            for _ in 0..3 {
                if d.abs() < 1e-30 {
                    break;
                }
                let inv_d = 1.0 / d;
                let mut sum_xw = 0.0f32;
                let mut sum_ww = 0.0f32;
                for (j, &xv) in x.iter().enumerate() {
                    let q = nearest_iq4nl_index(xv * inv_d);
                    let k = KVALUES_IQ4NL[q as usize] as f32;
                    let w = weight_at(j, xv);
                    sum_xw += w * xv * k;
                    sum_ww += w * k * k;
                }
                if sum_ww > 0.0 {
                    d = sum_xw / sum_ww;
                }
            }
            let e = eval_err(d);
            if e < best_err {
                best_err = e;
                best_d = d;
            }
        }
    }
    best_d
}

fn quantize_iq4_xs_block_into(src_256: &[f32], imp_256: Option<&[f32]>, out_136: &mut [u8]) {
    let mut sub_scales = [0.0f32; 8];
    let mut max_scale = 0.0f32;

    for ib in 0..8 {
        let sub_x = &src_256[ib * QK..(ib + 1) * QK];
        let sub_imp = imp_256.map(|im| &im[ib * QK..(ib + 1) * QK]);
        let ds = fit_iq4nl_subblock_scale(sub_x, sub_imp);
        sub_scales[ib] = ds;
        max_scale = max_scale.max(ds.abs());
    }

    if max_scale == 0.0 {
        out_136.fill(0);
        // Encode ls = 0 (bias +32 => 0x20: low nibble 0, high 2 bits 0b10 per sub-block)
        out_136[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return;
    }

    // Precompute per-weight importance across the 256-weight super-block for global d refinement.
    let mut w256 = [1.0f32; QK_K];
    if let Some(im) = imp_256 {
        for j in 0..QK_K {
            w256[j] = im[j].max(1e-6);
        }
    } else {
        for ib in 0..8 {
            let sub_x = &src_256[ib * QK..(ib + 1) * QK];
            let sum_sq: f32 = sub_x.iter().map(|&v| v * v).sum();
            let sigma2 = (sum_sq / (QK as f32)).max(1e-12);
            for j in 0..QK {
                let xv = sub_x[j];
                w256[ib * QK + j] = sigma2 + xv * xv;
            }
        }
    }

    // Jointly optimize super-block scale `d` and 6-bit sub-block scales `ls[0..8]` under `w256`
    // (critical when one sub-block has a larger weight scale than higher-importance sub-blocks).
    let base_d = max_scale / 31.5;
    let mut best_d_eff = f16_bits_to_f32(f32_to_f16_bits(base_d));
    let mut best_ls = [0i32; 8];
    let mut best_err = f64::INFINITY;

    for &d_mult in &[1.0f32, 0.85, 0.70, 0.55, 1.08] {
        let d_cand_init = f16_bits_to_f32(f32_to_f16_bits(base_d * d_mult));
        if d_cand_init <= 0.0 {
            continue;
        }
        let inv_d_init = 1.0 / d_cand_init;
        let mut ls_arr = [0i32; 8];
        let mut sum_wxu = 0.0f64;
        let mut sum_wuu = 0.0f64;

        for ib in 0..8 {
            let ls = ((sub_scales[ib] * inv_d_init - 0.5).round() as i32).clamp(-32, 31);
            ls_arr[ib] = ls;
            let ls_f = ls as f32 + 0.5;
            let dl = d_cand_init * ls_f;
            let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..QK {
                let idx = ib * QK + j;
                let xv = src_256[idx];
                let q = nearest_iq4nl_index(xv * inv_dl);
                let u = (ls_f * (KVALUES_IQ4NL[q as usize] as f32)) as f64;
                let w = w256[idx] as f64;
                sum_wxu += w * (xv as f64) * u;
                sum_wuu += w * u * u;
            }
        }

        let mut d_eff = d_cand_init;
        if sum_wuu > 0.0 && sum_wxu > 0.0 {
            let d_ref = f16_bits_to_f32(f32_to_f16_bits((sum_wxu / sum_wuu) as f32));
            if d_ref > 0.0 {
                d_eff = d_ref;
            }
        }

        let mut err = 0.0f64;
        for (ib, &ls_val) in ls_arr.iter().enumerate() {
            let dl = d_eff * (ls_val as f32 + 0.5);
            let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..QK {
                let idx = ib * QK + j;
                let xv = src_256[idx];
                let q = nearest_iq4nl_index(xv * inv_dl);
                let diff = (xv - dl * (KVALUES_IQ4NL[q as usize] as f32)) as f64;
                err += (w256[idx] as f64) * diff * diff;
            }
        }
        if err < best_err {
            best_err = err;
            best_d_eff = d_eff;
            best_ls = ls_arr;
        }
    }

    let d_f16 = f32_to_f16_bits(best_d_eff);
    let d_eff = f16_bits_to_f32(d_f16);
    out_136[0..2].copy_from_slice(&d_f16.to_le_bytes());

    let mut scales_h: u16 = 0;
    let mut scales_l = [0u8; 4];
    let qs = &mut out_136[8..136];

    for ib in 0..8 {
        let ls = best_ls[ib];
        let ls_u = (ls + 32) as u8;
        if ib % 2 == 0 {
            scales_l[ib / 2] = ls_u & 0x0F;
        } else {
            scales_l[ib / 2] |= (ls_u & 0x0F) << 4;
        }
        scales_h |= (((ls_u >> 4) & 0x03) as u16) << (2 * ib);

        let dl = d_eff * (ls as f32 + 0.5);
        let inv_dl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
        let sub_x = &src_256[ib * QK..(ib + 1) * QK];
        let q_out = &mut qs[ib * 16..(ib + 1) * 16];
        for i in 0..16 {
            let q_lo = nearest_iq4nl_index(sub_x[i] * inv_dl);
            let q_hi = nearest_iq4nl_index(sub_x[i + 16] * inv_dl);
            q_out[i] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
        }
    }

    out_136[2..4].copy_from_slice(&scales_h.to_le_bytes());
    out_136[4..8].copy_from_slice(&scales_l);
}

fn quantize_iq4_xs_into(src: &[f32], dst: &mut [u8]) {
    for (blk, out) in src
        .chunks_exact(QK_K)
        .zip(dst.chunks_exact_mut(IQ4_XS_BLOCK_BYTES))
    {
        quantize_iq4_xs_block_into(blk, None, out);
    }
}

fn quantize_parallel_custom(
    src: &[f32],
    block_elems: usize,
    block_bytes: usize,
    kernel: fn(&[f32], &mut [u8]),
) -> Vec<u8> {
    let nb = src.len() / block_elems;
    let mut out = vec![0u8; nb * block_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    let min_blocks_parallel = if block_elems >= QK_K { 128 } else { 1024 };
    if nb < min_blocks_parallel || n_threads <= 1 {
        kernel(src, &mut out);
        return out;
    }

    let blocks_per_chunk = nb.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (src_chunk, dst_chunk) in src
            .chunks(blocks_per_chunk * block_elems)
            .zip(out.chunks_mut(blocks_per_chunk * block_bytes))
        {
            s.spawn(move || kernel(src_chunk, dst_chunk));
        }
    });
    out
}

/// Quantize a slice of `f32` values (length multiple of 32) into `Q8_0` blocks.
pub fn quantize_q8_0(src: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        src.len().is_multiple_of(QK),
        "Q8_0 requires length multiple of {QK} (got {})",
        src.len()
    );
    Ok(quantize_parallel_custom(src, QK, Q8_0_BLOCK_BYTES, quantize_q8_0_into))
}

/// Quantize a slice of `f32` values (length multiple of 32) into split-half `Q4_0` blocks.
pub fn quantize_q4_0(src: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        src.len().is_multiple_of(QK),
        "Q4_0 requires length multiple of {QK} (got {})",
        src.len()
    );
    Ok(quantize_parallel_custom(src, QK, Q4_0_BLOCK_BYTES, quantize_q4_0_into))
}

/// Quantize a slice of `f32` values (length multiple of 256) into non-linear `IQ4_XS` super-blocks (4.25 bpw).
pub fn quantize_iq4_xs(src: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        src.len().is_multiple_of(QK_K),
        "IQ4_XS requires length multiple of {QK_K} (got {})",
        src.len()
    );
    Ok(quantize_parallel_custom(
        src,
        QK_K,
        IQ4_XS_BLOCK_BYTES,
        quantize_iq4_xs_into,
    ))
}

/// Quantize a 2D row-major matrix `[rows, cols]` (`cols % 256 == 0`) into `IQ4_XS` with
/// optional per-column importance weights (`imatrix` of length `cols`).
pub fn quantize_iq4_xs_imatrix(
    src: &[f32],
    cols: usize,
    imatrix: Option<&[f32]>,
) -> Result<Vec<u8>> {
    ensure!(
        cols >= QK_K && cols.is_multiple_of(QK_K),
        "IQ4_XS imatrix requires cols multiple of {QK_K} (got {cols})"
    );
    ensure!(
        src.len().is_multiple_of(cols),
        "IQ4_XS imatrix src len ({}) not divisible by cols ({cols})",
        src.len()
    );
    let Some(im) = imatrix else {
        return quantize_iq4_xs(src);
    };
    ensure!(
        im.len() == cols,
        "imatrix length ({}) != cols ({cols})",
        im.len()
    );

    let nb_per_row = cols / QK_K;
    let rows = src.len() / cols;
    let row_bytes = nb_per_row * IQ4_XS_BLOCK_BYTES;
    let mut out = vec![0u8; rows * row_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    if rows * nb_per_row < 128 || n_threads <= 1 {
        for r in 0..rows {
            let row_src = &src[r * cols..(r + 1) * cols];
            let row_dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..nb_per_row {
                let s = &row_src[b * QK_K..(b + 1) * QK_K];
                let w = &im[b * QK_K..(b + 1) * QK_K];
                let d = &mut row_dst[b * IQ4_XS_BLOCK_BYTES..(b + 1) * IQ4_XS_BLOCK_BYTES];
                quantize_iq4_xs_block_into(s, Some(w), d);
            }
        }
        return Ok(out);
    }

    let rows_per_chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (src_chunk, dst_chunk) in src
            .chunks(rows_per_chunk * cols)
            .zip(out.chunks_mut(rows_per_chunk * row_bytes))
        {
            s.spawn(move || {
                let chunk_rows = src_chunk.len() / cols;
                for r in 0..chunk_rows {
                    let row_src = &src_chunk[r * cols..(r + 1) * cols];
                    let row_dst = &mut dst_chunk[r * row_bytes..(r + 1) * row_bytes];
                    for b in 0..nb_per_row {
                        let sb = &row_src[b * QK_K..(b + 1) * QK_K];
                        let wb = &im[b * QK_K..(b + 1) * QK_K];
                        let db = &mut row_dst[b * IQ4_XS_BLOCK_BYTES..(b + 1) * IQ4_XS_BLOCK_BYTES];
                        quantize_iq4_xs_block_into(sb, Some(wb), db);
                    }
                }
            });
        }
    });
    Ok(out)
}

/// Resolve the actual per-tensor quantization dtype for mixed-precision export.
/// For `IQ4_XS`, eligible 2D matrices with `cols % 256 == 0` use `IQ4_XS`;
/// matrices with `cols % 32 == 0` (e.g. smaller `d_model` or `dt_rank`) gracefully
/// fall back to `Q4_0`; sensitive 1D tensors stay `F32`.
pub fn resolve_tensor_quant_dtype(name: &str, shape: &[u64], target: DType) -> DType {
    if !should_quantize_tensor(name, shape) {
        return DType::F32;
    }
    let cols = shape[1];
    match target {
        DType::Q8_0 => DType::Q8_0,
        DType::Q4_0 => DType::Q4_0,
        DType::Iq4Xs => {
            if cols.is_multiple_of(QK_K as u64) {
                DType::Iq4Xs
            } else {
                DType::Q4_0
            }
        }
        _ => DType::F32,
    }
}

/// Encode an `f32` tensor payload directly to `(actual_dtype, bytes)` for streaming
/// `.bssm` export, applying mixed-precision `IQ4_XS`, `Q8_0`, or `Q4_0` quantization when eligible.
pub fn encode_f32_tensor_for_bssm(
    name: &str,
    shape: &[u64],
    floats: &[f32],
    target: DType,
) -> Result<(DType, Vec<u8>)> {
    let actual = resolve_tensor_quant_dtype(name, shape, target);
    match actual {
        DType::Iq4Xs => Ok((DType::Iq4Xs, quantize_iq4_xs(floats)?)),
        DType::Q8_0 => Ok((DType::Q8_0, quantize_q8_0(floats)?)),
        DType::Q4_0 => Ok((DType::Q4_0, quantize_q4_0(floats)?)),
        _ => {
            let mut bytes = Vec::with_capacity(floats.len() * 4);
            for &v in floats {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok((DType::F32, bytes))
        }
    }
}

pub fn dequantize_q8_0(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(Q8_0_BLOCK_BYTES),
        "invalid Q8_0 byte length"
    );
    let nb = bytes.len() / Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(nb * QK);
    for blk in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &b in &blk[2..] {
            out.push(scale * (b as i8 as f32));
        }
    }
    Ok(out)
}

pub fn dequantize_q4_0(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(Q4_0_BLOCK_BYTES),
        "invalid Q4_0 byte length"
    );
    let nb = bytes.len() / Q4_0_BLOCK_BYTES;
    let mut out = vec![0.0f32; nb * QK];
    for (b_idx, blk) in bytes.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
        let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b_idx * QK..(b_idx + 1) * QK];
        for i in 0..16 {
            let byte = blk[2 + i];
            dst[i] = scale * ((byte & 0x0F) as i32 - 8) as f32;
            dst[i + 16] = scale * ((byte >> 4) as i32 - 8) as f32;
        }
    }
    Ok(out)
}

pub fn dequantize_iq4_xs(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(IQ4_XS_BLOCK_BYTES),
        "invalid IQ4_XS byte length"
    );
    let nb = bytes.len() / IQ4_XS_BLOCK_BYTES;
    let mut out = vec![0.0f32; nb * QK_K];
    for (b_idx, blk) in bytes.chunks_exact(IQ4_XS_BLOCK_BYTES).enumerate() {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let dst_blk = &mut out[b_idx * QK_K..(b_idx + 1) * QK_K];

        for ib in 0..8 {
            let ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let ls_high = ((scales_h >> (2 * ib)) & 0x03) as u8;
            let ls = ((ls_low | (ls_high << 4)) as i32) - 32;
            let dl = d * (ls as f32 + 0.5);
            let q_sub = &qs[ib * 16..(ib + 1) * 16];
            let dst = &mut dst_blk[ib * QK..(ib + 1) * QK];
            for i in 0..16 {
                let byte = q_sub[i];
                dst[i] = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                dst[i + 16] = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
            }
        }
    }
    Ok(out)
}

/// Returns true for heavy projection/embedding matrices safe to quantize.
/// Sensitive SSM dynamics (`A_log`, `D`, `conv1d`, `norm`, biases) stay in `F32`.
pub fn should_quantize_tensor(name: &str, shape: &[u64]) -> bool {
    if shape.len() != 2 {
        return false;
    }
    let cols = shape[1];
    if !cols.is_multiple_of(QK as u64) {
        return false;
    }
    name.ends_with(".in_proj.weight")
        || name.ends_with(".x_proj.weight")
        || name.ends_with(".dt_proj.weight")
        || name.ends_with(".out_proj.weight")
        || name.ends_with(".attn.q_proj.weight")
        || name.ends_with(".attn.k_proj.weight")
        || name.ends_with(".attn.v_proj.weight")
        || name.ends_with(".attn.o_proj.weight")
        || name.ends_with(".mlp.gate_proj.weight")
        || name.ends_with(".mlp.up_proj.weight")
        || name.ends_with(".mlp.down_proj.weight")
        || (name.contains(".moe.")
            && (name.ends_with(".gate_proj.weight")
                || name.ends_with(".up_proj.weight")
                || name.ends_with(".down_proj.weight")))
        || name == "backbone.embeddings.weight"
        || name == "lm_head.weight"
}

#[derive(Debug, Clone, Serialize)]
pub struct QuantizeReport {
    pub target_dtype: DType,
    pub quantized_tensors: usize,
    pub kept_f32_tensors: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub compression_ratio: f64,
}

/// Quantize an F32 (or Q8_0) `.bssm` container into a mixed-precision `Q8_0`, `Q4_0`, or `IQ4_XS`
/// `.bssm` container (4096-byte aligned, verified CRC32).
pub fn quantize_bssm_file(
    in_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    target: DType,
) -> Result<QuantizeReport> {
    quantize_bssm_file_with_imatrix(in_path, out_path, target, None)
}

/// Quantize an F32 (or Q8_0) `.bssm` container using an optional activation-calibrated
/// [`ImportanceMatrix`] (`imatrix`) for SOTA `IQ4_XS` perplexity preservation.
pub fn quantize_bssm_file_with_imatrix(
    in_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    target: DType,
    imatrix: Option<&ImportanceMatrix>,
) -> Result<QuantizeReport> {
    if !matches!(target, DType::Q8_0 | DType::Q4_0 | DType::Iq4Xs) {
        bail!(
            "quantize_bssm_file supports Q8_0, Q4_0, or Iq4Xs (got {:?})",
            target
        );
    }

    let in_path = in_path.as_ref();
    let out_path = out_path.as_ref();
    let input_bytes = std::fs::metadata(in_path)?.len();
    let file = BssmFile::open(in_path, true)?;

    let mut out_cfg = file.config.clone();
    out_cfg.quant = target;
    let mut writer = BssmStreamWriter::create(out_path, &out_cfg, file.tensors().len())?;
    let mut quantized_tensors = 0usize;
    let mut kept_f32_tensors = 0usize;

    for info in file.tensors() {
        let can_requant = info.dtype == DType::F32
            || (info.dtype == DType::Q8_0 && matches!(target, DType::Q4_0 | DType::Iq4Xs));
        let actual_dt = if can_requant {
            resolve_tensor_quant_dtype(&info.name, &info.shape, target)
        } else {
            info.dtype
        };
        if can_requant && actual_dt != info.dtype && actual_dt != DType::F32 {
            let floats = match info.dtype {
                DType::F32 => file
                    .tensor_f32(&info.name)
                    .ok_or_else(|| anyhow::anyhow!("failed to read F32 tensor '{}'", info.name))?,
                DType::Q8_0 => {
                    let raw = file
                        .tensor_bytes(&info.name)
                        .ok_or_else(|| anyhow::anyhow!("missing Q8_0 bytes '{}'", info.name))?;
                    dequantize_q8_0(raw)?
                }
                _ => unreachable!(),
            };
            let cols = info.shape.get(1).copied().unwrap_or(0) as usize;
            let im_col = imatrix
                .and_then(|m| m.get(&info.name))
                .filter(|v| v.len() == cols)
                .map(|v| v.as_slice());
            let qbytes = match actual_dt {
                DType::Q8_0 => quantize_q8_0(&floats)?,
                DType::Q4_0 => quantize_q4_0(&floats)?,
                DType::Iq4Xs => quantize_iq4_xs_imatrix(&floats, cols, im_col)?,
                _ => unreachable!(),
            };
            writer.write_tensor(&info.name, actual_dt, &info.shape, &qbytes)?;
            quantized_tensors += 1;
        } else {
            let raw = file
                .tensor_bytes(&info.name)
                .ok_or_else(|| anyhow::anyhow!("missing tensor bytes '{}'", info.name))?;
            writer.write_tensor(&info.name, info.dtype, &info.shape, raw)?;
            kept_f32_tensors += 1;
        }
    }
    writer.finish()?;

    let output_bytes = std::fs::metadata(out_path)?.len();
    let compression_ratio = if output_bytes > 0 {
        input_bytes as f64 / output_bytes as f64
    } else {
        1.0
    };

    Ok(QuantizeReport {
        target_dtype: target,
        quantized_tensors,
        kept_f32_tensors,
        input_bytes,
        output_bytes,
        compression_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_preserves_standard_magnitudes() {
        for &v in &[0.0f32, 1.0, -2.5, 0.015625, 123.5, -0.00390625] {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            assert!((v - back).abs() <= 0.05, "v={v}, back={back}");
        }
    }

    #[test]
    fn q8_0_and_q4_0_roundtrip_accuracy() {
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.21).sin() * 2.0).collect();

        let q8 = quantize_q8_0(&src).unwrap();
        assert_eq!(q8.len(), 2 * Q8_0_BLOCK_BYTES);
        let d8 = dequantize_q8_0(&q8).unwrap();
        let max_err8 = src
            .iter()
            .zip(d8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err8 < 0.02, "Q8_0 max_err={max_err8}");

        let q4 = quantize_q4_0(&src).unwrap();
        assert_eq!(q4.len(), 2 * Q4_0_BLOCK_BYTES);
        let d4 = dequantize_q4_0(&q4).unwrap();
        let max_err4 = src
            .iter()
            .zip(d4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err4 < 0.25, "Q4_0 max_err={max_err4}");
    }

    #[test]
    fn iq4_xs_beats_q4_0_on_gaussian_weights_with_smaller_footprint() {
        // Deterministic Box-Muller Gaussian weights mimicking real LLM projection matrices
        let n = 4096usize;
        let mut src = Vec::with_capacity(n);
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) + 0.5) / ((1u32 << 24) as f32)
        };
        for _ in 0..(n / 2) {
            let u1 = next_u().max(1e-6);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            src.push(r * theta.cos() * 0.08);
            src.push(r * theta.sin() * 0.08);
        }

        let q4 = quantize_q4_0(&src).unwrap();
        let iq4 = quantize_iq4_xs(&src).unwrap();
        assert_eq!(iq4.len(), (n / QK_K) * IQ4_XS_BLOCK_BYTES);
        // 4.25 bpw (136 B / 256) strictly smaller than 4.50 bpw (144 B / 256)
        assert!(iq4.len() < q4.len(), "IQ4_XS ({}) must be smaller than Q4_0 ({})", iq4.len(), q4.len());

        let d_q4 = dequantize_q4_0(&q4).unwrap();
        let d_iq4 = dequantize_iq4_xs(&iq4).unwrap();
        let rmse = |a: &[f32], b: &[f32]| -> f32 {
            let mse = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / (a.len() as f32);
            mse.sqrt()
        };
        let rmse_q4 = rmse(&src, &d_q4);
        let rmse_iq4 = rmse(&src, &d_iq4);
        assert!(
            rmse_iq4 < rmse_q4,
            "IQ4_XS RMSE ({rmse_iq4:.6}) should beat Q4_0 RMSE ({rmse_q4:.6}) on Gaussian weights"
        );

        // Verify imatrix API protects high-importance columns
        let cols = 256usize;
        let mut im = vec![1.0f32; cols];
        for v in im.iter_mut().take(16) {
            *v = 100.0;
        }
        let iq4_im = quantize_iq4_xs_imatrix(&src, cols, Some(&im)).unwrap();
        assert_eq!(iq4_im.len(), iq4.len());
        let d_im = dequantize_iq4_xs(&iq4_im).unwrap();
        let imp_mse = |d: &[f32]| -> f32 {
            src.chunks_exact(cols)
                .zip(d.chunks_exact(cols))
                .map(|(r, rd)| {
                    r.iter()
                        .zip(rd.iter())
                        .zip(im.iter())
                        .map(|((a, b), &w)| w * (a - b) * (a - b))
                        .sum::<f32>()
                })
                .sum::<f32>()
        };
        assert!(
            imp_mse(&d_im) <= imp_mse(&d_iq4) * 1.01,
            "imatrix weighted MSE ({}) should improve over uniform ({})",
            imp_mse(&d_im),
            imp_mse(&d_iq4)
        );
    }
}
