//! Pure Rust block-wise `Q8_0` and `Q4_0` quantization for `.bssm` v1 containers.
//!
//! Block size = 32 weights:
//! - `Q8_0`: 34 bytes/block (`f16` scale + 32 × `i8`), ~3.76× compression vs F32.
//! - `Q4_0`: 18 bytes/block (`f16` scale + 16 packed bytes, split-half layout:
//!   low nibble = `w[0..16] + 8`, high nibble = `w[16..32] + 8`), ~7.11× compression vs F32.
//!
//! Smart mixed precision (like `Q4_K_M` / `ik_llama.cpp`): sensitive 1D norms,
//! `conv1d` weights/biases, `A_log`, `D`, and `dt_proj.bias` stay in `F32`,
//! while heavy 2D projections (`in_proj`, `x_proj`, `dt_proj`, `out_proj`,
//! `embeddings`, `lm_head`) quantize to `Q8_0` or `Q4_0` when `cols % 32 == 0`.

use crate::convert::f16_bits_to_f32;
use crate::format::{BssmFile, BssmStreamWriter, DType};
use anyhow::{bail, ensure, Result};
use serde::Serialize;
use std::path::Path;

pub const QK: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4_0_BLOCK_BYTES: usize = 18;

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

fn quantize_parallel(
    src: &[f32],
    block_bytes: usize,
    kernel: fn(&[f32], &mut [u8]),
) -> Vec<u8> {
    let nb = src.len() / QK;
    let mut out = vec![0u8; nb * block_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    if nb < 1024 || n_threads <= 1 {
        kernel(src, &mut out);
        return out;
    }

    let blocks_per_chunk = nb.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (src_chunk, dst_chunk) in src
            .chunks(blocks_per_chunk * QK)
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
    Ok(quantize_parallel(src, Q8_0_BLOCK_BYTES, quantize_q8_0_into))
}

/// Quantize a slice of `f32` values (length multiple of 32) into split-half `Q4_0` blocks.
pub fn quantize_q4_0(src: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        src.len().is_multiple_of(QK),
        "Q4_0 requires length multiple of {QK} (got {})",
        src.len()
    );
    Ok(quantize_parallel(src, Q4_0_BLOCK_BYTES, quantize_q4_0_into))
}

/// Encode an `f32` tensor payload directly to `(actual_dtype, bytes)` for streaming
/// `.bssm` export, applying mixed-precision `Q8_0` or `Q4_0` quantization when eligible.
pub fn encode_f32_tensor_for_bssm(
    name: &str,
    shape: &[u64],
    floats: &[f32],
    target: DType,
) -> Result<(DType, Vec<u8>)> {
    if matches!(target, DType::Q8_0 | DType::Q4_0) && should_quantize_tensor(name, shape) {
        let bytes = match target {
            DType::Q8_0 => quantize_q8_0(floats)?,
            DType::Q4_0 => quantize_q4_0(floats)?,
            _ => unreachable!(),
        };
        return Ok((target, bytes));
    }
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for &v in floats {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((DType::F32, bytes))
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
        || name.ends_with(".mlp.gate_proj.weight")
        || name.ends_with(".mlp.up_proj.weight")
        || name.ends_with(".mlp.down_proj.weight")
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

/// Quantize an F32 `.bssm` container into a mixed-precision `Q8_0` or `Q4_0`
/// `.bssm` container (4096-byte aligned, verified CRC32).
pub fn quantize_bssm_file(
    in_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    target: DType,
) -> Result<QuantizeReport> {
    if !matches!(target, DType::Q8_0 | DType::Q4_0) {
        bail!("quantize_bssm_file supports Q8_0 or Q4_0 (got {:?})", target);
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
        if info.dtype == DType::F32 && should_quantize_tensor(&info.name, &info.shape) {
            let floats = file
                .tensor_f32(&info.name)
                .ok_or_else(|| anyhow::anyhow!("failed to read F32 tensor '{}'", info.name))?;
            let qbytes = match target {
                DType::Q8_0 => quantize_q8_0(&floats)?,
                DType::Q4_0 => quantize_q4_0(&floats)?,
                _ => unreachable!(),
            };
            writer.write_tensor(&info.name, target, &info.shape, &qbytes)?;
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
}
