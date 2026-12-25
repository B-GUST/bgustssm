//! Static O(1) State Arena for Mamba / Hybrid-SSM inference.
//!
//! All recurrent buffers (`conv_state`, `ssm_state`, and optional bounded
//! sliding-window KV ring buffers for `FLAG_HAS_HYBRID_ATTN` layers) are
//! allocated ONCE when a model is loaded. Decoding 10 tokens or 1,000,000
//! tokens uses the exact same fixed memory footprint with zero heap
//! allocations per step.

use crate::format::{FormatError, ModelConfig};
use serde::{Deserialize, Serialize};

/// Precision used for compressed O(1) recurrent state snapshots and multi-tenant
/// Neural State Git storage (vLLM/SGLang-inspired BF16/FP16 with stochastic rounding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum StatePrecision {
    /// Full IEEE-754 single precision (4 bytes/element, lossless).
    #[default]
    F32,
    /// Brain Float 16 (2 bytes/element, same dynamic range as F32, 50% RAM reduction).
    Bf16,
    /// IEEE-754 Half Precision FP16 (2 bytes/element, higher mantissa precision, 50% RAM reduction).
    Fp16,
}

impl StatePrecision {
    pub fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::Fp16 => 2,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "fp16" | "f16" | "half" => Some(Self::Fp16),
            _ => None,
        }
    }
}

/// Fast deterministic SplitMix64 PRNG for unbiased stochastic rounding.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Convert `f32` to `bf16` raw bits using either IEEE-754 round-to-nearest-even
/// (`rng == None`) or unbiased stochastic rounding (`rng == Some(...)`).
#[inline]
pub fn f32_to_bf16_bits(v: f32, rng: Option<&mut u64>) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve Inf and quiet NaN
        let high = (bits >> 16) as u16;
        return if (bits & 0x007F_FFFF) != 0 {
            high | 0x0040
        } else {
            high
        };
    }
    let rounded = if let Some(state) = rng {
        let rand16 = (splitmix64_next(state) & 0xFFFF) as u32;
        let mag = bits & 0x7FFF_FFFF;
        let sign = bits & 0x8000_0000;
        let sum = mag.saturating_add(rand16);
        // Clamp overflow to max finite BF16 (0x7F7F_0000) so recurrent states stay finite
        let clamped = sum.min(0x7F7F_FFFF);
        sign | clamped
    } else {
        let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
        bits.wrapping_add(rounding_bias)
    };
    (rounded >> 16) as u16
}

/// Decode `bf16` raw bits back to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to IEEE-754 `fp16` raw bits using either round-to-nearest-even
/// (`rng == None`) or unbiased stochastic rounding (`rng == Some(...)`).
#[inline]
pub fn f32_to_fp16_bits(v: f32, rng: Option<&mut u64>) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if frac != 0 {
            sign | 0x7E00 // quiet NaN
        } else {
            sign | 0x7C00 // Inf
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Clamp to max finite FP16 (65504.0) to protect recurrent stability
        return sign | 0x7BFF;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal FP16 range
        let mant = 0x0080_0000u32 | frac;
        let shift = (-14 - unbiased) as u32 + 13;
        let shifted = if let Some(state) = rng {
            let mask = (1u32 << shift) - 1;
            let r = (splitmix64_next(state) as u32) & mask;
            (mant.saturating_add(r)) >> shift
        } else {
            let half = 1u32 << (shift - 1);
            let lsb = (mant >> shift) & 1;
            (mant + half - 1 + lsb) >> shift
        };
        return sign | (shifted as u16).min(0x0400);
    }

    let h_exp = (unbiased + 15) as u32;
    let added = if let Some(state) = rng {
        let rand13 = (splitmix64_next(state) & 0x1FFF) as u32;
        frac + rand13
    } else {
        let lsb = (frac >> 13) & 1;
        frac + 0x0FFF + lsb
    };
    let (final_exp, final_frac) = if added >= 0x0080_0000 {
        (h_exp + 1, 0u32)
    } else {
        (h_exp, added >> 13)
    };
    if final_exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((final_exp as u16) << 10) | (final_frac as u16)
}

/// Decode IEEE-754 `fp16` raw bits back to `f32`.
#[inline]
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Compact, serializable O(1) snapshot of the recurrent state arena.
/// Cuts memory footprint by **50%** under `Bf16` / `Fp16` with optional
/// unbiased stochastic rounding for high-concurrency multi-tenant serving.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressedSsmStateSnapshot {
    pub precision: StatePrecision,
    pub steps_processed: u64,
    pub conv_len: usize,
    pub ssm_len: usize,
    pub kv_len: usize,
    pub payload: Vec<u8>,
}

impl CompressedSsmStateSnapshot {
    /// Exact payload memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.payload.len()
    }

    /// Equivalent uncompressed F32 snapshot size in bytes.
    pub fn uncompressed_bytes(&self) -> usize {
        (self.conv_len + self.ssm_len + self.kv_len * 2) * std::mem::size_of::<f32>()
    }

    /// Compression ratio relative to F32 (`2.0` for BF16/FP16, `1.0` for F32).
    pub fn compression_ratio(&self) -> f32 {
        if self.payload.is_empty() {
            return 1.0;
        }
        self.uncompressed_bytes() as f32 / self.payload.len() as f32
    }

    /// Reconstruct an F32 [`SsmStateSnapshot`] from this compressed representation.
    pub fn decompress(&self) -> Result<SsmStateSnapshot, FormatError> {
        let total_elems = self.conv_len + self.ssm_len + self.kv_len * 2;
        let expected_bytes = total_elems * self.precision.bytes_per_elem();
        if self.payload.len() != expected_bytes {
            return Err(FormatError::InvalidHyperparam {
                field: "compressed_state_snapshot",
                detail: "payload byte length does not match declared precision and dimensions",
            });
        }
        let mut flat = Vec::with_capacity(total_elems);
        match self.precision {
            StatePrecision::F32 => {
                for chunk in self.payload.chunks_exact(4) {
                    flat.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            StatePrecision::Bf16 => {
                for chunk in self.payload.chunks_exact(2) {
                    flat.push(bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
            StatePrecision::Fp16 => {
                for chunk in self.payload.chunks_exact(2) {
                    flat.push(fp16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            }
        }
        let mut offset = 0usize;
        let conv_states = flat[offset..offset + self.conv_len].to_vec();
        offset += self.conv_len;
        let ssm_states = flat[offset..offset + self.ssm_len].to_vec();
        offset += self.ssm_len;
        let k_rings = flat[offset..offset + self.kv_len].to_vec();
        offset += self.kv_len;
        let v_rings = flat[offset..offset + self.kv_len].to_vec();
        Ok(SsmStateSnapshot {
            conv_states,
            ssm_states,
            k_rings,
            v_rings,
            steps_processed: self.steps_processed,
        })
    }
}

fn encode_slice_with_precision(
    vals: &[f32],
    precision: StatePrecision,
    rng: &mut Option<u64>,
    out: &mut Vec<u8>,
) {
    match precision {
        StatePrecision::F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        StatePrecision::Bf16 => {
            for &v in vals {
                let bits = f32_to_bf16_bits(v, rng.as_mut());
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        StatePrecision::Fp16 => {
            for &v in vals {
                let bits = f32_to_fp16_bits(v, rng.as_mut());
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
}

/// Fixed O(1) sliding-window KV ring specification for a hybrid attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridKvSpec {
    pub layer_idx: usize,
    pub kv_dim: usize,
    pub window_size: usize,
}

#[derive(Debug, Clone, Copy)]
struct KvSlotLayout {
    offset: usize,
    len: usize,
}

/// Immutable O(1) snapshot of the recurrent state arena ("Git for Neural States").
#[derive(Debug, Clone, PartialEq)]
pub struct SsmStateSnapshot {
    pub conv_states: Vec<f32>,
    pub ssm_states: Vec<f32>,
    pub k_rings: Vec<f32>,
    pub v_rings: Vec<f32>,
    pub steps_processed: u64,
}

impl SsmStateSnapshot {
    /// Exact memory footprint of this state snapshot in bytes.
    pub fn memory_bytes(&self) -> usize {
        (self.conv_states.len()
            + self.ssm_states.len()
            + self.k_rings.len()
            + self.v_rings.len())
            * std::mem::size_of::<f32>()
    }

    /// Compress this F32 snapshot to `precision` (`F32`, `Bf16`, or `Fp16`).
    /// Pass `stochastic_seed = Some(seed)` to enable unbiased stochastic rounding
    /// (recommended for BF16/FP16 recurrent states to prevent systematic drift).
    pub fn compress(
        &self,
        precision: StatePrecision,
        stochastic_seed: Option<u64>,
    ) -> CompressedSsmStateSnapshot {
        let total_elems =
            self.conv_states.len() + self.ssm_states.len() + self.k_rings.len() + self.v_rings.len();
        let mut payload = Vec::with_capacity(total_elems * precision.bytes_per_elem());
        let mut rng = stochastic_seed;
        encode_slice_with_precision(&self.conv_states, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.ssm_states, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.k_rings, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.v_rings, precision, &mut rng, &mut payload);
        CompressedSsmStateSnapshot {
            precision,
            steps_processed: self.steps_processed,
            conv_len: self.conv_states.len(),
            ssm_len: self.ssm_states.len(),
            kv_len: self.k_rings.len(),
            payload,
        }
    }
}

/// Contiguous, pre-allocated recurrent state across all SSM and hybrid SWA layers.
#[derive(Debug, Clone)]
pub struct SsmStateArena {
    n_layers: usize,
    d_inner: usize,
    d_state: usize,
    conv_state_len: usize,
    conv_stride: usize,
    ssm_stride: usize,
    conv_states: Vec<f32>,
    ssm_states: Vec<f32>,
    kv_slots: Vec<Option<KvSlotLayout>>,
    k_rings: Vec<f32>,
    v_rings: Vec<f32>,
    steps_processed: u64,
}

impl SsmStateArena {
    /// Allocate the fixed O(1) state arena for pure SSM `config`.
    pub fn from_config(config: &ModelConfig) -> Result<Self, FormatError> {
        Self::from_config_with_hybrid(config, &[])
    }

    /// Allocate the fixed O(1) state arena for `config` plus bounded circular
    /// KV ring buffers for any `FLAG_HAS_HYBRID_ATTN` layers.
    pub fn from_config_with_hybrid(
        config: &ModelConfig,
        hybrid_specs: &[HybridKvSpec],
    ) -> Result<Self, FormatError> {
        config.validate()?;
        let n_layers = config.n_layers as usize;
        let d_inner = config.d_inner().ok_or(FormatError::InvalidHyperparam {
            field: "d_inner",
            detail: "overflow",
        })?;
        let d_state = config.d_state as usize;
        let conv_state_len = (config.d_conv as usize) - 1;

        let conv_stride = d_inner.checked_mul(conv_state_len).ok_or(
            FormatError::InvalidHyperparam {
                field: "conv_stride",
                detail: "overflow",
            },
        )?;
        let ssm_stride = d_inner.checked_mul(d_state).ok_or(
            FormatError::InvalidHyperparam {
                field: "ssm_stride",
                detail: "overflow",
            },
        )?;

        let total_conv = n_layers.checked_mul(conv_stride).ok_or(
            FormatError::InvalidHyperparam {
                field: "conv_states",
                detail: "overflow",
            },
        )?;
        let total_ssm = n_layers.checked_mul(ssm_stride).ok_or(
            FormatError::InvalidHyperparam {
                field: "ssm_states",
                detail: "overflow",
            },
        )?;

        let mut kv_slots = vec![None; n_layers];
        let mut total_kv = 0usize;
        for spec in hybrid_specs {
            if spec.layer_idx >= n_layers || spec.kv_dim == 0 || spec.window_size == 0 {
                return Err(FormatError::InvalidHyperparam {
                    field: "hybrid_kv",
                    detail: "invalid layer_idx, kv_dim, or window_size",
                });
            }
            let len = spec
                .window_size
                .checked_mul(spec.kv_dim)
                .ok_or(FormatError::InvalidHyperparam {
                    field: "hybrid_kv",
                    detail: "overflow",
                })?;
            let next_total = total_kv.checked_add(len).ok_or(FormatError::InvalidHyperparam {
                field: "hybrid_kv",
                detail: "overflow",
            })?;
            kv_slots[spec.layer_idx] = Some(KvSlotLayout {
                offset: total_kv,
                len,
            });
            total_kv = next_total;
        }

        Ok(Self {
            n_layers,
            d_inner,
            d_state,
            conv_state_len,
            conv_stride,
            ssm_stride,
            conv_states: vec![0.0f32; total_conv],
            ssm_states: vec![0.0f32; total_ssm],
            kv_slots,
            k_rings: vec![0.0f32; total_kv],
            v_rings: vec![0.0f32; total_kv],
            steps_processed: 0,
        })
    }

    /// Exact constant memory footprint in bytes (independent of sequence length).
    pub fn memory_bytes(&self) -> usize {
        (self.conv_states.len()
            + self.ssm_states.len()
            + self.k_rings.len()
            + self.v_rings.len())
            * std::mem::size_of::<f32>()
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn d_inner(&self) -> usize {
        self.d_inner
    }

    pub fn d_state(&self) -> usize {
        self.d_state
    }

    pub fn conv_state_len(&self) -> usize {
        self.conv_state_len
    }

    pub fn steps_processed(&self) -> u64 {
        self.steps_processed
    }

    pub fn record_step(&mut self) {
        self.steps_processed += 1;
    }

    /// Return disjoint mutable slices `(conv_state, ssm_state)` for `layer_idx`.
    /// Zero allocations.
    pub fn layer_states_mut(&mut self, layer_idx: usize) -> Option<(&mut [f32], &mut [f32])> {
        if layer_idx >= self.n_layers {
            return None;
        }
        let c_start = layer_idx * self.conv_stride;
        let s_start = layer_idx * self.ssm_stride;
        Some((
            &mut self.conv_states[c_start..c_start + self.conv_stride],
            &mut self.ssm_states[s_start..s_start + self.ssm_stride],
        ))
    }

    /// Return disjoint mutable sliding-window ring buffers `(k_ring, v_ring)`
    /// for hybrid attention layer `layer_idx`. Zero allocations.
    pub fn layer_kv_rings_mut(&mut self, layer_idx: usize) -> Option<(&mut [f32], &mut [f32])> {
        let slot = (*self.kv_slots.get(layer_idx)?)?;
        Some((
            &mut self.k_rings[slot.offset..slot.offset + slot.len],
            &mut self.v_rings[slot.offset..slot.offset + slot.len],
        ))
    }

    /// Idempotently zero all recurrent states and KV rings without reallocating memory.
    pub fn reset(&mut self) {
        self.conv_states.fill(0.0);
        self.ssm_states.fill(0.0);
        self.k_rings.fill(0.0);
        self.v_rings.fill(0.0);
        self.steps_processed = 0;
    }

    /// Capture an exact O(1) snapshot of all recurrent SSM/Conv1D and SWA KV ring states.
    pub fn snapshot(&self) -> SsmStateSnapshot {
        SsmStateSnapshot {
            conv_states: self.conv_states.clone(),
            ssm_states: self.ssm_states.clone(),
            k_rings: self.k_rings.clone(),
            v_rings: self.v_rings.clone(),
            steps_processed: self.steps_processed,
        }
    }

    /// Restore a previously captured [`SsmStateSnapshot`] in-place (zero reallocation).
    pub fn restore(&mut self, snap: &SsmStateSnapshot) -> Result<(), FormatError> {
        if snap.conv_states.len() != self.conv_states.len()
            || snap.ssm_states.len() != self.ssm_states.len()
            || snap.k_rings.len() != self.k_rings.len()
            || snap.v_rings.len() != self.v_rings.len()
        {
            return Err(FormatError::InvalidHyperparam {
                field: "state_snapshot",
                detail: "snapshot buffer dimensions do not match active arena",
            });
        }
        self.conv_states.copy_from_slice(&snap.conv_states);
        self.ssm_states.copy_from_slice(&snap.ssm_states);
        self.k_rings.copy_from_slice(&snap.k_rings);
        self.v_rings.copy_from_slice(&snap.v_rings);
        self.steps_processed = snap.steps_processed;
        Ok(())
    }

    /// Capture a compact O(1) snapshot compressed to `precision` (`Bf16` / `Fp16` = 50% RAM).
    pub fn snapshot_compressed(
        &self,
        precision: StatePrecision,
        stochastic_seed: Option<u64>,
    ) -> CompressedSsmStateSnapshot {
        let total_elems =
            self.conv_states.len() + self.ssm_states.len() + self.k_rings.len() + self.v_rings.len();
        let mut payload = Vec::with_capacity(total_elems * precision.bytes_per_elem());
        let mut rng = stochastic_seed;
        encode_slice_with_precision(&self.conv_states, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.ssm_states, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.k_rings, precision, &mut rng, &mut payload);
        encode_slice_with_precision(&self.v_rings, precision, &mut rng, &mut payload);
        CompressedSsmStateSnapshot {
            precision,
            steps_processed: self.steps_processed,
            conv_len: self.conv_states.len(),
            ssm_len: self.ssm_states.len(),
            kv_len: self.k_rings.len(),
            payload,
        }
    }

    /// Restore a [`CompressedSsmStateSnapshot`] into this arena without reallocating buffers.
    pub fn restore_compressed(
        &mut self,
        snap: &CompressedSsmStateSnapshot,
    ) -> Result<(), FormatError> {
        let decoded = snap.decompress()?;
        self.restore(&decoded)
    }

    /// Apply in-place round-trip quantization (`Bf16` / `Fp16`) with optional unbiased
    /// stochastic rounding directly to the active recurrent states.
    pub fn quantize_states_in_place(
        &mut self,
        precision: StatePrecision,
        stochastic_seed: Option<u64>,
    ) {
        if precision == StatePrecision::F32 {
            return;
        }
        let mut rng = stochastic_seed;
        for slice in [
            &mut self.conv_states,
            &mut self.ssm_states,
            &mut self.k_rings,
            &mut self.v_rings,
        ] {
            match precision {
                StatePrecision::F32 => {}
                StatePrecision::Bf16 => {
                    for v in slice.iter_mut() {
                        *v = bf16_bits_to_f32(f32_to_bf16_bits(*v, rng.as_mut()));
                    }
                }
                StatePrecision::Fp16 => {
                    for v in slice.iter_mut() {
                        *v = fp16_bits_to_f32(f32_to_fp16_bits(*v, rng.as_mut()));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{DType, ModelArch};

    fn test_cfg(n_layers: u32, d_model: u32, d_state: u32, d_conv: u32) -> ModelConfig {
        ModelConfig {
            arch: ModelArch::Mamba2,
            quant: DType::F32,
            n_layers,
            d_model,
            d_state,
            d_conv,
            expand: 2,
            n_heads: 4,
            vocab_size: 1024,
            flags: 0,
        }
    }

    #[test]
    fn arena_memory_is_constant_and_exact() {
        // Mamba-130M-like dimensions: 24 layers, d_model=768, expand=2 (d_inner=1536), d_state=16, d_conv=4
        let cfg = test_cfg(24, 768, 16, 4);
        let arena = SsmStateArena::from_config(&cfg).unwrap();
        let expected_conv = 24 * 1536 * 3 * 4;
        let expected_ssm = 24 * 1536 * 16 * 4;
        assert_eq!(arena.memory_bytes(), expected_conv + expected_ssm);
        // Entire 24-layer state for 130M model is under 3 MB regardless of context length!
        assert!(arena.memory_bytes() < 3 * 1024 * 1024);
    }

    #[test]
    fn arena_layer_slices_are_disjoint_and_reset_is_idempotent() {
        let cfg = test_cfg(2, 4, 4, 4);
        let mut arena = SsmStateArena::from_config(&cfg).unwrap();
        let initial_bytes = arena.memory_bytes();

        {
            let (conv0, ssm0) = arena.layer_states_mut(0).unwrap();
            conv0.fill(1.5);
            ssm0.fill(2.5);
        }
        {
            let (conv1, ssm1) = arena.layer_states_mut(1).unwrap();
            assert!(conv1.iter().all(|&v| v == 0.0));
            assert!(ssm1.iter().all(|&v| v == 0.0));
        }
        assert!(arena.layer_states_mut(2).is_none());

        arena.record_step();
        assert_eq!(arena.steps_processed(), 1);

        arena.reset();
        arena.reset(); // idempotent
        assert_eq!(arena.memory_bytes(), initial_bytes);
        assert_eq!(arena.steps_processed(), 0);
        let (conv0, ssm0) = arena.layer_states_mut(0).unwrap();
        assert!(conv0.iter().all(|&v| v == 0.0));
        assert!(ssm0.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn arena_snapshot_and_restore_preserves_exact_state() {
        let cfg = test_cfg(2, 4, 4, 4);
        let mut arena = SsmStateArena::from_config(&cfg).unwrap();
        {
            let (conv0, ssm0) = arena.layer_states_mut(0).unwrap();
            conv0.fill(3.25);
            ssm0.fill(-1.75);
        }
        arena.record_step();
        let snap = arena.snapshot();
        assert_eq!(snap.memory_bytes(), arena.memory_bytes());
        assert_eq!(snap.steps_processed, 1);

        arena.reset();
        assert_eq!(arena.steps_processed(), 0);

        arena.restore(&snap).unwrap();
        assert_eq!(arena.steps_processed(), 1);
        let (conv0, ssm0) = arena.layer_states_mut(0).unwrap();
        assert!(conv0.iter().all(|&v| (v - 3.25).abs() < 1e-6));
        assert!(ssm0.iter().all(|&v| (v + 1.75).abs() < 1e-6));
    }

    #[test]
    fn compressed_bf16_and_fp16_halve_memory_and_stochastic_rounding_is_unbiased() {
        let cfg = test_cfg(4, 16, 8, 4);
        let mut arena = SsmStateArena::from_config(&cfg).unwrap();
        let f32_bytes = arena.memory_bytes();

        for l in 0..4 {
            let (conv, ssm) = arena.layer_states_mut(l).unwrap();
            for (i, v) in conv.iter_mut().enumerate() {
                *v = ((i as f32) * 0.0137 - 0.5) * 1.25;
            }
            for (i, v) in ssm.iter_mut().enumerate() {
                *v = ((i as f32) * 0.0073 - 0.8) * 0.9;
            }
        }
        arena.record_step();

        let snap_bf16 = arena.snapshot_compressed(StatePrecision::Bf16, Some(42));
        let snap_fp16 = arena.snapshot_compressed(StatePrecision::Fp16, Some(42));
        assert_eq!(snap_bf16.memory_bytes() * 2, f32_bytes);
        assert_eq!(snap_fp16.memory_bytes() * 2, f32_bytes);
        assert!((snap_bf16.compression_ratio() - 2.0).abs() < 1e-6);
        assert!((snap_fp16.compression_ratio() - 2.0).abs() < 1e-6);

        let orig = arena.snapshot();
        arena.reset();
        arena.restore_compressed(&snap_fp16).unwrap();
        assert_eq!(arena.steps_processed(), 1);
        let max_err_fp16 = arena
            .snapshot()
            .ssm_states
            .iter()
            .zip(orig.ssm_states.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_fp16 < 0.02, "FP16 max error too large: {max_err_fp16}");

        // Verify unbiased expectation of stochastic rounding on BF16 and FP16
        let target_val = 1.002_13f32;
        let mut rng_bf = 123456789u64;
        let mut rng_fp = 987654321u64;
        let trials = 4096usize;
        let mean_bf: f64 = (0..trials)
            .map(|_| bf16_bits_to_f32(f32_to_bf16_bits(target_val, Some(&mut rng_bf))) as f64)
            .sum::<f64>()
            / trials as f64;
        let mean_fp: f64 = (0..trials)
            .map(|_| fp16_bits_to_f32(f32_to_fp16_bits(target_val, Some(&mut rng_fp))) as f64)
            .sum::<f64>()
            / trials as f64;
        assert!(
            (mean_bf - target_val as f64).abs() < 1.5e-3,
            "BF16 stochastic rounding biased: {mean_bf} vs {target_val}"
        );
        assert!(
            (mean_fp - target_val as f64).abs() < 2.0e-4,
            "FP16 stochastic rounding biased: {mean_fp} vs {target_val}"
        );
    }
}
