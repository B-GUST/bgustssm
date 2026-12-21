//! Static O(1) State Arena for Mamba / SSM inference.
//!
//! All recurrent buffers (`conv_state` and `ssm_state`) are allocated once when
//! a model is loaded. Decoding 10 tokens or 1,000,000 tokens uses the exact
//! same fixed memory footprint with zero heap allocations per step.

use crate::format::{FormatError, ModelConfig};

/// Contiguous, pre-allocated recurrent state across all SSM layers.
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
    steps_processed: u64,
}

impl SsmStateArena {
    /// Allocate the fixed O(1) state arena for `config`.
    pub fn from_config(config: &ModelConfig) -> Result<Self, FormatError> {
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

        Ok(Self {
            n_layers,
            d_inner,
            d_state,
            conv_state_len,
            conv_stride,
            ssm_stride,
            conv_states: vec![0.0f32; total_conv],
            ssm_states: vec![0.0f32; total_ssm],
            steps_processed: 0,
        })
    }

    /// Exact constant memory footprint in bytes (independent of sequence length).
    pub fn memory_bytes(&self) -> usize {
        (self.conv_states.len() + self.ssm_states.len()) * std::mem::size_of::<f32>()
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

    /// Idempotently zero all recurrent states without reallocating memory.
    pub fn reset(&mut self) {
        self.conv_states.fill(0.0);
        self.ssm_states.fill(0.0);
        self.steps_processed = 0;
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
}
