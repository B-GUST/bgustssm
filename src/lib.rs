//! `bgustssm` — Minimalist 100% Rust + C11/SIMD inference engine for Mamba-2,
//! Hybrid SSM, and Reversible models with constant O(1) state memory and
//! on-the-fly `Q8_0`/`Q4_0` quantization.

pub mod arena;
pub mod convert;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod format;
pub mod kernels;
pub mod model;
pub mod quant;
pub mod sampler;

pub use arena::SsmStateArena;
pub use convert::convert_hf_dir_to_bssm;
#[cfg(feature = "cuda")]
pub use cuda::{
    cuda_device_info, CudaDeviceBuffer, CudaDeviceInfo, CudaMambaModel, CudaPinnedBuffer,
    CudaStream,
};
pub use format::{
    write_bssm_file, BssmFile, DType, FormatError, ModelArch, ModelConfig, TensorInfo, TensorInput,
    BSSM_MAGIC, BSSM_VERSION_V1, FLAG_HAS_HYBRID_ATTN, FLAG_REVERSIBLE_COUPLING,
    FLAG_TIED_EMBEDDINGS, PAGE_ALIGNMENT,
};
pub use kernels::simd_backend_name;
pub use model::MambaModel;
pub use quant::{quantize_bssm_file, QuantizeReport};
pub use sampler::{Sampler, SamplingParams};
