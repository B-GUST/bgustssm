//! `bgustssm` — Minimalist C11/CUDA + Rust inference engine for Mamba-2,
//! Hybrid SSM, and Reversible models with constant O(1) state memory.

pub mod arena;
pub mod format;
pub mod kernels;

pub use arena::SsmStateArena;
pub use format::{
    write_bssm_file, BssmFile, DType, FormatError, ModelArch, ModelConfig, TensorInfo, TensorInput,
    BSSM_MAGIC, BSSM_VERSION_V1, FLAG_HAS_HYBRID_ATTN, FLAG_REVERSIBLE_COUPLING,
    FLAG_TIED_EMBEDDINGS, PAGE_ALIGNMENT,
};
