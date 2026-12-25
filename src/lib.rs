//! `bgustssm` — Minimalist 100% Rust + C11/SIMD inference engine for Mamba-2,
//! Hybrid SSM, and Reversible models with constant O(1) state memory and
//! on-the-fly `Q8_0`/`Q4_0` quantization.

pub mod arena;
pub mod context_profiler;
pub mod convert;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod eval;
pub mod format;
pub mod kernels;
pub mod llm_judge;
pub mod matrix;
pub mod mlops_sink;
pub mod model;
pub mod moe;
pub mod pager;
pub mod perplexity;
pub mod quant;
pub mod sampler;

pub use arena::{
    bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp16_bits, fp16_bits_to_f32,
    CompressedSsmStateSnapshot, SsmStateArena, SsmStateSnapshot, StatePrecision,
};
pub use context_profiler::{
    logit_entropy_nats, ContextAction, ContextProfileSnapshot, ContextProfilerConfig,
    DynamicContextProfiler,
};
pub use convert::convert_hf_dir_to_bssm;
#[cfg(feature = "cuda")]
pub use cuda::{
    cuda_device_info, CudaDeviceBuffer, CudaDeviceInfo, CudaMambaModel, CudaMappedBuffer,
    CudaPagedMambaModel, CudaPinnedBuffer, CudaStream, HeterogeneousSplitModel,
};
pub use eval::{
    build_report, case_verdict, compare_reports, compute_repetition_ratio, evaluate_assertion,
    evaluate_rubric, evaluate_rubric_with_panel, run_eval_suite, run_suite, Assertion,
    AssertionOutcome, CaseOutput, CaseResult, CategorySummary, EngineSource, EvalCase,
    EvalComparison, EvalReport, EvalSource, EvalStepper, EvalSuite, RubricMode,
};
pub use llm_judge::{
    api_key_from_env, chat_completion, ChatReply, JudgePanel, JudgeScore, JudgeSpec,
    RubricVerdict,
};
pub use matrix::{
    build_matrix_report, render_markdown, target_kind, target_name, JudgeCaseScore,
    LlamaServerSource, MatrixCategory, MatrixReport, MatrixRow, MatrixSpec, MatrixTarget,
};
pub use format::{
    write_bssm_file, BssmFile, BssmStreamWriter, DType, FormatError, ModelArch, ModelConfig,
    TensorInfo, TensorInput, BSSM_MAGIC, BSSM_VERSION_V1, FLAG_HAS_HYBRID_ATTN, FLAG_HAS_MLP,
    FLAG_HAS_MOE, FLAG_REVERSIBLE_COUPLING, FLAG_TIED_EMBEDDINGS, PAGE_ALIGNMENT,
};
pub use kernels::{prefetch_mmap_slice, release_idle_mmap_slice, simd_backend_name};
pub use moe::{
    release_cold_experts_mmap, route_topk_softmax, MoeExpertNames, MoeExpertTier,
    MoeExpertTracker, MoeLayerNames, MoeStats,
};
pub use mlops_sink::{
    base64_encode, build_create_sql, build_eval_record, build_perplexity_create_sql,
    build_perplexity_record, persist_eval_report, persist_perplexity_report, EvalCaseSummary,
    EvalRecord, PerplexityRecord, SurrealSinkConfig,
};
pub use model::MambaModel;
pub use pager::{MemoryTier, PagerConfig, PagerStats, WeightPager};
pub use perplexity::{
    accumulate_windowed_nll, build_perplexity_report, run_perplexity, sliding_windows, token_nll,
    PerplexityConfig, PerplexityReport, PerplexityStats, WindowSpan,
};
pub use quant::{
    dequantize_iq4_xs, encode_f32_tensor_for_bssm, quantize_bssm_file,
    quantize_bssm_file_with_imatrix, quantize_iq4_xs, quantize_iq4_xs_imatrix, quantize_q4_0,
    quantize_q8_0, resolve_tensor_quant_dtype, should_quantize_tensor, ImportanceMatrix,
    QuantizeReport, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, QK_K,
};
pub use sampler::{Sampler, SamplingParams};
