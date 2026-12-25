#ifndef BGUSTSSM_CUDA_MAMBA_STEP_H
#define BGUSTSSM_CUDA_MAMBA_STEP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches bgustssm::format::DType discriminants */
#define BSSM_DTYPE_F32    0
#define BSSM_DTYPE_Q8_0   3
#define BSSM_DTYPE_Q4_0   4
#define BSSM_DTYPE_IQ4_XS 5

typedef struct BssmCudaContext BssmCudaContext;

typedef struct BssmCudaConfig {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t d_inner;
    uint32_t d_state;
    uint32_t d_conv;
    uint32_t dt_rank;
    uint32_t max_d_ff;       /* 0 if no layer has SwiGLU MLP */
    uint32_t max_q_dim;      /* 0 if no hybrid attention layer */
    uint32_t max_kv_dim;     /* 0 if no hybrid attention layer */
    uint32_t max_attn_window;/* 0 if no hybrid attention layer */
    uint32_t num_hybrid_layers;
    uint32_t vocab_size;
    uint32_t use_reversible;
    uint32_t tied_embeddings;
    float rms_norm_eps;
} BssmCudaConfig;

typedef struct BssmCudaLayerWeightsHost {
    uint32_t is_hybrid_attn; /* 0 = Mamba-2, 1 = GQA Sliding-Window Attention */
    uint32_t hybrid_slot_idx;/* 0..num_hybrid_layers when is_hybrid_attn != 0 */

    const float* norm_w;

    /* Mamba-2 mixer weights (NULL when is_hybrid_attn != 0) */
    const void* in_proj_w;
    size_t in_proj_bytes;
    uint32_t in_proj_dtype;

    const float* conv1d_w;
    const float* conv1d_b; /* nullable */

    const void* x_proj_w;
    size_t x_proj_bytes;
    uint32_t x_proj_dtype;

    const void* dt_proj_w;
    size_t dt_proj_bytes;
    uint32_t dt_proj_dtype;
    const float* dt_proj_b; /* nullable */

    const float* a_log;
    const float* d_skip; /* nullable */

    const void* out_proj_w;
    size_t out_proj_bytes;
    uint32_t out_proj_dtype;

    /* Hybrid GQA Sliding-Window Attention weights (NULL when is_hybrid_attn == 0) */
    uint32_t attn_n_heads;
    uint32_t attn_n_kv_heads;
    uint32_t attn_head_dim;
    uint32_t attn_window_size;
    float attn_rope_theta;

    const void* q_proj_w;
    size_t q_proj_bytes;
    uint32_t q_proj_dtype;
    const float* q_proj_b; /* nullable */

    const void* k_proj_w;
    size_t k_proj_bytes;
    uint32_t k_proj_dtype;
    const float* k_proj_b; /* nullable */

    const void* v_proj_w;
    size_t v_proj_bytes;
    uint32_t v_proj_dtype;
    const float* v_proj_b; /* nullable */

    const void* o_proj_w;
    size_t o_proj_bytes;
    uint32_t o_proj_dtype;

    /* Optional MOHAWK preserved SwiGLU MLP block (d_ff == 0 when absent) */
    uint32_t d_ff;
    const float* post_norm_w;
    const void* gate_proj_w;
    size_t gate_proj_bytes;
    uint32_t gate_proj_dtype;
    const void* up_proj_w;
    size_t up_proj_bytes;
    uint32_t up_proj_dtype;
    const void* down_proj_w;
    size_t down_proj_bytes;
    uint32_t down_proj_dtype;
} BssmCudaLayerWeightsHost;

/* Device-resident pointer view for WeightPager paged execution (non-owning). */
typedef struct BssmCudaLayerWeightsDev {
    uint32_t is_hybrid_attn;
    uint32_t hybrid_slot_idx;

    const float* norm_w;
    const void* in_proj_w;
    uint32_t in_proj_dtype;
    const float* conv1d_w;
    const float* conv1d_b; /* nullable */
    const void* x_proj_w;
    uint32_t x_proj_dtype;
    const void* dt_proj_w;
    uint32_t dt_proj_dtype;
    const float* dt_proj_b; /* nullable */
    const float* a_log;
    const float* d_skip; /* nullable */
    const void* out_proj_w;
    uint32_t out_proj_dtype;

    uint32_t attn_n_heads;
    uint32_t attn_n_kv_heads;
    uint32_t attn_head_dim;
    uint32_t attn_window_size;
    float attn_rope_theta;
    const void* q_proj_w;
    uint32_t q_proj_dtype;
    const float* q_proj_b;
    const void* k_proj_w;
    uint32_t k_proj_dtype;
    const float* k_proj_b;
    const void* v_proj_w;
    uint32_t v_proj_dtype;
    const float* v_proj_b;
    const void* o_proj_w;
    uint32_t o_proj_dtype;

    uint32_t d_ff;
    const float* post_norm_w;
    const void* gate_proj_w;
    uint32_t gate_proj_dtype;
    const void* up_proj_w;
    uint32_t up_proj_dtype;
    const void* down_proj_w;
    uint32_t down_proj_dtype;
} BssmCudaLayerWeightsDev;

/* Query active CUDA device info. Returns 0 on success. */
int bssm_cuda_device_info(
    char* name_buf,
    size_t name_buf_len,
    size_t* free_bytes,
    size_t* total_bytes,
    int* cc_major,
    int* cc_minor
);

/* Allocate persistent GPU context, upload weights once, zero O(1) VRAM arena. */
BssmCudaContext* bssm_cuda_ctx_create(
    const BssmCudaConfig* cfg,
    const void* emb_w,
    size_t emb_bytes,
    uint32_t emb_dtype,
    const float* norm_f_w,
    const void* lm_head_w,       /* NULL if tied_embeddings != 0 */
    size_t lm_head_bytes,
    uint32_t lm_head_dtype,
    const BssmCudaLayerWeightsHost* layers,
    size_t* out_vram_weights_bytes,
    size_t* out_vram_arena_bytes
);

void bssm_cuda_ctx_destroy(BssmCudaContext* ctx);

/* Zero O(1) conv_state + ssm_state in VRAM without reallocating. Returns 0 on success. */
int bssm_cuda_ctx_reset(BssmCudaContext* ctx);

/* Run full multi-layer Mamba/Reversible-Mamba step on GPU stream and copy logits to host. */
int bssm_cuda_forward_token(
    BssmCudaContext* ctx,
    uint32_t token_id,
    float* out_logits_host
);

/* --- Phase 4 Paged Execution Context (O(1) VRAM Arena + WeightPager Device Pointers) --- */
BssmCudaContext* bssm_cuda_ctx_create_paged(
    const BssmCudaConfig* cfg,
    size_t* out_vram_arena_bytes
);

int bssm_cuda_embed_step_dev(
    BssmCudaContext* ctx,
    uint32_t token_id,
    const void* emb_dev_ptr,
    uint32_t emb_dtype
);

int bssm_cuda_layer_step_dev(
    BssmCudaContext* ctx,
    uint32_t layer_idx,
    const BssmCudaLayerWeightsDev* layer_dev
);

int bssm_cuda_head_step_dev(
    BssmCudaContext* ctx,
    const float* norm_f_dev_ptr,
    const void* lm_head_dev_ptr,
    uint32_t lm_head_dtype,
    float* out_logits_host
);

/* --- Phase 4 Pager CUDA Memory Primitives --- */
void* bssm_cuda_alloc_pinned(size_t bytes);
void  bssm_cuda_free_pinned(void* ptr);
void* bssm_cuda_alloc_device(size_t bytes);
void  bssm_cuda_free_device(void* ptr);
void* bssm_cuda_stream_create(void);
void  bssm_cuda_stream_destroy(void* stream);
int   bssm_cuda_memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream);
int   bssm_cuda_memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream);
int   bssm_cuda_stream_sync(void* stream);

/* --- Heterogeneous Unified-Memory Split Engine (Zero-Copy Mapped Pinned Bridge) --- */
void* bssm_cuda_alloc_mapped(size_t bytes, void** out_dev_ptr);
void  bssm_cuda_free_mapped(void* host_ptr);

/*
 * Create a split GPU prefix context uploading ONLY layers `0..cfg->n_layers`
 * (and optional embeddings when `emb_w != NULL`). Allocates O(1) VRAM arena
 * strictly for those `cfg->n_layers` GPU-resident layers.
 */
BssmCudaContext* bssm_cuda_ctx_create_split(
    const BssmCudaConfig* cfg,
    const void* emb_w,
    size_t emb_bytes,
    uint32_t emb_dtype,
    const BssmCudaLayerWeightsHost* gpu_layers,
    size_t* out_vram_weights_bytes,
    size_t* out_vram_arena_bytes
);

/*
 * Run GPU prefix layers `0..cfg->n_layers` on one CUDA stream, reading the initial
 * hidden vector from GPU embeddings (if uploaded) or `mapped_hidden_dev` (zero-copy),
 * and writing the post-prefix hidden vector directly into `mapped_hidden_dev`
 * (d_model * 4 bytes, e.g. 12-16 KB) before synchronizing.
 */
int bssm_cuda_forward_split_prefix(
    BssmCudaContext* ctx,
    uint32_t token_id,
    float* mapped_hidden_dev
);

#ifdef __cplusplus
}
#endif

#endif /* BGUSTSSM_CUDA_MAMBA_STEP_H */
