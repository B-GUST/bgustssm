#ifndef BGUSTSSM_KERNELS_H
#define BGUSTSSM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Quantization block constants matching .bssm v1 specification */
#define BSSM_QK 32
#define BSSM_QK_K 256
#define BSSM_Q8_0_BLOCK_BYTES 34
#define BSSM_Q4_0_BLOCK_BYTES 18
#define BSSM_IQ4_XS_BLOCK_BYTES 136

/* RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i] */
void bssm_rmsnorm_f32(
    float* out,
    const float* x,
    const float* weight,
    size_t n,
    float eps
);

/* Dense F32 matrix-vector multiply (SIMD AVX-512/AVX2 accelerated): out[r] = dot(weight[r, :], x[:]) */
void bssm_matvec_f32(
    float* out,
    const float* weight,
    const float* x,
    size_t rows,
    size_t cols
);

/*
 * On-the-fly Q8_0 quantized matrix-vector multiply (SIMD AVX-512/AVX2 accelerated).
 * cols must be a multiple of 32.
 * Each block of 32 weights is 34 bytes: [f16 scale (2B), i8 qs[32] (32B)].
 */
void bssm_matvec_q8_0_f32(
    float* out,
    const uint8_t* weight_q8,
    const float* x,
    size_t rows,
    size_t cols
);

/*
 * On-the-fly Q4_0 quantized matrix-vector multiply (SIMD AVX-512/AVX2 accelerated).
 * cols must be a multiple of 32.
 * Each block of 32 weights is 18 bytes: [f16 scale (2B), u8 packed_nibbles[16] (16B)]
 * with split-half layout (low nibble = w[0..16] + 8, high nibble = w[16..32] + 8).
 */
void bssm_matvec_q4_0_f32(
    float* out,
    const uint8_t* weight_q4,
    const float* x,
    size_t rows,
    size_t cols
);

/*
 * On-the-fly IQ4_XS non-linear quantized matrix-vector multiply (SIMD AVX-512/AVX2 accelerated).
 * cols must be a multiple of 256 (4.25 bpw, 136 bytes per 256-weight super-block).
 */
void bssm_matvec_iq4_xs_f32(
    float* out,
    const uint8_t* weight_iq4,
    const float* x,
    size_t rows,
    size_t cols
);

/* Dequantize a single Q8_0 row of `cols` elements (multiple of 32) into `out`. */
void bssm_dequant_row_q8_0(float* out, const uint8_t* row_q8, size_t cols);

/* Dequantize a single Q4_0 row of `cols` elements (multiple of 32) into `out`. */
void bssm_dequant_row_q4_0(float* out, const uint8_t* row_q4, size_t cols);

/* Dequantize a single IQ4_XS row of `cols` elements (multiple of 256) into `out`. */
void bssm_dequant_row_iq4_xs(float* out, const uint8_t* row_iq4, size_t cols);

/* Element-wise SiLU: out[i] = x[i] / (1 + exp(-x[i])) */
void bssm_silu_f32(float* out, const float* x, size_t n);

/*
 * Causal depthwise 1D convolution step (O(1) state memory).
 */
void bssm_conv1d_step_f32(
    float* out,
    float* conv_state,
    const float* x,
    const float* weight,
    const float* bias,
    size_t d_inner,
    size_t d_conv
);

/*
 * Mamba S6 selective scan recurrence step (O(1) state memory).
 */
void bssm_mamba_scan_step_f32(
    float* y,
    float* ssm_state,
    const float* x,
    const float* dt_raw,
    const float* a_log,
    const float* b,
    const float* c,
    const float* d_skip,
    size_t d_inner,
    size_t d_state
);

/* Reversible (isomorphic / RevNet) additive coupling forward */
void bssm_reversible_couple_f32(
    float* y1,
    float* y2,
    const float* x1,
    const float* x2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
);

/* Reversible (isomorphic / RevNet) exact inverse */
void bssm_reversible_uncouple_f32(
    float* x1,
    float* x2,
    const float* y1,
    const float* y2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
);

/* Exact HuggingFace NeoX-style Rotary Position Embedding (in-place over [n_heads, head_dim]). */
void bssm_rope_neox_f32(
    float* x,
    size_t n_heads,
    size_t head_dim,
    size_t pos,
    float rope_theta
);

/*
 * Bounded O(1) Grouped-Query Sliding-Window Attention decode step (online Flash-Decoding).
 * Writes (k, v) into ring slot (pos % window_size) and attends over min(pos + 1, window_size)
 * cached entries with zero heap/scratch allocation.
 */
void bssm_gqa_swa_step_f32(
    float* out,
    float* k_ring,
    float* v_ring,
    const float* q,
    const float* k,
    const float* v,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t window_size,
    size_t pos
);

/* Advise OS page cache to asynchronously prefetch a mapped .bssm slab (Colibri-MoE cold experts). */
void bssm_prefetch_mmap(const void* ptr, size_t len);

/* Advise OS page cache to demote (`MADV_COLD`) or drop (`MADV_DONTNEED`, when aggressive != 0)
 * idle clean file-backed `.bssm` pages to relieve host RAM pressure. */
void bssm_release_idle_mmap(const void* ptr, size_t len, int aggressive);

/* Returns active SIMD backend name ("avx512", "avx2", or "scalar"). */
const char* bssm_simd_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* BGUSTSSM_KERNELS_H */
