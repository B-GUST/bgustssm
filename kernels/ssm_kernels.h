#ifndef BGUSTSSM_KERNELS_H
#define BGUSTSSM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i] */
void bssm_rmsnorm_f32(
    float* out,
    const float* x,
    const float* weight,
    size_t n,
    float eps
);

/* Dense matrix-vector multiply: out[r] = dot(weight[r, :], x[:]) */
void bssm_matvec_f32(
    float* out,
    const float* weight,
    const float* x,
    size_t rows,
    size_t cols
);

/* Element-wise SiLU: out[i] = x[i] / (1 + exp(-x[i])) */
void bssm_silu_f32(float* out, const float* x, size_t n);

/*
 * Causal depthwise 1D convolution step (O(1) state memory).
 *
 * conv_state layout: [d_inner, d_conv - 1] (stores the previous d_conv - 1 inputs).
 * weight layout:     [d_inner, d_conv]     (oldest tap at 0, newest tap at d_conv - 1).
 * bias layout:       [d_inner] (nullable; pass NULL for zero bias).
 *
 * Updates conv_state in place by shifting left and appending x.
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
 *
 * ssm_state layout: [d_inner, d_state] (updated in place)
 * x layout:         [d_inner]
 * dt_raw layout:    [d_inner] (softplus applied internally)
 * a_log layout:     [d_inner, d_state] (A = -exp(a_log))
 * b layout:         [d_state]
 * c layout:         [d_state]
 * d_skip layout:    [d_inner] (nullable; pass NULL for zero skip)
 * y layout:         [d_inner]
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

/*
 * Reversible (isomorphic / RevNet) additive coupling forward:
 *   y1[i] = x1[i] + f_x2[i]
 *   y2[i] = x2[i] + g_y1[i]
 */
void bssm_reversible_couple_f32(
    float* y1,
    float* y2,
    const float* x1,
    const float* x2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
);

/*
 * Reversible (isomorphic / RevNet) exact inverse:
 *   x2[i] = y2[i] - g_y1[i]
 *   x1[i] = y1[i] - f_x2[i]
 */
void bssm_reversible_uncouple_f32(
    float* x1,
    float* x2,
    const float* y1,
    const float* y2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
);

#ifdef __cplusplus
}
#endif

#endif /* BGUSTSSM_KERNELS_H */
