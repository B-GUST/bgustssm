#include "ssm_kernels.h"

#include <math.h>

static inline float softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return expf(x);
    }
    return log1pf(expf(x));
}

void bssm_rmsnorm_f32(
    float* out,
    const float* x,
    const float* weight,
    size_t n,
    float eps
) {
    if (n == 0) {
        return;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        sum_sq += v * v;
    }
    float inv_rms = (float)(1.0 / sqrt(sum_sq / (double)n + (double)eps));
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void bssm_matvec_f32(
    float* out,
    const float* weight,
    const float* x,
    size_t rows,
    size_t cols
) {
    for (size_t r = 0; r < rows; ++r) {
        const float* row = weight + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

void bssm_silu_f32(float* out, const float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

void bssm_conv1d_step_f32(
    float* out,
    float* conv_state,
    const float* x,
    const float* weight,
    const float* bias,
    size_t d_inner,
    size_t d_conv
) {
    if (d_conv == 0) {
        return;
    }
    size_t state_len = d_conv > 1 ? (d_conv - 1) : 0;

    for (size_t ch = 0; ch < d_inner; ++ch) {
        float* st = conv_state + ch * state_len;
        const float* w = weight + ch * d_conv;

        float acc = bias != NULL ? bias[ch] : 0.0f;
        for (size_t k = 0; k < state_len; ++k) {
            acc += st[k] * w[k];
        }
        float x_cur = x[ch];
        acc += x_cur * w[d_conv - 1];
        out[ch] = acc;

        if (state_len > 0) {
            for (size_t k = 0; k + 1 < state_len; ++k) {
                st[k] = st[k + 1];
            }
            st[state_len - 1] = x_cur;
        }
    }
}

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
) {
    for (size_t i = 0; i < d_inner; ++i) {
        float dt = softplus_f32(dt_raw[i]);
        float xi = x[i];
        float* h_row = ssm_state + i * d_state;
        const float* alog_row = a_log + i * d_state;

        float y_acc = 0.0f;
        for (size_t s = 0; s < d_state; ++s) {
            float a_val = -expf(alog_row[s]);
            float d_a = expf(dt * a_val);
            float d_bx = dt * b[s] * xi;
            float h_next = d_a * h_row[s] + d_bx;
            h_row[s] = h_next;
            y_acc += h_next * c[s];
        }
        if (d_skip != NULL) {
            y_acc += d_skip[i] * xi;
        }
        y[i] = y_acc;
    }
}

void bssm_reversible_couple_f32(
    float* y1,
    float* y2,
    const float* x1,
    const float* x2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
) {
    for (size_t i = 0; i < half_dim; ++i) {
        y1[i] = x1[i] + f_x2[i];
        y2[i] = x2[i] + g_y1[i];
    }
}

void bssm_reversible_uncouple_f32(
    float* x1,
    float* x2,
    const float* y1,
    const float* y2,
    const float* f_x2,
    const float* g_y1,
    size_t half_dim
) {
    for (size_t i = 0; i < half_dim; ++i) {
        x2[i] = y2[i] - g_y1[i];
        x1[i] = y1[i] - f_x2[i];
    }
}
