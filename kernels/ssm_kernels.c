#if defined(__unix__) || defined(__APPLE__)
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "ssm_kernels.h"

#include <math.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

static inline float f16_bits_to_f32_c(uint16_t bits) {
    uint32_t sign = ((uint32_t)(bits >> 15)) << 31;
    uint32_t exp = (uint32_t)((bits >> 10) & 0x1F);
    uint32_t mant = (uint32_t)(bits & 0x03FF);
    uint32_t out_bits;

    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FFu;
            out_bits = sign | (((uint32_t)(e + 127)) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float result;
    memcpy(&result, &out_bits, sizeof(result));
    return result;
}

static inline uint16_t read_u16_le_c(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return expf(x);
    }
    return log1pf(expf(x));
}

const char* bssm_simd_backend_name(void) {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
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

static inline float dot_f32_simd(const float* a, const float* b, size_t n) {
    size_t c = 0;
    float acc = 0.0f;
#if defined(__AVX512F__)
    __m512 vsum = _mm512_setzero_ps();
    for (; c + 16 <= n; c += 16) {
        __m512 va = _mm512_loadu_ps(a + c);
        __m512 vb = _mm512_loadu_ps(b + c);
        vsum = _mm512_fmadd_ps(va, vb, vsum);
    }
    acc += _mm512_reduce_add_ps(vsum);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vsum = _mm256_setzero_ps();
    for (; c + 8 <= n; c += 8) {
        __m256 va = _mm256_loadu_ps(a + c);
        __m256 vb = _mm256_loadu_ps(b + c);
        vsum = _mm256_fmadd_ps(va, vb, vsum);
    }
    __m128 low = _mm256_castps256_ps128(vsum);
    __m128 high = _mm256_extractf128_ps(vsum, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    acc += _mm_cvtss_f32(sum128);
#endif
    for (; c < n; ++c) {
        acc += a[c] * b[c];
    }
    return acc;
}

void bssm_matvec_f32(
    float* out,
    const float* weight,
    const float* x,
    size_t rows,
    size_t cols
) {
    for (size_t r = 0; r < rows; ++r) {
        out[r] = dot_f32_simd(weight + r * cols, x, cols);
    }
}

static inline float dot_q8_0_block_f32(const uint8_t* blk, const float* x) {
    float scale = f16_bits_to_f32_c(read_u16_le_c(blk));
    const int8_t* qs = (const int8_t*)(blk + 2);

#if defined(__AVX512F__)
    __m128i q_lo = _mm_loadu_si128((const __m128i*)qs);
    __m128i q_hi = _mm_loadu_si128((const __m128i*)(qs + 16));
    __m512 f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
    __m512 f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
    __m512 prod = _mm512_fmadd_ps(
        f_lo,
        _mm512_loadu_ps(x),
        _mm512_mul_ps(f_hi, _mm512_loadu_ps(x + 16))
    );
    return scale * _mm512_reduce_add_ps(prod);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < 4; ++g) {
        __m128i q8 = _mm_loadl_epi64((const __m128i*)(qs + g * 8));
        __m256 fq = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        acc = _mm256_fmadd_ps(fq, _mm256_loadu_ps(x + g * 8), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return scale * _mm_cvtss_f32(s);
#else
    float acc = 0.0f;
    for (int i = 0; i < BSSM_QK; ++i) {
        acc += (float)qs[i] * x[i];
    }
    return scale * acc;
#endif
}

void bssm_matvec_q8_0_f32(
    float* out,
    const uint8_t* weight_q8,
    const float* x,
    size_t rows,
    size_t cols
) {
    size_t nb = cols / BSSM_QK;
    size_t row_bytes = nb * BSSM_Q8_0_BLOCK_BYTES;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = weight_q8 + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            acc += dot_q8_0_block_f32(row + b * BSSM_Q8_0_BLOCK_BYTES, x + b * BSSM_QK);
        }
        out[r] = acc;
    }
}

static inline float dot_q4_0_block_f32(const uint8_t* blk, const float* x) {
    float scale = f16_bits_to_f32_c(read_u16_le_c(blk));
    const uint8_t* qs = blk + 2;

#if defined(__AVX512F__)
    __m128i packed = _mm_loadu_si128((const __m128i*)qs);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i bias = _mm_set1_epi8(8);
    __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask), bias);
    __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), bias);
    __m512 f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
    __m512 f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
    __m512 prod = _mm512_fmadd_ps(
        f_lo,
        _mm512_loadu_ps(x),
        _mm512_mul_ps(f_hi, _mm512_loadu_ps(x + 16))
    );
    return scale * _mm512_reduce_add_ps(prod);
#else
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        uint8_t byte = qs[i];
        int lo = (int)(byte & 0x0Fu) - 8;
        int hi = (int)(byte >> 4) - 8;
        acc += (float)lo * x[i] + (float)hi * x[i + 16];
    }
    return scale * acc;
#endif
}

void bssm_matvec_q4_0_f32(
    float* out,
    const uint8_t* weight_q4,
    const float* x,
    size_t rows,
    size_t cols
) {
    size_t nb = cols / BSSM_QK;
    size_t row_bytes = nb * BSSM_Q4_0_BLOCK_BYTES;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = weight_q4 + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            acc += dot_q4_0_block_f32(row + b * BSSM_Q4_0_BLOCK_BYTES, x + b * BSSM_QK);
        }
        out[r] = acc;
    }
}

static const int8_t BSSM_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float dot_iq4_xs_block_f32(const uint8_t* blk, const float* x) {
    float d = f16_bits_to_f32_c(read_u16_le_c(blk));
    uint16_t scales_h = read_u16_le_c(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;

#if defined(__AVX512F__)
    __m128i lut = _mm_loadu_si128((const __m128i*)BSSM_KVALUES_IQ4NL);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m512 vsum = _mm512_setzero_ps();
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                  | ((int)((scales_h >> (2 * ib)) & 0x03u) << 4)) - 32;
        float dl = d * ((float)ls + 0.5f);
        __m128i packed = _mm_loadu_si128((const __m128i*)(qs + (size_t)ib * 16u));
        __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(packed, mask));
        __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(packed, 4), mask));
        __m512 f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        __m512 f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        const float* xb = x + (size_t)ib * BSSM_QK;
        __m512 prod = _mm512_fmadd_ps(
            f_lo,
            _mm512_loadu_ps(xb),
            _mm512_mul_ps(f_hi, _mm512_loadu_ps(xb + 16))
        );
        vsum = _mm512_fmadd_ps(_mm512_set1_ps(dl), prod, vsum);
    }
    return _mm512_reduce_add_ps(vsum);
#elif defined(__AVX2__) && defined(__FMA__)
    __m128i lut = _mm_loadu_si128((const __m128i*)BSSM_KVALUES_IQ4NL);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m256 vsum = _mm256_setzero_ps();
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                  | ((int)((scales_h >> (2 * ib)) & 0x03u) << 4)) - 32;
        float dl = d * ((float)ls + 0.5f);
        __m128i packed = _mm_loadu_si128((const __m128i*)(qs + (size_t)ib * 16u));
        __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(packed, mask));
        __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(packed, 4), mask));
        const float* xb = x + (size_t)ib * BSSM_QK;

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

        __m256 sub = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
        sub = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), sub);
        sub = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), sub);
        sub = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), sub);
        vsum = _mm256_fmadd_ps(_mm256_set1_ps(dl), sub, vsum);
    }
    __m128 lo = _mm256_castps256_ps128(vsum);
    __m128 hi = _mm256_extractf128_ps(vsum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
#else
    float total = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                  | ((int)((scales_h >> (2 * ib)) & 0x03u) << 4)) - 32;
        float dl = d * ((float)ls + 0.5f);
        const uint8_t* qsub = qs + (size_t)ib * 16u;
        const float* xb = x + (size_t)ib * BSSM_QK;
        float acc = 0.0f;
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = qsub[i];
            acc += (float)BSSM_KVALUES_IQ4NL[byte & 0x0Fu] * xb[i]
                 + (float)BSSM_KVALUES_IQ4NL[byte >> 4] * xb[i + 16];
        }
        total += dl * acc;
    }
    return total;
#endif
}

void bssm_matvec_iq4_xs_f32(
    float* out,
    const uint8_t* weight_iq4,
    const float* x,
    size_t rows,
    size_t cols
) {
    size_t nb = cols / BSSM_QK_K;
    size_t row_bytes = nb * BSSM_IQ4_XS_BLOCK_BYTES;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* row = weight_iq4 + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            acc += dot_iq4_xs_block_f32(row + b * BSSM_IQ4_XS_BLOCK_BYTES, x + b * BSSM_QK_K);
        }
        out[r] = acc;
    }
}

void bssm_dequant_row_q8_0(float* out, const uint8_t* row_q8, size_t cols) {
    size_t nb = cols / BSSM_QK;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q8 + b * BSSM_Q8_0_BLOCK_BYTES;
        float scale = f16_bits_to_f32_c(read_u16_le_c(blk));
        const int8_t* qs = (const int8_t*)(blk + 2);
        float* dst = out + b * BSSM_QK;
        for (int i = 0; i < BSSM_QK; ++i) {
            dst[i] = scale * (float)qs[i];
        }
    }
}

void bssm_dequant_row_q4_0(float* out, const uint8_t* row_q4, size_t cols) {
    size_t nb = cols / BSSM_QK;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q4 + b * BSSM_Q4_0_BLOCK_BYTES;
        float scale = f16_bits_to_f32_c(read_u16_le_c(blk));
        const uint8_t* qs = blk + 2;
        float* dst = out + b * BSSM_QK;
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = qs[i];
            dst[i] = scale * (float)((int)(byte & 0x0Fu) - 8);
            dst[i + 16] = scale * (float)((int)(byte >> 4) - 8);
        }
    }
}

void bssm_dequant_row_iq4_xs(float* out, const uint8_t* row_iq4, size_t cols) {
    size_t nb = cols / BSSM_QK_K;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_iq4 + b * BSSM_IQ4_XS_BLOCK_BYTES;
        float d = f16_bits_to_f32_c(read_u16_le_c(blk));
        uint16_t scales_h = read_u16_le_c(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        float* dst_blk = out + b * BSSM_QK_K;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu)
                      | ((int)((scales_h >> (2 * ib)) & 0x03u) << 4)) - 32;
            float dl = d * ((float)ls + 0.5f);
            const uint8_t* qsub = qs + (size_t)ib * 16u;
            float* dst = dst_blk + (size_t)ib * BSSM_QK;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = qsub[i];
                dst[i] = dl * (float)BSSM_KVALUES_IQ4NL[byte & 0x0Fu];
                dst[i + 16] = dl * (float)BSSM_KVALUES_IQ4NL[byte >> 4];
            }
        }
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

void bssm_rope_neox_f32(
    float* x,
    size_t n_heads,
    size_t head_dim,
    size_t pos,
    float rope_theta
) {
    size_t half = head_dim / 2;
    double p = (double)pos;
    double theta = (double)rope_theta;
    double inv_hd = 1.0 / (double)head_dim;

    for (size_t j = 0; j < half; ++j) {
        double exponent = -(2.0 * (double)j) * inv_hd;
        double angle = p * pow(theta, exponent);
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        for (size_t h = 0; h < n_heads; ++h) {
            float* xh = x + h * head_dim;
            float x0 = xh[j];
            float x1 = xh[j + half];
            xh[j] = x0 * c - x1 * s;
            xh[j + half] = x1 * c + x0 * s;
        }
    }
}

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
) {
    size_t kv_dim = n_kv_heads * head_dim;
    size_t slot = pos % window_size;
    float* k_dst = k_ring + slot * kv_dim;
    float* v_dst = v_ring + slot * kv_dim;
    for (size_t i = 0; i < kv_dim; ++i) {
        k_dst[i] = k[i];
        v_dst[i] = v[i];
    }

    size_t valid_len = (pos + 1 < window_size) ? (pos + 1) : window_size;
    size_t kv_rep = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
    if (kv_rep == 0) kv_rep = 1;
    float scale = 1.0f / sqrtf((float)head_dim);

    for (size_t h = 0; h < n_heads; ++h) {
        size_t kv_h = h / kv_rep;
        const float* q_h = q + h * head_dim;
        float* out_h = out + h * head_dim;

        float max_s = -INFINITY;
        float sum_exp = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            out_h[d] = 0.0f;
        }

        for (size_t t = 0; t < valid_len; ++t) {
            const float* k_t = k_ring + t * kv_dim + kv_h * head_dim;
            const float* v_t = v_ring + t * kv_dim + kv_h * head_dim;
            float dot = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) {
                dot += q_h[d] * k_t[d];
            }
            float s = dot * scale;
            if (s > max_s) {
                float corr = (max_s == -INFINITY) ? 0.0f : expf(max_s - s);
                sum_exp = sum_exp * corr + 1.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    out_h[d] = out_h[d] * corr + v_t[d];
                }
                max_s = s;
            } else {
                float w = expf(s - max_s);
                sum_exp += w;
                for (size_t d = 0; d < head_dim; ++d) {
                    out_h[d] += w * v_t[d];
                }
            }
        }

        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            out_h[d] *= inv_sum;
        }
    }
}

void bssm_prefetch_mmap(const void* ptr, size_t len) {
    if (ptr == NULL || len == 0) {
        return;
    }
#if defined(__unix__) || defined(__APPLE__)
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) {
        page_sz = 4096;
    }
    uintptr_t addr = (uintptr_t)ptr;
    uintptr_t aligned = addr & ~((uintptr_t)page_sz - 1u);
    size_t aligned_len = len + (size_t)(addr - aligned);
    (void)madvise((void*)aligned, aligned_len, MADV_WILLNEED);
#else
    (void)ptr;
    (void)len;
#endif
}

void bssm_release_idle_mmap(const void* ptr, size_t len, int aggressive) {
    if (ptr == NULL || len == 0) {
        return;
    }
#if defined(__unix__) || defined(__APPLE__)
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) {
        page_sz = 4096;
    }
    uintptr_t addr = (uintptr_t)ptr;
    uintptr_t aligned = addr & ~((uintptr_t)page_sz - 1u);
    size_t aligned_len = len + (size_t)(addr - aligned);
    int advice = MADV_DONTNEED;
#if defined(MADV_COLD)
    if (!aggressive) {
        advice = MADV_COLD;
    }
#else
    (void)aggressive;
#endif
    (void)madvise((void*)aligned, aligned_len, advice);
#else
    (void)ptr;
    (void)len;
    (void)aggressive;
#endif
}
