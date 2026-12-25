#include "mamba_step.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BSSM_QK 32
#define BSSM_QK_K 256
#define BSSM_Q8_0_BLOCK_BYTES 34
#define BSSM_Q4_0_BLOCK_BYTES 18
#define BSSM_IQ4_XS_BLOCK_BYTES 136

__device__ __constant__ int8_t KVALUES_IQ4NL_DEV[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

namespace {

__device__ __forceinline__ uint16_t read_u16_le_dev(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float read_f16_le(const uint8_t* p) {
    uint16_t bits = read_u16_le_dev(p);
    __half h = __ushort_as_half(bits);
    return __half2float(h);
}

__device__ __forceinline__ float softplus_dev(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__global__ void kernel_embed_lookup(
    float* __restrict__ out,
    const uint8_t* __restrict__ emb,
    uint32_t dtype,
    uint32_t token_id,
    uint32_t d_model
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model) return;

    if (dtype == BSSM_DTYPE_F32) {
        const float* emb_f = reinterpret_cast<const float*>(emb);
        out[i] = emb_f[static_cast<size_t>(token_id) * d_model + i];
    } else if (dtype == BSSM_DTYPE_Q8_0) {
        uint32_t n_blocks = d_model / BSSM_QK;
        size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_Q8_0_BLOCK_BYTES;
        uint32_t b = i / BSSM_QK;
        uint32_t lane = i % BSSM_QK;
        const uint8_t* blk = emb + static_cast<size_t>(token_id) * row_bytes + static_cast<size_t>(b) * BSSM_Q8_0_BLOCK_BYTES;
        float scale = read_f16_le(blk);
        int8_t q = static_cast<int8_t>(blk[2 + lane]);
        out[i] = static_cast<float>(q) * scale;
    } else if (dtype == BSSM_DTYPE_Q4_0) {
        uint32_t n_blocks = d_model / BSSM_QK;
        size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_Q4_0_BLOCK_BYTES;
        uint32_t b = i / BSSM_QK;
        uint32_t lane = i % BSSM_QK;
        const uint8_t* blk = emb + static_cast<size_t>(token_id) * row_bytes + static_cast<size_t>(b) * BSSM_Q4_0_BLOCK_BYTES;
        float scale = read_f16_le(blk);
        int q = (lane < 16)
            ? (static_cast<int>(blk[2 + lane] & 0x0Fu) - 8)
            : (static_cast<int>(blk[2 + (lane - 16)] >> 4) - 8);
        out[i] = static_cast<float>(q) * scale;
    } else if (dtype == BSSM_DTYPE_IQ4_XS) {
        uint32_t n_blocks = d_model / BSSM_QK_K;
        size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_IQ4_XS_BLOCK_BYTES;
        uint32_t b = i / BSSM_QK_K;
        uint32_t in_blk = i % BSSM_QK_K;
        uint32_t ib = in_blk / BSSM_QK;
        uint32_t lane = in_blk % BSSM_QK;
        const uint8_t* blk = emb + static_cast<size_t>(token_id) * row_bytes + static_cast<size_t>(b) * BSSM_IQ4_XS_BLOCK_BYTES;
        float d = read_f16_le(blk);
        uint16_t scales_h = read_u16_le_dev(blk + 2);
        const uint8_t* scales_l = blk + 4;
        int ls = (static_cast<int>((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                  | (static_cast<int>((scales_h >> (2u * ib)) & 0x03u) << 4)) - 32;
        float dl = d * (static_cast<float>(ls) + 0.5f);
        const uint8_t* qsub = blk + 8 + static_cast<size_t>(ib) * 16u;
        uint8_t idx = (lane < 16u) ? (qsub[lane] & 0x0Fu) : (qsub[lane - 16u] >> 4);
        out[i] = dl * static_cast<float>(KVALUES_IQ4NL_DEV[idx]);
    }
}

__global__ void kernel_rmsnorm(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t n,
    float eps
) {
    __shared__ float smem[32];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane_id = tid & 31u;

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        local_sq += v * v;
    }
    float warp_sq = warp_reduce_sum(local_sq);
    if (lane_id == 0) {
        smem[warp_id] = warp_sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (warp_id == 0) {
        uint32_t n_warps = (blockDim.x + 31u) >> 5;
        float v = (lane_id < n_warps) ? smem[lane_id] : 0.0f;
        total_sq = warp_reduce_sum(v);
        if (lane_id == 0) {
            smem[0] = rsqrtf(total_sq / static_cast<float>(n) + eps);
        }
    }
    __syncthreads();

    float inv_rms = smem[0];
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/* Warp-per-row F32 GEMV with optional fused bias add */
__global__ void kernel_matvec_f32(
    float* __restrict__ out,
    const float* __restrict__ weight,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t warps_per_block = blockDim.x >> 5;
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows) return;

    const float* row = weight + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32u) {
        acc = fmaf(row[c], x[c], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[r] = bias ? (acc + bias[r]) : acc;
    }
}

/* Warp-per-row on-the-fly Q8_0 GEMV in GPU registers (32 threads = 1 block of 32 weights!) */
__global__ void kernel_matvec_q8_0(
    float* __restrict__ out,
    const uint8_t* __restrict__ weight_q8,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t warps_per_block = blockDim.x >> 5;
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows) return;

    uint32_t n_blocks = cols / BSSM_QK;
    size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_Q8_0_BLOCK_BYTES;
    const uint8_t* row_ptr = weight_q8 + static_cast<size_t>(r) * row_bytes;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * BSSM_Q8_0_BLOCK_BYTES;
        float scale = read_f16_le(blk);
        int8_t q = static_cast<int8_t>(blk[2 + lane]);
        acc = fmaf(static_cast<float>(q) * scale, x[b * BSSM_QK + lane], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[r] = bias ? (acc + bias[r]) : acc;
    }
}

/* Warp-per-row on-the-fly Q4_0 GEMV in GPU registers (split-half nibble layout) */
__global__ void kernel_matvec_q4_0(
    float* __restrict__ out,
    const uint8_t* __restrict__ weight_q4,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t warps_per_block = blockDim.x >> 5;
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows) return;

    uint32_t n_blocks = cols / BSSM_QK;
    size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_Q4_0_BLOCK_BYTES;
    const uint8_t* row_ptr = weight_q4 + static_cast<size_t>(r) * row_bytes;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * BSSM_Q4_0_BLOCK_BYTES;
        float scale = read_f16_le(blk);
        int q = (lane < 16)
            ? (static_cast<int>(blk[2 + lane] & 0x0Fu) - 8)
            : (static_cast<int>(blk[2 + (lane - 16)] >> 4) - 8);
        acc = fmaf(static_cast<float>(q) * scale, x[b * BSSM_QK + lane], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[r] = bias ? (acc + bias[r]) : acc;
    }
}

/* Warp-per-row on-the-fly IQ4_XS GEMV in GPU registers (4.25 bpw, 256-weight super-blocks) */
__global__ void kernel_matvec_iq4_xs(
    float* __restrict__ out,
    const uint8_t* __restrict__ weight_iq4,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t warps_per_block = blockDim.x >> 5;
    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t r = blockIdx.x * warps_per_block + warp_in_block;
    if (r >= rows) return;

    uint32_t n_blocks = cols / BSSM_QK_K;
    size_t row_bytes = static_cast<size_t>(n_blocks) * BSSM_IQ4_XS_BLOCK_BYTES;
    const uint8_t* row_ptr = weight_iq4 + static_cast<size_t>(r) * row_bytes;

    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * BSSM_IQ4_XS_BLOCK_BYTES;
        float d = read_f16_le(blk);
        uint16_t scales_h = read_u16_le_dev(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;

        #pragma unroll
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            int ls = (static_cast<int>((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                      | (static_cast<int>((scales_h >> (2u * ib)) & 0x03u) << 4)) - 32;
            float dl = d * (static_cast<float>(ls) + 0.5f);
            const uint8_t* qsub = qs + ib * 16u;
            uint8_t idx = (lane < 16u) ? (qsub[lane] & 0x0Fu) : (qsub[lane - 16u] >> 4);
            float w = dl * static_cast<float>(KVALUES_IQ4NL_DEV[idx]);
            acc = fmaf(w, x[b * BSSM_QK_K + ib * BSSM_QK + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[r] = bias ? (acc + bias[r]) : acc;
    }
}

/* Fused causal depthwise conv1d + VRAM state shift + SiLU(x_conv) + SiLU(z) */
__global__ void kernel_conv1d_silu_xz(
    float* __restrict__ x_act,
    float* __restrict__ z_act,
    float* __restrict__ conv_state,
    const float* __restrict__ xz,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    uint32_t d_inner,
    uint32_t d_conv
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_inner) return;

    uint32_t state_len = d_conv - 1;
    float* st = conv_state + static_cast<size_t>(i) * state_len;
    const float* w = conv_w + static_cast<size_t>(i) * d_conv;
    float xi = xz[i];
    float zi = xz[d_inner + i];

    float acc = conv_b ? conv_b[i] : 0.0f;
    for (uint32_t k = 0; k < state_len; ++k) {
        acc = fmaf(st[k], w[k], acc);
    }
    acc = fmaf(xi, w[state_len], acc);

    for (uint32_t k = 0; k + 1 < state_len; ++k) {
        st[k] = st[k + 1];
    }
    if (state_len > 0) {
        st[state_len - 1] = xi;
    }

    x_act[i] = silu_dev(acc);
    z_act[i] = silu_dev(zi);
}

/* Fused Mamba S6 selective scan recurrence in VRAM + skip D + z_act gate */
__global__ void kernel_mamba_scan_gate(
    float* __restrict__ ssm_y,
    float* __restrict__ ssm_state,
    const float* __restrict__ x_act,
    const float* __restrict__ dt_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ x_dbl,
    const float* __restrict__ d_skip,
    const float* __restrict__ z_act,
    uint32_t d_inner,
    uint32_t d_state,
    uint32_t dt_rank
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_inner) return;

    const float* b_vec = x_dbl + dt_rank;
    const float* c_vec = x_dbl + dt_rank + d_state;
    float* h = ssm_state + static_cast<size_t>(i) * d_state;
    const float* al = a_log + static_cast<size_t>(i) * d_state;

    float xi = x_act[i];
    float dt = softplus_dev(dt_raw[i]);
    float acc = d_skip ? (d_skip[i] * xi) : 0.0f;

    for (uint32_t s = 0; s < d_state; ++s) {
        float a = -expf(al[s]);
        float da = expf(dt * a);
        float new_h = fmaf(da, h[s], dt * b_vec[s] * xi);
        h[s] = new_h;
        acc = fmaf(new_h, c_vec[s], acc);
    }

    ssm_y[i] = acc * z_act[i];
}

/* Fused residual add OR RevNet reversible coupling in-place */
__global__ void kernel_residual_or_reversible(
    float* __restrict__ hidden,
    const float* __restrict__ layer_out,
    uint32_t d_model,
    uint32_t use_reversible
) {
    if (use_reversible) {
        uint32_t half = d_model >> 1;
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= half) return;
        float x1 = hidden[i];
        float x2 = hidden[half + i];
        hidden[i] = x1 + layer_out[i];
        hidden[half + i] = x2 + layer_out[half + i];
    } else {
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d_model) return;
        hidden[i] += layer_out[i];
    }
}

/* Fused SwiGLU activation: out[i] = silu(gate[i]) * up[i] */
__global__ void kernel_silu_mul(
    float* __restrict__ out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = silu_dev(gate[i]) * up[i];
}

/* Zero-copy f32 vector transfer between VRAM d_hidden and mapped pinned DDR5 bridge */
__global__ void kernel_copy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i];
}

/* Exact HuggingFace NeoX-style RoPE in-place over [n_heads, head_dim] */
__global__ void kernel_rope_neox(
    float* __restrict__ x,
    uint32_t n_heads,
    uint32_t head_dim,
    uint64_t pos,
    float rope_theta
) {
    uint32_t half = head_dim >> 1;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = n_heads * half;
    if (idx >= total) return;

    uint32_t h = idx / half;
    uint32_t j = idx % half;
    double angle = static_cast<double>(pos) * pow(
        static_cast<double>(rope_theta),
        -(2.0 * static_cast<double>(j)) / static_cast<double>(head_dim)
    );
    float c = static_cast<float>(cos(angle));
    float s = static_cast<float>(sin(angle));

    float* xh = x + static_cast<size_t>(h) * head_dim;
    float x0 = xh[j];
    float x1 = xh[j + half];
    xh[j] = x0 * c - x1 * s;
    xh[j + half] = x1 * c + x0 * s;
}

/* Write (k, v) into fixed circular O(1) sliding-window ring slot (pos % window_size) */
__global__ void kernel_kv_ring_write(
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    const float* __restrict__ k,
    const float* __restrict__ v,
    uint32_t kv_dim,
    uint32_t window_size,
    uint64_t pos
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    size_t slot = static_cast<size_t>(pos % window_size);
    k_ring[slot * kv_dim + i] = k[i];
    v_ring[slot * kv_dim + i] = v[i];
}

/*
 * Online Flash-Decoding GQA Sliding-Window Attention kernel.
 * 1 warp (32 threads) per query head `h`. Zero dynamic/shared memory; supports
 * head_dim up to 256 (8 registers/thread) and arbitrary O(1) window_size.
 */
__global__ void kernel_gqa_swa_decode(
    float* __restrict__ out,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    const float* __restrict__ q,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t window_size,
    uint64_t pos
) {
    uint32_t h = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (h >= n_heads || lane >= 32u) return;

    uint32_t kv_rep = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
    if (kv_rep == 0u) kv_rep = 1u;
    uint32_t kv_h = h / kv_rep;
    size_t kv_dim = static_cast<size_t>(n_kv_heads) * head_dim;
    uint32_t valid_len = ((pos + 1ull) < static_cast<uint64_t>(window_size))
        ? static_cast<uint32_t>(pos + 1ull)
        : window_size;
    float scale = rsqrtf(static_cast<float>(head_dim));

    const float* q_h = q + static_cast<size_t>(h) * head_dim;
    float* out_h = out + static_cast<size_t>(h) * head_dim;

    float q_reg[8];
    float acc[8];
    uint32_t n_chunks = (head_dim + 31u) >> 5;
    for (uint32_t ch = 0; ch < n_chunks && ch < 8u; ++ch) {
        uint32_t d = ch * 32u + lane;
        q_reg[ch] = (d < head_dim) ? q_h[d] : 0.0f;
        acc[ch] = 0.0f;
    }

    float max_s = -INFINITY;
    float sum_exp = 0.0f;

    for (uint32_t t = 0; t < valid_len; ++t) {
        const float* k_t = k_ring + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kv_h) * head_dim;
        const float* v_t = v_ring + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kv_h) * head_dim;

        float local_dot = 0.0f;
        for (uint32_t ch = 0; ch < n_chunks && ch < 8u; ++ch) {
            uint32_t d = ch * 32u + lane;
            if (d < head_dim) {
                local_dot = fmaf(q_reg[ch], k_t[d], local_dot);
            }
        }
        float dot = warp_reduce_sum(local_dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float s = dot * scale;

        if (s > max_s) {
            float corr = (max_s == -INFINITY) ? 0.0f : expf(max_s - s);
            sum_exp = sum_exp * corr + 1.0f;
            for (uint32_t ch = 0; ch < n_chunks && ch < 8u; ++ch) {
                uint32_t d = ch * 32u + lane;
                if (d < head_dim) {
                    acc[ch] = fmaf(acc[ch], corr, v_t[d]);
                }
            }
            max_s = s;
        } else {
            float w = expf(s - max_s);
            sum_exp += w;
            for (uint32_t ch = 0; ch < n_chunks && ch < 8u; ++ch) {
                uint32_t d = ch * 32u + lane;
                if (d < head_dim) {
                    acc[ch] = fmaf(w, v_t[d], acc[ch]);
                }
            }
        }
    }

    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t ch = 0; ch < n_chunks && ch < 8u; ++ch) {
        uint32_t d = ch * 32u + lane;
        if (d < head_dim) {
            out_h[d] = acc[ch] * inv_sum;
        }
    }
}

struct DeviceLayer {
    uint32_t is_hybrid_attn = 0;
    uint32_t hybrid_slot_idx = 0;

    float* norm_w = nullptr;
    uint8_t* in_proj_w = nullptr;
    uint32_t in_proj_dtype = 0;
    float* conv1d_w = nullptr;
    float* conv1d_b = nullptr;
    uint8_t* x_proj_w = nullptr;
    uint32_t x_proj_dtype = 0;
    uint8_t* dt_proj_w = nullptr;
    uint32_t dt_proj_dtype = 0;
    float* dt_proj_b = nullptr;
    float* a_log = nullptr;
    float* d_skip = nullptr;
    uint8_t* out_proj_w = nullptr;
    uint32_t out_proj_dtype = 0;

    uint32_t attn_n_heads = 0;
    uint32_t attn_n_kv_heads = 0;
    uint32_t attn_head_dim = 0;
    uint32_t attn_window_size = 0;
    float attn_rope_theta = 10000.0f;
    uint8_t* q_proj_w = nullptr;
    uint32_t q_proj_dtype = 0;
    float* q_proj_b = nullptr;
    uint8_t* k_proj_w = nullptr;
    uint32_t k_proj_dtype = 0;
    float* k_proj_b = nullptr;
    uint8_t* v_proj_w = nullptr;
    uint32_t v_proj_dtype = 0;
    float* v_proj_b = nullptr;
    uint8_t* o_proj_w = nullptr;
    uint32_t o_proj_dtype = 0;

    uint32_t d_ff = 0;
    float* post_norm_w = nullptr;
    uint8_t* gate_proj_w = nullptr;
    uint32_t gate_proj_dtype = 0;
    uint8_t* up_proj_w = nullptr;
    uint32_t up_proj_dtype = 0;
    uint8_t* down_proj_w = nullptr;
    uint32_t down_proj_dtype = 0;
};

template <typename T>
bool upload_buf(T** dst, const void* src, size_t bytes, size_t* total_bytes) {
    if (!src || bytes == 0) {
        *dst = nullptr;
        return true;
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(ptr);
        return false;
    }
    *dst = reinterpret_cast<T*>(ptr);
    if (total_bytes) *total_bytes += bytes;
    return true;
}

void launch_matvec(
    cudaStream_t stream,
    float* out,
    const uint8_t* weight,
    uint32_t dtype,
    const float* x,
    const float* bias,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t warps_per_block = 4;
    const uint32_t threads = warps_per_block * 32;
    const uint32_t blocks = (rows + warps_per_block - 1) / warps_per_block;

    if (dtype == BSSM_DTYPE_F32) {
        kernel_matvec_f32<<<blocks, threads, 0, stream>>>(
            out, reinterpret_cast<const float*>(weight), x, bias, rows, cols
        );
    } else if (dtype == BSSM_DTYPE_Q8_0) {
        kernel_matvec_q8_0<<<blocks, threads, 0, stream>>>(
            out, weight, x, bias, rows, cols
        );
    } else if (dtype == BSSM_DTYPE_Q4_0) {
        kernel_matvec_q4_0<<<blocks, threads, 0, stream>>>(
            out, weight, x, bias, rows, cols
        );
    } else if (dtype == BSSM_DTYPE_IQ4_XS) {
        kernel_matvec_iq4_xs<<<blocks, threads, 0, stream>>>(
            out, weight, x, bias, rows, cols
        );
    }
}

} // namespace

struct BssmCudaContext {
    BssmCudaConfig cfg;
    cudaStream_t stream = nullptr;

    uint8_t* emb_w = nullptr;
    uint32_t emb_dtype = 0;
    float* norm_f_w = nullptr;
    uint8_t* lm_head_w = nullptr;
    uint32_t lm_head_dtype = 0;
    bool lm_head_owned = false;

    DeviceLayer* layers = nullptr;

    /* O(1) persistent recurrent state arena in VRAM */
    float* conv_states = nullptr;
    float* ssm_states = nullptr;
    float* kv_k_rings = nullptr;
    float* kv_v_rings = nullptr;
    size_t conv_stride = 0;
    size_t ssm_stride = 0;
    size_t kv_ring_stride = 0;
    size_t conv_total_bytes = 0;
    size_t ssm_total_bytes = 0;
    size_t kv_total_bytes = 0;
    uint64_t step_pos = 0;

    /* Per-token preallocated scratch buffers in VRAM */
    float* d_hidden = nullptr;
    float* d_normed = nullptr;
    float* d_xz = nullptr;
    float* d_x_act = nullptr;
    float* d_z_act = nullptr;
    float* d_x_dbl = nullptr;
    float* d_dt_raw = nullptr;
    float* d_ssm_y = nullptr;
    float* d_layer_out = nullptr;
    float* d_attn_q = nullptr;
    float* d_attn_k = nullptr;
    float* d_attn_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_mlp_gate = nullptr;
    float* d_mlp_up = nullptr;
    float* d_mlp_act = nullptr;
    float* d_logits = nullptr;
};

namespace {

bool alloc_arena_and_scratch(BssmCudaContext* ctx, size_t* out_vram_arena_bytes) {
    const BssmCudaConfig* cfg = &ctx->cfg;
    ctx->conv_stride = static_cast<size_t>(cfg->d_inner) * (cfg->d_conv - 1);
    ctx->ssm_stride = static_cast<size_t>(cfg->d_inner) * cfg->d_state;
    ctx->conv_total_bytes = static_cast<size_t>(cfg->n_layers) * ctx->conv_stride * sizeof(float);
    ctx->ssm_total_bytes = static_cast<size_t>(cfg->n_layers) * ctx->ssm_stride * sizeof(float);
    ctx->kv_ring_stride = static_cast<size_t>(cfg->max_attn_window) * cfg->max_kv_dim;
    ctx->kv_total_bytes = static_cast<size_t>(cfg->num_hybrid_layers) * ctx->kv_ring_stride * sizeof(float);

    bool ok =
        cudaMalloc(&ctx->d_hidden, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_normed, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_xz, static_cast<size_t>(2 * cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_x_act, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_z_act, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_x_dbl, static_cast<size_t>(cfg->dt_rank + 2 * cfg->d_state) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_dt_raw, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_ssm_y, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_layer_out, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess;

    if (ok && ctx->conv_total_bytes > 0) {
        ok = cudaMalloc(&ctx->conv_states, ctx->conv_total_bytes) == cudaSuccess;
    }
    if (ok && ctx->ssm_total_bytes > 0) {
        ok = cudaMalloc(&ctx->ssm_states, ctx->ssm_total_bytes) == cudaSuccess;
    }
    if (ok && cfg->vocab_size > 0) {
        ok = cudaMalloc(&ctx->d_logits, static_cast<size_t>(cfg->vocab_size) * sizeof(float)) == cudaSuccess;
    }

    if (ok && cfg->num_hybrid_layers > 0 && ctx->kv_total_bytes > 0) {
        ok = cudaMalloc(&ctx->kv_k_rings, ctx->kv_total_bytes) == cudaSuccess &&
             cudaMalloc(&ctx->kv_v_rings, ctx->kv_total_bytes) == cudaSuccess &&
             cudaMalloc(&ctx->d_attn_q, static_cast<size_t>(cfg->max_q_dim) * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&ctx->d_attn_k, static_cast<size_t>(cfg->max_kv_dim) * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&ctx->d_attn_v, static_cast<size_t>(cfg->max_kv_dim) * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&ctx->d_attn_out, static_cast<size_t>(cfg->max_q_dim) * sizeof(float)) == cudaSuccess;
    }

    if (ok && cfg->max_d_ff > 0) {
        size_t mlp_bytes = static_cast<size_t>(cfg->max_d_ff) * sizeof(float);
        ok = cudaMalloc(&ctx->d_mlp_gate, mlp_bytes) == cudaSuccess &&
             cudaMalloc(&ctx->d_mlp_up, mlp_bytes) == cudaSuccess &&
             cudaMalloc(&ctx->d_mlp_act, mlp_bytes) == cudaSuccess;
    }

    if (ok && out_vram_arena_bytes) {
        *out_vram_arena_bytes = ctx->conv_total_bytes + ctx->ssm_total_bytes + 2 * ctx->kv_total_bytes;
    }
    return ok;
}

void launch_layer_kernels(
    BssmCudaContext* ctx,
    uint32_t layer_idx,
    const BssmCudaLayerWeightsDev& L
) {
    const BssmCudaConfig& c = ctx->cfg;
    cudaStream_t st = ctx->stream;

    uint32_t blk_dmodel = (c.d_model + 255u) / 256u;
    uint32_t blk_dinner = (c.d_inner + 255u) / 256u;
    uint32_t norm_threads = (c.d_model >= 256u) ? 256u : ((c.d_model + 31u) & ~31u);
    if (norm_threads < 32u) norm_threads = 32u;

    kernel_rmsnorm<<<1, norm_threads, 0, st>>>(
        ctx->d_normed, ctx->d_hidden, L.norm_w, c.d_model, c.rms_norm_eps
    );

    if (L.is_hybrid_attn != 0) {
        uint32_t q_dim = L.attn_n_heads * L.attn_head_dim;
        uint32_t kv_dim = L.attn_n_kv_heads * L.attn_head_dim;
        uint32_t half_hd = L.attn_head_dim >> 1;

        launch_matvec(
            st, ctx->d_attn_q, reinterpret_cast<const uint8_t*>(L.q_proj_w), L.q_proj_dtype,
            ctx->d_normed, L.q_proj_b, q_dim, c.d_model
        );
        launch_matvec(
            st, ctx->d_attn_k, reinterpret_cast<const uint8_t*>(L.k_proj_w), L.k_proj_dtype,
            ctx->d_normed, L.k_proj_b, kv_dim, c.d_model
        );
        launch_matvec(
            st, ctx->d_attn_v, reinterpret_cast<const uint8_t*>(L.v_proj_w), L.v_proj_dtype,
            ctx->d_normed, L.v_proj_b, kv_dim, c.d_model
        );

        uint32_t rope_q_blks = (L.attn_n_heads * half_hd + 255u) / 256u;
        uint32_t rope_k_blks = (L.attn_n_kv_heads * half_hd + 255u) / 256u;
        kernel_rope_neox<<<rope_q_blks, 256, 0, st>>>(
            ctx->d_attn_q, L.attn_n_heads, L.attn_head_dim, ctx->step_pos, L.attn_rope_theta
        );
        kernel_rope_neox<<<rope_k_blks, 256, 0, st>>>(
            ctx->d_attn_k, L.attn_n_kv_heads, L.attn_head_dim, ctx->step_pos, L.attn_rope_theta
        );

        float* k_ring = ctx->kv_k_rings + static_cast<size_t>(L.hybrid_slot_idx) * ctx->kv_ring_stride;
        float* v_ring = ctx->kv_v_rings + static_cast<size_t>(L.hybrid_slot_idx) * ctx->kv_ring_stride;
        uint32_t blk_kv = (kv_dim + 255u) / 256u;
        kernel_kv_ring_write<<<blk_kv, 256, 0, st>>>(
            k_ring, v_ring, ctx->d_attn_k, ctx->d_attn_v, kv_dim, L.attn_window_size, ctx->step_pos
        );

        kernel_gqa_swa_decode<<<L.attn_n_heads, 32, 0, st>>>(
            ctx->d_attn_out, k_ring, v_ring, ctx->d_attn_q,
            L.attn_n_heads, L.attn_n_kv_heads, L.attn_head_dim, L.attn_window_size, ctx->step_pos
        );

        launch_matvec(
            st, ctx->d_layer_out, reinterpret_cast<const uint8_t*>(L.o_proj_w), L.o_proj_dtype,
            ctx->d_attn_out, nullptr, c.d_model, q_dim
        );

        /* Exact pretrained Transformer residual */
        kernel_residual_or_reversible<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, ctx->d_layer_out, c.d_model, 0
        );
    } else {
        float* conv_st = ctx->conv_states + static_cast<size_t>(layer_idx) * ctx->conv_stride;
        float* ssm_st = ctx->ssm_states + static_cast<size_t>(layer_idx) * ctx->ssm_stride;

        launch_matvec(
            st, ctx->d_xz, reinterpret_cast<const uint8_t*>(L.in_proj_w), L.in_proj_dtype,
            ctx->d_normed, nullptr, 2 * c.d_inner, c.d_model
        );

        kernel_conv1d_silu_xz<<<blk_dinner, 256, 0, st>>>(
            ctx->d_x_act, ctx->d_z_act, conv_st, ctx->d_xz, L.conv1d_w, L.conv1d_b, c.d_inner, c.d_conv
        );

        launch_matvec(
            st, ctx->d_x_dbl, reinterpret_cast<const uint8_t*>(L.x_proj_w), L.x_proj_dtype,
            ctx->d_x_act, nullptr, c.dt_rank + 2 * c.d_state, c.d_inner
        );

        launch_matvec(
            st, ctx->d_dt_raw, reinterpret_cast<const uint8_t*>(L.dt_proj_w), L.dt_proj_dtype,
            ctx->d_x_dbl, L.dt_proj_b, c.d_inner, c.dt_rank
        );

        kernel_mamba_scan_gate<<<blk_dinner, 256, 0, st>>>(
            ctx->d_ssm_y, ssm_st, ctx->d_x_act, ctx->d_dt_raw, L.a_log, ctx->d_x_dbl,
            L.d_skip, ctx->d_z_act, c.d_inner, c.d_state, c.dt_rank
        );

        launch_matvec(
            st, ctx->d_layer_out, reinterpret_cast<const uint8_t*>(L.out_proj_w), L.out_proj_dtype,
            ctx->d_ssm_y, nullptr, c.d_model, c.d_inner
        );

        kernel_residual_or_reversible<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, ctx->d_layer_out, c.d_model, c.use_reversible
        );
    }

    /* Optional MOHAWK preserved SwiGLU MLP block (stateless, O(1) memory) */
    if (L.d_ff > 0 && L.post_norm_w && L.gate_proj_w && L.up_proj_w && L.down_proj_w) {
        uint32_t blk_dff = (L.d_ff + 255u) / 256u;
        kernel_rmsnorm<<<1, norm_threads, 0, st>>>(
            ctx->d_normed, ctx->d_hidden, L.post_norm_w, c.d_model, c.rms_norm_eps
        );
        launch_matvec(
            st, ctx->d_mlp_gate, reinterpret_cast<const uint8_t*>(L.gate_proj_w), L.gate_proj_dtype,
            ctx->d_normed, nullptr, L.d_ff, c.d_model
        );
        launch_matvec(
            st, ctx->d_mlp_up, reinterpret_cast<const uint8_t*>(L.up_proj_w), L.up_proj_dtype,
            ctx->d_normed, nullptr, L.d_ff, c.d_model
        );
        kernel_silu_mul<<<blk_dff, 256, 0, st>>>(
            ctx->d_mlp_act, ctx->d_mlp_gate, ctx->d_mlp_up, L.d_ff
        );
        launch_matvec(
            st, ctx->d_layer_out, reinterpret_cast<const uint8_t*>(L.down_proj_w), L.down_proj_dtype,
            ctx->d_mlp_act, nullptr, c.d_model, L.d_ff
        );
        kernel_residual_or_reversible<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, ctx->d_layer_out, c.d_model, 0
        );
    }
}

BssmCudaLayerWeightsDev to_dev_view(const DeviceLayer& L) {
    BssmCudaLayerWeightsDev v{};
    v.is_hybrid_attn = L.is_hybrid_attn;
    v.hybrid_slot_idx = L.hybrid_slot_idx;
    v.norm_w = L.norm_w;
    v.in_proj_w = L.in_proj_w;
    v.in_proj_dtype = L.in_proj_dtype;
    v.conv1d_w = L.conv1d_w;
    v.conv1d_b = L.conv1d_b;
    v.x_proj_w = L.x_proj_w;
    v.x_proj_dtype = L.x_proj_dtype;
    v.dt_proj_w = L.dt_proj_w;
    v.dt_proj_dtype = L.dt_proj_dtype;
    v.dt_proj_b = L.dt_proj_b;
    v.a_log = L.a_log;
    v.d_skip = L.d_skip;
    v.out_proj_w = L.out_proj_w;
    v.out_proj_dtype = L.out_proj_dtype;
    v.attn_n_heads = L.attn_n_heads;
    v.attn_n_kv_heads = L.attn_n_kv_heads;
    v.attn_head_dim = L.attn_head_dim;
    v.attn_window_size = L.attn_window_size;
    v.attn_rope_theta = L.attn_rope_theta;
    v.q_proj_w = L.q_proj_w;
    v.q_proj_dtype = L.q_proj_dtype;
    v.q_proj_b = L.q_proj_b;
    v.k_proj_w = L.k_proj_w;
    v.k_proj_dtype = L.k_proj_dtype;
    v.k_proj_b = L.k_proj_b;
    v.v_proj_w = L.v_proj_w;
    v.v_proj_dtype = L.v_proj_dtype;
    v.v_proj_b = L.v_proj_b;
    v.o_proj_w = L.o_proj_w;
    v.o_proj_dtype = L.o_proj_dtype;
    v.d_ff = L.d_ff;
    v.post_norm_w = L.post_norm_w;
    v.gate_proj_w = L.gate_proj_w;
    v.gate_proj_dtype = L.gate_proj_dtype;
    v.up_proj_w = L.up_proj_w;
    v.up_proj_dtype = L.up_proj_dtype;
    v.down_proj_w = L.down_proj_w;
    v.down_proj_dtype = L.down_proj_dtype;
    return v;
}

} // namespace

extern "C" {

int bssm_cuda_device_info(
    char* name_buf,
    size_t name_buf_len,
    size_t* free_bytes,
    size_t* total_bytes,
    int* cc_major,
    int* cc_minor
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return -1;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return -2;
    }
    if (name_buf && name_buf_len > 0) {
        snprintf(name_buf, name_buf_len, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        return -3;
    }
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return 0;
}

void bssm_cuda_ctx_destroy(BssmCudaContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
        cudaStreamDestroy(ctx->stream);
    }
    if (ctx->layers) {
        for (uint32_t i = 0; i < ctx->cfg.n_layers; ++i) {
            cudaFree(ctx->layers[i].norm_w);
            cudaFree(ctx->layers[i].in_proj_w);
            cudaFree(ctx->layers[i].conv1d_w);
            cudaFree(ctx->layers[i].conv1d_b);
            cudaFree(ctx->layers[i].x_proj_w);
            cudaFree(ctx->layers[i].dt_proj_w);
            cudaFree(ctx->layers[i].dt_proj_b);
            cudaFree(ctx->layers[i].a_log);
            cudaFree(ctx->layers[i].d_skip);
            cudaFree(ctx->layers[i].out_proj_w);
            cudaFree(ctx->layers[i].q_proj_w);
            cudaFree(ctx->layers[i].q_proj_b);
            cudaFree(ctx->layers[i].k_proj_w);
            cudaFree(ctx->layers[i].k_proj_b);
            cudaFree(ctx->layers[i].v_proj_w);
            cudaFree(ctx->layers[i].v_proj_b);
            cudaFree(ctx->layers[i].o_proj_w);
            cudaFree(ctx->layers[i].post_norm_w);
            cudaFree(ctx->layers[i].gate_proj_w);
            cudaFree(ctx->layers[i].up_proj_w);
            cudaFree(ctx->layers[i].down_proj_w);
        }
        delete[] ctx->layers;
    }
    if (ctx->lm_head_owned) {
        cudaFree(ctx->lm_head_w);
    }
    cudaFree(ctx->emb_w);
    cudaFree(ctx->norm_f_w);
    cudaFree(ctx->conv_states);
    cudaFree(ctx->ssm_states);
    cudaFree(ctx->kv_k_rings);
    cudaFree(ctx->kv_v_rings);
    cudaFree(ctx->d_hidden);
    cudaFree(ctx->d_normed);
    cudaFree(ctx->d_xz);
    cudaFree(ctx->d_x_act);
    cudaFree(ctx->d_z_act);
    cudaFree(ctx->d_x_dbl);
    cudaFree(ctx->d_dt_raw);
    cudaFree(ctx->d_ssm_y);
    cudaFree(ctx->d_layer_out);
    cudaFree(ctx->d_attn_q);
    cudaFree(ctx->d_attn_k);
    cudaFree(ctx->d_attn_v);
    cudaFree(ctx->d_attn_out);
    cudaFree(ctx->d_mlp_gate);
    cudaFree(ctx->d_mlp_up);
    cudaFree(ctx->d_mlp_act);
    cudaFree(ctx->d_logits);
    delete ctx;
}

BssmCudaContext* bssm_cuda_ctx_create(
    const BssmCudaConfig* cfg,
    const void* emb_w,
    size_t emb_bytes,
    uint32_t emb_dtype,
    const float* norm_f_w,
    const void* lm_head_w,
    size_t lm_head_bytes,
    uint32_t lm_head_dtype,
    const BssmCudaLayerWeightsHost* layers,
    size_t* out_vram_weights_bytes,
    size_t* out_vram_arena_bytes
) {
    if (!cfg || !emb_w || !norm_f_w || !layers) return nullptr;

    BssmCudaContext* ctx = new BssmCudaContext();
    ctx->cfg = *cfg;
    ctx->emb_dtype = emb_dtype;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    size_t vram_weights = 0;
    if (!upload_buf(&ctx->emb_w, emb_w, emb_bytes, &vram_weights) ||
        !upload_buf(&ctx->norm_f_w, norm_f_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights)) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    if (cfg->tied_embeddings != 0 || lm_head_w == nullptr) {
        ctx->lm_head_w = ctx->emb_w;
        ctx->lm_head_dtype = emb_dtype;
        ctx->lm_head_owned = false;
    } else {
        if (!upload_buf(&ctx->lm_head_w, lm_head_w, lm_head_bytes, &vram_weights)) {
            bssm_cuda_ctx_destroy(ctx);
            return nullptr;
        }
        ctx->lm_head_dtype = lm_head_dtype;
        ctx->lm_head_owned = true;
    }

    ctx->layers = new DeviceLayer[cfg->n_layers]();
    for (uint32_t i = 0; i < cfg->n_layers; ++i) {
        const BssmCudaLayerWeightsHost& h = layers[i];
        DeviceLayer& d = ctx->layers[i];
        d.is_hybrid_attn = h.is_hybrid_attn;
        d.hybrid_slot_idx = h.hybrid_slot_idx;
        d.in_proj_dtype = h.in_proj_dtype;
        d.x_proj_dtype = h.x_proj_dtype;
        d.dt_proj_dtype = h.dt_proj_dtype;
        d.out_proj_dtype = h.out_proj_dtype;
        d.attn_n_heads = h.attn_n_heads;
        d.attn_n_kv_heads = h.attn_n_kv_heads;
        d.attn_head_dim = h.attn_head_dim;
        d.attn_window_size = h.attn_window_size;
        d.attn_rope_theta = h.attn_rope_theta;
        d.q_proj_dtype = h.q_proj_dtype;
        d.k_proj_dtype = h.k_proj_dtype;
        d.v_proj_dtype = h.v_proj_dtype;
        d.o_proj_dtype = h.o_proj_dtype;
        d.d_ff = h.d_ff;
        d.gate_proj_dtype = h.gate_proj_dtype;
        d.up_proj_dtype = h.up_proj_dtype;
        d.down_proj_dtype = h.down_proj_dtype;

        bool ok = upload_buf(&d.norm_w, h.norm_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights);
        if (ok && h.is_hybrid_attn != 0) {
            size_t q_dim = static_cast<size_t>(h.attn_n_heads) * h.attn_head_dim;
            size_t kv_dim = static_cast<size_t>(h.attn_n_kv_heads) * h.attn_head_dim;
            ok = upload_buf(&d.q_proj_w, h.q_proj_w, h.q_proj_bytes, &vram_weights) &&
                 upload_buf(&d.q_proj_b, h.q_proj_b, h.q_proj_b ? q_dim * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.k_proj_w, h.k_proj_w, h.k_proj_bytes, &vram_weights) &&
                 upload_buf(&d.k_proj_b, h.k_proj_b, h.k_proj_b ? kv_dim * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.v_proj_w, h.v_proj_w, h.v_proj_bytes, &vram_weights) &&
                 upload_buf(&d.v_proj_b, h.v_proj_b, h.v_proj_b ? kv_dim * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.o_proj_w, h.o_proj_w, h.o_proj_bytes, &vram_weights);
        } else if (ok) {
            ok = upload_buf(&d.in_proj_w, h.in_proj_w, h.in_proj_bytes, &vram_weights) &&
                 upload_buf(&d.conv1d_w, h.conv1d_w, static_cast<size_t>(cfg->d_inner) * cfg->d_conv * sizeof(float), &vram_weights) &&
                 upload_buf(&d.conv1d_b, h.conv1d_b, h.conv1d_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.x_proj_w, h.x_proj_w, h.x_proj_bytes, &vram_weights) &&
                 upload_buf(&d.dt_proj_w, h.dt_proj_w, h.dt_proj_bytes, &vram_weights) &&
                 upload_buf(&d.dt_proj_b, h.dt_proj_b, h.dt_proj_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.a_log, h.a_log, static_cast<size_t>(cfg->d_inner) * cfg->d_state * sizeof(float), &vram_weights) &&
                 upload_buf(&d.d_skip, h.d_skip, h.d_skip ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                 upload_buf(&d.out_proj_w, h.out_proj_w, h.out_proj_bytes, &vram_weights);
        }

        if (ok && h.d_ff > 0) {
            ok = upload_buf(&d.post_norm_w, h.post_norm_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights) &&
                 upload_buf(&d.gate_proj_w, h.gate_proj_w, h.gate_proj_bytes, &vram_weights) &&
                 upload_buf(&d.up_proj_w, h.up_proj_w, h.up_proj_bytes, &vram_weights) &&
                 upload_buf(&d.down_proj_w, h.down_proj_w, h.down_proj_bytes, &vram_weights);
        }

        if (!ok) {
            bssm_cuda_ctx_destroy(ctx);
            return nullptr;
        }
    }

    if (!alloc_arena_and_scratch(ctx, out_vram_arena_bytes) || bssm_cuda_ctx_reset(ctx) != 0) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    if (out_vram_weights_bytes) *out_vram_weights_bytes = vram_weights;
    return ctx;
}

BssmCudaContext* bssm_cuda_ctx_create_paged(
    const BssmCudaConfig* cfg,
    size_t* out_vram_arena_bytes
) {
    if (!cfg) return nullptr;
    BssmCudaContext* ctx = new BssmCudaContext();
    ctx->cfg = *cfg;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess ||
        !alloc_arena_and_scratch(ctx, out_vram_arena_bytes) ||
        bssm_cuda_ctx_reset(ctx) != 0) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

int bssm_cuda_ctx_reset(BssmCudaContext* ctx) {
    if (!ctx) return -1;
    if (ctx->conv_states && ctx->conv_total_bytes > 0) {
        if (cudaMemsetAsync(ctx->conv_states, 0, ctx->conv_total_bytes, ctx->stream) != cudaSuccess) return -2;
    }
    if (ctx->ssm_states && ctx->ssm_total_bytes > 0) {
        if (cudaMemsetAsync(ctx->ssm_states, 0, ctx->ssm_total_bytes, ctx->stream) != cudaSuccess) return -3;
    }
    if (ctx->kv_k_rings && ctx->kv_total_bytes > 0) {
        if (cudaMemsetAsync(ctx->kv_k_rings, 0, ctx->kv_total_bytes, ctx->stream) != cudaSuccess) return -5;
        if (cudaMemsetAsync(ctx->kv_v_rings, 0, ctx->kv_total_bytes, ctx->stream) != cudaSuccess) return -6;
    }
    ctx->step_pos = 0;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -4;
    return 0;
}

int bssm_cuda_forward_token(
    BssmCudaContext* ctx,
    uint32_t token_id,
    float* out_logits_host
) {
    if (!ctx || !ctx->layers || !out_logits_host || token_id >= ctx->cfg.vocab_size) return -1;
    const BssmCudaConfig& c = ctx->cfg;
    cudaStream_t st = ctx->stream;

    uint32_t blk_dmodel = (c.d_model + 255u) / 256u;
    uint32_t norm_threads = (c.d_model >= 256u) ? 256u : ((c.d_model + 31u) & ~31u);
    if (norm_threads < 32u) norm_threads = 32u;

    /* 1. Token embedding lookup directly into VRAM d_hidden */
    kernel_embed_lookup<<<blk_dmodel, 256, 0, st>>>(
        ctx->d_hidden, ctx->emb_w, ctx->emb_dtype, token_id, c.d_model
    );

    /* 2. All SSM / Reversible-SSM (+ optional SwiGLU MLP) layers on one CUDA stream */
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        BssmCudaLayerWeightsDev view = to_dev_view(ctx->layers[i]);
        launch_layer_kernels(ctx, i, view);
    }

    /* 3. Final RMSNorm + LM Head */
    kernel_rmsnorm<<<1, norm_threads, 0, st>>>(
        ctx->d_normed, ctx->d_hidden, ctx->norm_f_w, c.d_model, c.rms_norm_eps
    );

    launch_matvec(
        st, ctx->d_logits, ctx->lm_head_w, ctx->lm_head_dtype, ctx->d_normed, nullptr, c.vocab_size, c.d_model
    );

    /* 4. Single D2H transfer of logits */
    if (cudaMemcpyAsync(
            out_logits_host,
            ctx->d_logits,
            static_cast<size_t>(c.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost,
            st
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return -3;
    }
    ctx->step_pos += 1;
    return 0;
}

int bssm_cuda_embed_step_dev(
    BssmCudaContext* ctx,
    uint32_t token_id,
    const void* emb_dev_ptr,
    uint32_t emb_dtype
) {
    if (!ctx || !emb_dev_ptr || token_id >= ctx->cfg.vocab_size) return -1;
    uint32_t blk_dmodel = (ctx->cfg.d_model + 255u) / 256u;
    kernel_embed_lookup<<<blk_dmodel, 256, 0, ctx->stream>>>(
        ctx->d_hidden, reinterpret_cast<const uint8_t*>(emb_dev_ptr), emb_dtype, token_id, ctx->cfg.d_model
    );
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -2;
}

int bssm_cuda_layer_step_dev(
    BssmCudaContext* ctx,
    uint32_t layer_idx,
    const BssmCudaLayerWeightsDev* layer_dev
) {
    if (!ctx || !layer_dev || layer_idx >= ctx->cfg.n_layers) return -1;
    launch_layer_kernels(ctx, layer_idx, *layer_dev);
    /* Sync before returning so WeightPager may safely evict/free buffers on the next layer */
    return (cudaStreamSynchronize(ctx->stream) == cudaSuccess) ? 0 : -2;
}

int bssm_cuda_head_step_dev(
    BssmCudaContext* ctx,
    const float* norm_f_dev_ptr,
    const void* lm_head_dev_ptr,
    uint32_t lm_head_dtype,
    float* out_logits_host
) {
    if (!ctx || !norm_f_dev_ptr || !lm_head_dev_ptr || !out_logits_host) return -1;
    const BssmCudaConfig& c = ctx->cfg;
    cudaStream_t st = ctx->stream;

    uint32_t norm_threads = (c.d_model >= 256u) ? 256u : ((c.d_model + 31u) & ~31u);
    if (norm_threads < 32u) norm_threads = 32u;

    kernel_rmsnorm<<<1, norm_threads, 0, st>>>(
        ctx->d_normed, ctx->d_hidden, norm_f_dev_ptr, c.d_model, c.rms_norm_eps
    );
    launch_matvec(
        st, ctx->d_logits, reinterpret_cast<const uint8_t*>(lm_head_dev_ptr), lm_head_dtype,
        ctx->d_normed, nullptr, c.vocab_size, c.d_model
    );
    if (cudaMemcpyAsync(
            out_logits_host,
            ctx->d_logits,
            static_cast<size_t>(c.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost,
            st
        ) != cudaSuccess) {
        return -2;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return -3;
    }
    ctx->step_pos += 1;
    return 0;
}

/* --- Phase 4 Pager CUDA Memory Primitives --- */
void* bssm_cuda_alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

void bssm_cuda_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

void* bssm_cuda_alloc_device(size_t bytes) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

void bssm_cuda_free_device(void* ptr) {
    if (ptr) cudaFree(ptr);
}

void* bssm_cuda_stream_create(void) {
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        return nullptr;
    }
    return reinterpret_cast<void*>(st);
}

void bssm_cuda_stream_destroy(void* stream) {
    if (stream) {
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    }
}

int bssm_cuda_memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess) ? 0 : -1;
}

int bssm_cuda_memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess) ? 0 : -1;
}

int bssm_cuda_stream_sync(void* stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : -1;
}

/* --- Heterogeneous Unified-Memory Split Engine (Zero-Copy Mapped Pinned Bridge) --- */
void* bssm_cuda_alloc_mapped(size_t bytes, void** out_dev_ptr) {
    if (bytes == 0 || !out_dev_ptr) return nullptr;
    void* host_ptr = nullptr;
    if (cudaHostAlloc(&host_ptr, bytes, cudaHostAllocMapped) != cudaSuccess) {
        return nullptr;
    }
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
        cudaFreeHost(host_ptr);
        return nullptr;
    }
    *out_dev_ptr = dev_ptr;
    return host_ptr;
}

void bssm_cuda_free_mapped(void* host_ptr) {
    if (host_ptr) cudaFreeHost(host_ptr);
}

BssmCudaContext* bssm_cuda_ctx_create_split(
    const BssmCudaConfig* cfg,
    const void* emb_w,
    size_t emb_bytes,
    uint32_t emb_dtype,
    const BssmCudaLayerWeightsHost* gpu_layers,
    size_t* out_vram_weights_bytes,
    size_t* out_vram_arena_bytes
) {
    if (!cfg) return nullptr;
    if (cfg->n_layers > 0 && !gpu_layers) return nullptr;

    BssmCudaContext* ctx = new BssmCudaContext();
    ctx->cfg = *cfg;
    ctx->emb_dtype = emb_dtype;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    size_t vram_weights = 0;
    if (emb_w && emb_bytes > 0) {
        if (!upload_buf(&ctx->emb_w, emb_w, emb_bytes, &vram_weights)) {
            bssm_cuda_ctx_destroy(ctx);
            return nullptr;
        }
    }

    if (cfg->n_layers > 0) {
        ctx->layers = new DeviceLayer[cfg->n_layers]();
        for (uint32_t i = 0; i < cfg->n_layers; ++i) {
            const BssmCudaLayerWeightsHost& h = gpu_layers[i];
            DeviceLayer& d = ctx->layers[i];
            d.is_hybrid_attn = h.is_hybrid_attn;
            d.hybrid_slot_idx = h.hybrid_slot_idx;
            d.in_proj_dtype = h.in_proj_dtype;
            d.x_proj_dtype = h.x_proj_dtype;
            d.dt_proj_dtype = h.dt_proj_dtype;
            d.out_proj_dtype = h.out_proj_dtype;
            d.attn_n_heads = h.attn_n_heads;
            d.attn_n_kv_heads = h.attn_n_kv_heads;
            d.attn_head_dim = h.attn_head_dim;
            d.attn_window_size = h.attn_window_size;
            d.attn_rope_theta = h.attn_rope_theta;
            d.q_proj_dtype = h.q_proj_dtype;
            d.k_proj_dtype = h.k_proj_dtype;
            d.v_proj_dtype = h.v_proj_dtype;
            d.o_proj_dtype = h.o_proj_dtype;
            d.d_ff = h.d_ff;
            d.gate_proj_dtype = h.gate_proj_dtype;
            d.up_proj_dtype = h.up_proj_dtype;
            d.down_proj_dtype = h.down_proj_dtype;

            bool ok = upload_buf(&d.norm_w, h.norm_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights);
            if (ok && h.is_hybrid_attn != 0) {
                size_t q_dim = static_cast<size_t>(h.attn_n_heads) * h.attn_head_dim;
                size_t kv_dim = static_cast<size_t>(h.attn_n_kv_heads) * h.attn_head_dim;
                ok = upload_buf(&d.q_proj_w, h.q_proj_w, h.q_proj_bytes, &vram_weights) &&
                     upload_buf(&d.q_proj_b, h.q_proj_b, h.q_proj_b ? q_dim * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.k_proj_w, h.k_proj_w, h.k_proj_bytes, &vram_weights) &&
                     upload_buf(&d.k_proj_b, h.k_proj_b, h.k_proj_b ? kv_dim * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.v_proj_w, h.v_proj_w, h.v_proj_bytes, &vram_weights) &&
                     upload_buf(&d.v_proj_b, h.v_proj_b, h.v_proj_b ? kv_dim * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.o_proj_w, h.o_proj_w, h.o_proj_bytes, &vram_weights);
            } else if (ok) {
                ok = upload_buf(&d.in_proj_w, h.in_proj_w, h.in_proj_bytes, &vram_weights) &&
                     upload_buf(&d.conv1d_w, h.conv1d_w, static_cast<size_t>(cfg->d_inner) * cfg->d_conv * sizeof(float), &vram_weights) &&
                     upload_buf(&d.conv1d_b, h.conv1d_b, h.conv1d_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.x_proj_w, h.x_proj_w, h.x_proj_bytes, &vram_weights) &&
                     upload_buf(&d.dt_proj_w, h.dt_proj_w, h.dt_proj_bytes, &vram_weights) &&
                     upload_buf(&d.dt_proj_b, h.dt_proj_b, h.dt_proj_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.a_log, h.a_log, static_cast<size_t>(cfg->d_inner) * cfg->d_state * sizeof(float), &vram_weights) &&
                     upload_buf(&d.d_skip, h.d_skip, h.d_skip ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
                     upload_buf(&d.out_proj_w, h.out_proj_w, h.out_proj_bytes, &vram_weights);
            }

            if (ok && h.d_ff > 0) {
                ok = upload_buf(&d.post_norm_w, h.post_norm_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights) &&
                     upload_buf(&d.gate_proj_w, h.gate_proj_w, h.gate_proj_bytes, &vram_weights) &&
                     upload_buf(&d.up_proj_w, h.up_proj_w, h.up_proj_bytes, &vram_weights) &&
                     upload_buf(&d.down_proj_w, h.down_proj_w, h.down_proj_bytes, &vram_weights);
            }

            if (!ok) {
                bssm_cuda_ctx_destroy(ctx);
                return nullptr;
            }
        }
    }

    if (!alloc_arena_and_scratch(ctx, out_vram_arena_bytes) || bssm_cuda_ctx_reset(ctx) != 0) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    if (out_vram_weights_bytes) *out_vram_weights_bytes = vram_weights;
    return ctx;
}

int bssm_cuda_forward_split_prefix(
    BssmCudaContext* ctx,
    uint32_t token_id,
    float* mapped_hidden_dev
) {
    if (!ctx || !mapped_hidden_dev) return -1;
    const BssmCudaConfig& c = ctx->cfg;
    cudaStream_t st = ctx->stream;
    uint32_t blk_dmodel = (c.d_model + 255u) / 256u;

    if (ctx->emb_w) {
        kernel_embed_lookup<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, ctx->emb_w, ctx->emb_dtype, token_id, c.d_model
        );
    } else {
        kernel_copy_f32<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, mapped_hidden_dev, c.d_model
        );
    }

    for (uint32_t i = 0; i < c.n_layers; ++i) {
        BssmCudaLayerWeightsDev view = to_dev_view(ctx->layers[i]);
        launch_layer_kernels(ctx, i, view);
    }

    kernel_copy_f32<<<blk_dmodel, 256, 0, st>>>(
        mapped_hidden_dev, ctx->d_hidden, c.d_model
    );

    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return -2;
    }
    ctx->step_pos += 1;
    return 0;
}

} // extern "C"
