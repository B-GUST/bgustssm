#include "mamba_step.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BSSM_QK 32
#define BSSM_Q8_0_BLOCK_BYTES 34
#define BSSM_Q4_0_BLOCK_BYTES 18

namespace {

__device__ __forceinline__ float read_f16_le(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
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

struct DeviceLayer {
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
    size_t conv_stride = 0;
    size_t ssm_stride = 0;
    size_t conv_total_bytes = 0;
    size_t ssm_total_bytes = 0;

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
    float* d_logits = nullptr;
};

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
    cudaFree(ctx->d_hidden);
    cudaFree(ctx->d_normed);
    cudaFree(ctx->d_xz);
    cudaFree(ctx->d_x_act);
    cudaFree(ctx->d_z_act);
    cudaFree(ctx->d_x_dbl);
    cudaFree(ctx->d_dt_raw);
    cudaFree(ctx->d_ssm_y);
    cudaFree(ctx->d_layer_out);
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
        d.in_proj_dtype = h.in_proj_dtype;
        d.x_proj_dtype = h.x_proj_dtype;
        d.dt_proj_dtype = h.dt_proj_dtype;
        d.out_proj_dtype = h.out_proj_dtype;

        bool ok =
            upload_buf(&d.norm_w, h.norm_w, static_cast<size_t>(cfg->d_model) * sizeof(float), &vram_weights) &&
            upload_buf(&d.in_proj_w, h.in_proj_w, h.in_proj_bytes, &vram_weights) &&
            upload_buf(&d.conv1d_w, h.conv1d_w, static_cast<size_t>(cfg->d_inner) * cfg->d_conv * sizeof(float), &vram_weights) &&
            upload_buf(&d.conv1d_b, h.conv1d_b, h.conv1d_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
            upload_buf(&d.x_proj_w, h.x_proj_w, h.x_proj_bytes, &vram_weights) &&
            upload_buf(&d.dt_proj_w, h.dt_proj_w, h.dt_proj_bytes, &vram_weights) &&
            upload_buf(&d.dt_proj_b, h.dt_proj_b, h.dt_proj_b ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
            upload_buf(&d.a_log, h.a_log, static_cast<size_t>(cfg->d_inner) * cfg->d_state * sizeof(float), &vram_weights) &&
            upload_buf(&d.d_skip, h.d_skip, h.d_skip ? static_cast<size_t>(cfg->d_inner) * sizeof(float) : 0, &vram_weights) &&
            upload_buf(&d.out_proj_w, h.out_proj_w, h.out_proj_bytes, &vram_weights);

        if (!ok) {
            bssm_cuda_ctx_destroy(ctx);
            return nullptr;
        }
    }

    /* Allocate O(1) recurrent state arena in VRAM */
    ctx->conv_stride = static_cast<size_t>(cfg->d_inner) * (cfg->d_conv - 1);
    ctx->ssm_stride = static_cast<size_t>(cfg->d_inner) * cfg->d_state;
    ctx->conv_total_bytes = static_cast<size_t>(cfg->n_layers) * ctx->conv_stride * sizeof(float);
    ctx->ssm_total_bytes = static_cast<size_t>(cfg->n_layers) * ctx->ssm_stride * sizeof(float);

    bool arena_ok =
        cudaMalloc(&ctx->conv_states, ctx->conv_total_bytes) == cudaSuccess &&
        cudaMalloc(&ctx->ssm_states, ctx->ssm_total_bytes) == cudaSuccess &&
        cudaMalloc(&ctx->d_hidden, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_normed, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_xz, static_cast<size_t>(2 * cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_x_act, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_z_act, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_x_dbl, static_cast<size_t>(cfg->dt_rank + 2 * cfg->d_state) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_dt_raw, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_ssm_y, static_cast<size_t>(cfg->d_inner) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_layer_out, static_cast<size_t>(cfg->d_model) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ctx->d_logits, static_cast<size_t>(cfg->vocab_size) * sizeof(float)) == cudaSuccess;

    if (!arena_ok || bssm_cuda_ctx_reset(ctx) != 0) {
        bssm_cuda_ctx_destroy(ctx);
        return nullptr;
    }

    if (out_vram_weights_bytes) *out_vram_weights_bytes = vram_weights;
    if (out_vram_arena_bytes) *out_vram_arena_bytes = ctx->conv_total_bytes + ctx->ssm_total_bytes;
    return ctx;
}

int bssm_cuda_ctx_reset(BssmCudaContext* ctx) {
    if (!ctx) return -1;
    if (cudaMemsetAsync(ctx->conv_states, 0, ctx->conv_total_bytes, ctx->stream) != cudaSuccess) return -2;
    if (cudaMemsetAsync(ctx->ssm_states, 0, ctx->ssm_total_bytes, ctx->stream) != cudaSuccess) return -3;
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -4;
    return 0;
}

int bssm_cuda_forward_token(
    BssmCudaContext* ctx,
    uint32_t token_id,
    float* out_logits_host
) {
    if (!ctx || !out_logits_host || token_id >= ctx->cfg.vocab_size) return -1;
    const BssmCudaConfig& c = ctx->cfg;
    cudaStream_t st = ctx->stream;

    uint32_t blk_dmodel = (c.d_model + 255u) / 256u;
    uint32_t blk_dinner = (c.d_inner + 255u) / 256u;
    uint32_t norm_threads = (c.d_model >= 256u) ? 256u : ((c.d_model + 31u) & ~31u);
    if (norm_threads < 32u) norm_threads = 32u;

    /* 1. Token embedding lookup directly into VRAM d_hidden */
    kernel_embed_lookup<<<blk_dmodel, 256, 0, st>>>(
        ctx->d_hidden, ctx->emb_w, ctx->emb_dtype, token_id, c.d_model
    );

    /* 2. All SSM / Reversible-SSM layers on a single CUDA stream (zero host sync!) */
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        const DeviceLayer& L = ctx->layers[i];
        float* conv_st = ctx->conv_states + static_cast<size_t>(i) * ctx->conv_stride;
        float* ssm_st = ctx->ssm_states + static_cast<size_t>(i) * ctx->ssm_stride;

        kernel_rmsnorm<<<1, norm_threads, 0, st>>>(
            ctx->d_normed, ctx->d_hidden, L.norm_w, c.d_model, c.rms_norm_eps
        );

        launch_matvec(
            st, ctx->d_xz, L.in_proj_w, L.in_proj_dtype, ctx->d_normed, nullptr, 2 * c.d_inner, c.d_model
        );

        kernel_conv1d_silu_xz<<<blk_dinner, 256, 0, st>>>(
            ctx->d_x_act, ctx->d_z_act, conv_st, ctx->d_xz, L.conv1d_w, L.conv1d_b, c.d_inner, c.d_conv
        );

        launch_matvec(
            st, ctx->d_x_dbl, L.x_proj_w, L.x_proj_dtype, ctx->d_x_act, nullptr, c.dt_rank + 2 * c.d_state, c.d_inner
        );

        launch_matvec(
            st, ctx->d_dt_raw, L.dt_proj_w, L.dt_proj_dtype, ctx->d_x_dbl, L.dt_proj_b, c.d_inner, c.dt_rank
        );

        kernel_mamba_scan_gate<<<blk_dinner, 256, 0, st>>>(
            ctx->d_ssm_y, ssm_st, ctx->d_x_act, ctx->d_dt_raw, L.a_log, ctx->d_x_dbl,
            L.d_skip, ctx->d_z_act, c.d_inner, c.d_state, c.dt_rank
        );

        launch_matvec(
            st, ctx->d_layer_out, L.out_proj_w, L.out_proj_dtype, ctx->d_ssm_y, nullptr, c.d_model, c.d_inner
        );

        kernel_residual_or_reversible<<<blk_dmodel, 256, 0, st>>>(
            ctx->d_hidden, ctx->d_layer_out, c.d_model, c.use_reversible
        );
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

} // extern "C"
