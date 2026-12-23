# `bgustssm`

**Minimalist 100% Rust + C11/SIMD + CUDA inference engine for Mamba-2, Reversible SSMs, and MOHAWK-distilled models with constant $O(1)$ state memory.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](./THIRD_PARTY_LICENSES.md)

---

## What `bgustssm` IS (and what it is NOT)

### What it IS
- **Zero-Python native runtime** in Rust + C11 (`AVX-512` / `AVX2`) + CUDA (`sm_89` Mega-Kernel).
- **Zero-copy `.bssm` v1 binary format** (`4096B` page-aligned, `mmap`, per-tensor `CRC32` integrity, streaming `BssmStreamWriter`).
- **Strict $O(1)$ state memory (`SsmStateArena`)**: no growing KV-cache; `conv_state` and `ssm_state` stay byte-for-byte constant from token 1 to 100K+ tokens, with zero heap allocations per decode step.
- **Mixed-precision on-the-fly quantization (`F32`, `Q8_0`, `Q4_0`)**: keeps sensitive SSM/norm tensors in `F32` and packs heavy projections (`in_proj`, `out_proj`, `x_proj`, SwiGLU `gate/up/down_proj`, embeddings) in `Q8_0`/`Q4_0` decompressed in registers.
- **True MOHAWK SwiGLU MLP support (`FLAG_HAS_MLP`)**: runs Transformer→Mamba-2 distilled models (from `bgusttrainer`/`bgust_distill`) that preserve pretrained SwiGLU MLPs while replacing Self-Attention with Reversible Mamba-2.
- **Colibri-inspired 3-tier `WeightPager`** (`VRAM ↔ Pinned RAM ↔ NVMe mmap` with LRU eviction and async H2D DMA) for running models strictly inside a `--vram-mib` budget on consumer GPUs (e.g. 6 GiB RTX 4050).
- **Built-in declarative evaluation harness (`bgustssm eval`)**: Promptfoo-inspired JSON suites with deterministic/safety/repetition/SLA assertions, CI pass-rate gates, and baseline regression diffs.

### What it is NOT (yet)
- **Not a drop-in `llama.cpp` replacement for GGUF / Transformer KV-cache models** (it operates on `.bssm` SSM/Reversible containers; `bgustinfer` can serve both `bgustssm` and `llama-server`).
- **Not a general-purpose training framework** (distillation lives in `bgusttrainer::distill` / `bgust_distill`).
- **Not yet equipped with `IQ4_XS` / `IQ2_KS` non-linear quantizers or full Hybrid Attention+SSM layers** (`FLAG_HAS_HYBRID_ATTN` is reserved in the `.bssm` header for upcoming hybrid blocks).
- **Not yet validated with large-scale (>10M token) open-domain distillation corpora** (current MOHAWK checkpoints prove architectural fidelity and speed on small calibration corpora; open-domain fluency requires passing a large `--calibration-file` corpus during distillation).

---

## Architecture

```
HF *.safetensors ──► bgust_distill (Burn Wgpu Layer-Wise MOHAWK) ──► .bssm v1 (4096B aligned + CRC32)
                                                                            │
                     ┌──────────────────────────────────────────────────────┘
                     ▼
              BssmFile (mmap)
                     │
       ┌─────────────┼──────────────────────┐
       ▼             ▼                      ▼
  CPU C11 SIMD   CUDA Resident        CUDA 3-Tier WeightPager
  (AVX-512/AVX2) (sm_89 Mega-Kernel)  (VRAM ↔ Pinned RAM ↔ NVMe)
       └─────────────┼──────────────────────┘
                     ▼
        SsmStateArena (O(1) constant memory)
                     │
                     ▼
   CLI (`inspect`, `bench`, `generate`, `eval`) / `bgustinfer` HTTP API
```

### Core Modules
| Module | Responsibility |
|---|---|
| `src/format.rs` | `.bssm` v1 binary header, 4096B alignment, `CRC32` verification, `mmap`, `BssmStreamWriter` |
| `src/arena.rs` | Fixed $O(1)$ `SsmStateArena` (zero heap allocations during autoregressive decode) |
| `src/quant.rs` | Parallel mixed-precision `Q8_0` / `Q4_0` block quantizer and streaming `.bssm` quantizer |
| `src/kernels.rs` + `kernels/ssm_kernels.c` | Pure C11 `AVX-512` / `AVX2` kernels (`rmsnorm`, `gemv`, `conv1d`, `mamba_scan`, `reversible_couple`) |
| `src/cuda.rs` + `kernels/mamba_step.cu` | `sm_89` CUDA Mega-Kernel, `CudaMambaModel`, `CudaPagedMambaModel`, pinned async DMA |
| `src/pager.rs` | 3-tier LRU `WeightPager` (VRAM / Pinned RAM / NVMe `mmap`) with strict byte budgets |
| `src/model.rs` | Unified CPU inference runtime (`Mamba2`, `ReversibleMamba2`, `FLAG_HAS_MLP` SwiGLU) |
| `src/convert.rs` | Pure-Rust Hugging Face `.safetensors` → `.bssm` converter |
| `src/sampler.rs` | Deterministic greedy / temperature / top-p (`SplitMix64`) sampler |
| `src/eval.rs` | Promptfoo-inspired declarative benchmark & regression harness (`bgustssm eval`) |

---

## Quickstart

```bash
# Build CPU (AVX-512/AVX2 native)
cargo build --release -p bgustssm

# Build with CUDA Mega-Kernel + 3-tier WeightPager
cargo build --release -p bgustssm --features cuda

# Inspect container & verify CRC32 checksums
./target/release/bgustssm inspect --verify-crc models/qwen2.5-coder-0.5b-revmamba2-q4.bssm

# Benchmark on CUDA (resident vs strict 128 MiB VRAM paging)
./target/release/bgustssm bench --model models/qwen2.5-coder-0.5b-revmamba2-q4.bssm --steps 64 --device cuda
./target/release/bgustssm bench --model models/qwen2.5-coder-0.5b-revmamba2-q4.bssm --steps 32 --device cuda --vram-mib 128 --ram-mib 512

# Run declarative Promptfoo-style evaluation suite with CI gate
./target/release/bgustssm eval \
  --suite bgustssm/evals/default_suite.json \
  --model models/qwen2.5-coder-0.5b-revmamba2-q4.bssm \
  --tokenizer models/Qwen2.5-Coder-0.5B-Instruct/tokenizer.json \
  --device cuda \
  --out /tmp/eval_report.json \
  --min-pass-rate 0.8
```

---

## Verified Hardware Benchmarks (Ryzen 5 8645HS + RTX 4050 6 GiB)

| Distilled Model (`.bssm` Q4_0 + SwiGLU MLP) | Size | O(1) Arena | CPU AVX-512 | CUDA Resident | CUDA Paged (`WeightPager`) |
|---|---:|---:|---:|---:|---:|
| `SmolLM2-135M-RevMamba2` | 101 MiB | 2.50 MiB | ~58 tok/s | — | — |
| `Qwen2.5-0.5B-RevMamba2` | 319 MiB | 3.12 MiB | ~19 tok/s | 129.5 tok/s | 8.46 tok/s (`--vram-mib 128`) |
| `Qwen2.5-Coder-0.5B-RevMamba2` | 319 MiB | 3.12 MiB | ~18 tok/s | **139.8 tok/s** | **9.61 tok/s** (`--vram-mib 128`) |
| `Phi-3.5-mini-RevMamba2` (3.8B) | 2.38 GiB | **14.25 MiB** | — | **29.6 tok/s** | **3.53 tok/s** (`--vram-mib 1024`) |

---

## Third-Party Credits & Licenses

See [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md). Licensed under Apache-2.0.
