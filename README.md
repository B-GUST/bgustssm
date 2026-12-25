# `bgustssm`

**Minimalist 100% Rust + C11/SIMD + CUDA inference engine for Hybrid Mamba-2 + GQA Sliding-Window Attention, Reversible SSMs, and Sparse MoE (`.bssm` v1) with constant $O(1)$ state memory.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](./LICENSE)

---

## What `bgustssm` IS (and what it is NOT)

### What it IS
- **Zero-Python native runtime** in Rust + pure C11 (`AVX-512` / `AVX2` / scalar fallback with `BGUSTSSM_PORTABLE=1`) + CUDA (`sm_89` Mega-Kernel).
- **Zero-copy `.bssm` v1 binary container** (`4096B` page-aligned, `mmap`, per-tensor `CRC32` integrity, streaming `BssmStreamWriter`).
- **Strict $O(1)$ static state arena (`SsmStateArena`)**: fixed VRAM/RAM allocation from token 1 to 100K+ tokens (`state_memory_constant: true`), zero heap allocations per decode step, plus **O(1) snapshot/restore** and **BF16/FP16 stochastic-rounding compression** (`2.0×` memory reduction).
- **True Hybrid Attention + SSM (`FLAG_HAS_HYBRID_ATTN`)**: interleaves exact bounded-window GQA Sliding-Window Attention + RoPE NeoX layers with Reversible Mamba-2 (`FLAG_REVERSIBLE_COUPLING`) and MOHAWK SwiGLU MLPs (`FLAG_HAS_MLP`).
- **SOTA low-bit quantization (`F32`, `Q8_0`, `Q4_0`, `IQ4_XS` 4.25 bpw + `imatrix`)**: Gaussian non-linear codebook (`KVALUES_IQ4NL`) with importance-matrix calibration in both C11 AVX-512/AVX2 and CUDA `sm_89` (`5.5e-8` mean NLL CPU vs CUDA parity).
- **Heterogeneous GPU+CPU Split Engine (`--gpu-layers N`)**: keeps layers `0..N` resident on CUDA and runs `N..L` in-place on multi-core CPU AVX-512 over a `cudaHostAllocMapped` 16 KB zero-copy bridge (`37.2×` faster than PCIe weight paging on 3.8B).
- **Colibri-inspired 3-tier `WeightPager` + Idle Page Tuning**: `VRAM ↔ Pinned RAM ↔ NVMe mmap` with strict byte budgets, LRU eviction, pinned hot tensors, `cudaMemcpyAsync`, and OS page-cache release via `madvise(MADV_COLD / MADV_DONTNEED)`.
- **Colibri-MoE Sparse Execution (`FLAG_HAS_MOE`)**: Top-K softmax router (`route_topk_softmax`), LFU hot-expert tracker (`HotVram`/`WarmRam`/`ColdNvme`), speculative next-layer `madvise(MADV_WILLNEED)` prefetch, and cold-expert `madvise` page demotion.
- **Live `DynamicContextProfiler`**: O(1)-memory Shannon logit entropy, sliding-window repetition detection, and memory-pressure policy recommendations (`KeepActiveF32`, `TuneIdlePages`, `CompressStateBf16`, `CompressStateFp16`, `SuspendToDisk`).
- **Built-in evaluation & perplexity suite (`bgustssm eval` v2 + `perplexity`)**: deterministic/safety/SLA assertions, blind cross-provider LLM-as-a-Judge (`Assertion::LlmRubric`), multi-model `--matrix` comparison against `llama-server`, and pure-TCP SurrealDB MLOps persistence (`--surrealdb-url`).

### Current Limitations (Honest Scope)
- **Not a drop-in GGUF runner** (`bgustssm` runs `.bssm` v1 containers; `bgustinfer` can route both native `bgustssm` and external `llama-server`).
- **Sparse MoE (`FLAG_HAS_MOE`) execution is currently validated on CPU / heterogeneous CPU-tail with synthetic fixtures** — streaming real MoE teachers (e.g. DeepSeek-MoE / Qwen3-MoE) from `bgust_distill` and concurrent CUDA `HotVram` expert dispatch in `mamba_step.cu` are planned next.
- **`IQ2_KS` (2-bit)** is not yet implemented (`IQ4_XS` 4.25 bpw is the current lowest-bit quantizer).

---

## Core Modules

| Module | Responsibility |
|---|---|
| `src/format.rs` | `.bssm` v1 header, `FLAG_REVERSIBLE_COUPLING`, `FLAG_HAS_HYBRID_ATTN`, `FLAG_HAS_MLP`, `FLAG_HAS_MOE`, 4096B alignment, `CRC32`, `mmap` |
| `src/arena.rs` | Static $O(1)$ `SsmStateArena`, `SsmStateSnapshot`, `CompressedSsmStateSnapshot` (BF16/FP16 + unbiased stochastic rounding) |
| `src/context_profiler.rs` | Live `DynamicContextProfiler` (Shannon entropy, repetition ratio, memory-pressure policy actions) |
| `src/quant.rs` | `Q8_0`, `Q4_0`, and `IQ4_XS` (4.25 bpw) + `ImportanceMatrix` (`imatrix`) quantizer |
| `src/kernels.rs` + `kernels/ssm_kernels.c` | C11 `AVX-512`/`AVX2` kernels (`rmsnorm`, `gemv`, `iq4_xs`, `conv1d`, `mamba_scan`, `reversible_couple`, `gqa_swa`, `madvise` prefetch & idle page release) |
| `src/cuda.rs` + `kernels/mamba_step.cu` | `sm_89` CUDA Mega-Kernel, `CudaMambaModel`, `CudaPagedMambaModel`, `HeterogeneousSplitModel` (`cudaHostAllocMapped`) |
| `src/pager.rs` | 3-tier LRU `WeightPager` (`VRAM ↔ Pinned RAM ↔ NVMe mmap`) + `tune_idle_pages` |
| `src/moe.rs` | Sparse MoE Top-K routing, LFU hot-expert tier tracking, speculative prefetch & cold-expert `madvise` demotion |
| `src/eval.rs` + `llm_judge.rs` + `matrix.rs` | Declarative eval v2 (`LlmRubric` blind multi-judge panel + `--matrix`) |
| `src/perplexity.rs` + `mlops_sink.rs` | Sliding-window perplexity + pure-TCP SurrealDB sink (`mlops_evals`, `mlops_perplexity`) |

---

## Quickstart

```bash
# Build CPU (AVX-512/AVX2) or portable CI mode (BGUSTSSM_PORTABLE=1)
cargo build --release -p bgustssm

# Build with CUDA Mega-Kernel + Split Engine + 3-tier WeightPager
cargo build --release -p bgustssm --features cuda

# Quantize Q8_0 -> IQ4_XS (4.25 bpw) with imatrix calibration
./target/release/bgustssm quantize \
  --input models/qwen2.5-0.5b-hybrid12-q8.bssm \
  --output models/qwen2.5-0.5b-hybrid12-iq4xs.bssm \
  --quant iq4-xs \
  --imatrix-corpus corpus.txt \
  --tokenizer models/Qwen2.5-0.5B-Instruct/tokenizer.json

# Benchmark CUDA resident vs Heterogeneous Split GPU+CPU AVX-512
./target/release/bgustssm bench --model models/qwen2.5-0.5b-hybrid12-iq4xs.bssm --steps 64 --device cuda
./target/release/bgustssm bench --model models/qwen2.5-0.5b-hybrid12-iq4xs.bssm --steps 64 --device cuda --gpu-layers 16

# Generate with EOS stop, repetition penalty and --only-response
./target/release/bgustssm generate \
  --model models/qwen2.5-0.5b-hybrid12-iq4xs.bssm \
  --tokenizer models/Qwen2.5-0.5B-Instruct/tokenizer.json \
  --device cuda --repeat-penalty 1.15 --only-response \
  --prompt "State space models process long sequences in"

# Perplexity & Eval v2 persisted directly to SurrealDB
./target/release/bgustssm perplexity --model models/qwen2.5-0.5b-hybrid12-iq4xs.bssm --tokenizer models/Qwen2.5-0.5B-Instruct/tokenizer.json --corpus corpus.txt --device cuda --surrealdb-url http://127.0.0.1:8000
./target/release/bgustssm eval --suite bgustssm/evals/default_suite.json --model models/qwen2.5-0.5b-hybrid12-iq4xs.bssm --tokenizer models/Qwen2.5-0.5B-Instruct/tokenizer.json --device cuda --min-pass-rate 0.8
```

---

## Verified Hardware Benchmarks (Ryzen 5 8645HS + RTX 4050 6 GiB)

| Distilled Model (`.bssm`) | Quant | Size | O(1) Arena | CPU AVX-512 | Split GPU+CPU | CUDA Resident | Quality |
|---|---|---:|---:|---:|---:|---:|---|
| `SmolLM2-135M` Hybrid 1:8 | `IQ4_XS` | 101 MiB | 4.75 MiB | 105.6 tok/s | 161.6 tok/s (16/14) | **342.7 tok/s** | Parity `5.5e-8`, `5/5` eval |
| `Qwen2.5-0.5B` Hybrid 1:2 | `Q8_0` | 549 MiB | 8.62 MiB | — | — | **133.7 tok/s** | **PPL 13.45**, **74.1% Top-1**, **95.7% Top-5** |
| `Qwen2.5-0.5B` Hybrid 1:2 | `IQ4_XS` | 291 MiB | 8.62 MiB | — | 61.5 tok/s (16/8) | **134.9 tok/s** | **PPL 16.72**, `5/5` eval (`146.1 tok/s`) |
| `Phi-3.5-mini` 3.8B | `Q4_0` | 2.38 GiB | 14.25 MiB | 5.12 tok/s | **18.17 tok/s** (24/8) | **29.56 tok/s** | 37.2× faster than PCIe pager (0.49 tok/s) |

---

## License & Attributions

Licensed under **Apache-2.0**. Mandatory attributions (including `ik_llama.cpp` MIT for `KVALUES_IQ4NL` and MOHAWK/Mamba-2 literature) are documented in [NOTICE](./NOTICE) and [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).
