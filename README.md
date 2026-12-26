# `bgustssm`

[![Crates.io](https://img.shields.io/crates/v/bgustssm.svg)](https://crates.io/crates/bgustssm) [![Docs.rs](https://docs.rs/bgustssm/badge.svg)](https://docs.rs/bgustssm) [![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Playground-BGUST%2Fbgustssm--playground-orange.svg)](https://huggingface.co/spaces/BGUST/bgustssm-playground) [![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-BGUST%2Fqwen2.5--0.5b--hybrid12--iq4xs--bssm-yellow.svg)](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm) [![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgustssm-181717.svg)](https://github.com/B-GUST/bgustssm) [![Showcase](https://img.shields.io/badge/showcase-bgustops.com-f97316.svg)](https://bgustops.com/portfolio/bgustssm) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**Minimalist 100% Rust + C11 AVX-512 + CUDA `sm_89` inference engine for Hybrid Mamba-2 + GQA Sliding-Window Attention, Reversible SSMs, and Sparse MoE (`.bssm` v1) with constant $O(1)$ state memory.**

> **Try & Explore on Hugging Face:** Open the interactive [**`BGUST/bgustssm-playground` Space**](https://huggingface.co/spaces/BGUST/bgustssm-playground) (interactive benchmark charts, verified `bgustssm` execution telemetry & outputs) or download our optimized **290.9 MiB `IQ4_XS` + `imatrix`** Hybrid 1:2 Mamba-2 checkpoint from [**`BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm`**](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm) to run locally with zero Python dependencies.

---

## Key Capabilities

- **Zero-Python Native Runtime** — Clean-room Rust orchestration over hand-tuned C11 AVX-512F/VNNI/BF16 kernels and optional CUDA `sm_89` acceleration (`--features cuda`).
- **Constant $O(1)$ Recurrent State Arena** — `Mamba-2` (SSD) and **Reversible Isomorphic Blocks** maintain fixed-size recurrent state independent of sequence length.
- **Heterogeneous GPU+CPU Split & 3-Tier Weight Paging** — Split layers across CUDA and multi-core AVX-512 via zero-copy `cudaHostAllocMapped` (transferring only the activation vector per token), or stream across VRAM / RAM / NVMe via `WeightPager` + `mmap`.
- **Quantization SOTA** — `IQ4_XS` (4.25 bpw non-linear 16-value LUT + native `imatrix`), `Q4_0`, `Q8_0`, and `F32` with CRC32-verified `.bssm` headers.
- **Sparse MoE Execution** — Top-$k$ router gating activating only selected experts per token.
- **Built-in Evaluation & Perplexity Harness** — Declarative benchmark & quality suites (`bgustssm eval`, `bgustssm perplexity`, `bgustssm bench`) with constant-memory assertions.

---

## Try It Locally with Our Distilled Hugging Face Model

### 1. Install `bgustssm` from crates.io

```bash
# Install CLI from crates.io (CPU AVX-512 / scalar)
cargo install bgustssm

# Or add as a Rust library dependency
cargo add bgustssm

# Enable optional NVIDIA CUDA acceleration (requires nvcc / CUDA Toolkit)
cargo install bgustssm --features cuda
```

### 2. Download the Optimized Distilled Checkpoint from Hugging Face

```bash
# Download qwen2.5-0.5b-hybrid12-iq4xs.bssm (290.9 MiB) + tokenizer.json
hf download BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm \
  qwen2.5-0.5b-hybrid12-iq4xs.bssm tokenizer.json \
  --local-dir ./bssm-demo
```

Or download directly from [**huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm**](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm).

### 3. Inspect, Benchmark Execution Time & Generate Text

```bash
# Verify CRC32 checksums of all 327 tensors and O(1) arena size
bgustssm inspect ./bssm-demo/qwen2.5-0.5b-hybrid12-iq4xs.bssm

# Measure 128-token wall-clock execution time & throughput (CPU AVX-512 or --device cuda)
bgustssm bench --model ./bssm-demo/qwen2.5-0.5b-hybrid12-iq4xs.bssm --steps 128 --device cpu
bgustssm bench --model ./bssm-demo/qwen2.5-0.5b-hybrid12-iq4xs.bssm --steps 128 --device cuda
bgustssm bench --model ./bssm-demo/qwen2.5-0.5b-hybrid12-iq4xs.bssm --steps 128 --device cuda --gpu-layers 16

# Run autoregressive text generation
bgustssm generate \
  --model ./bssm-demo/qwen2.5-0.5b-hybrid12-iq4xs.bssm \
  --tokenizer ./bssm-demo/tokenizer.json \
  --prompt "Explain State Space Models (Mamba-2):" \
  --max-tokens 64 \
  --repeat-penalty 1.15 \
  --device cpu
```

---

## Verified Benchmarks & Charts

Hardware: **AMD Ryzen 5 8645HS (6C/12T AVX-512, 14 GiB DDR5)** + **NVIDIA RTX 4050 Laptop (6 GiB GDDR6, CUDA `sm_89`)**.

![bgustssm Inference Benchmarks — Execution Time, Throughput & Heterogeneous Split](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm/resolve/main/assets/benchmark_execution.png)

### Live Execution Time (`qwen2.5-0.5b-hybrid12-iq4xs.bssm`, 128 Steps, 290.9 MiB)

| Execution Mode | Execution Time (128 tok) ↓ | Latency / Token ↓ | Throughput ↑ | VRAM Weights | O(1) State Arena |
|---|---:|---:|---:|---:|---:|
| **CUDA `sm_89` Resident** (`--device cuda`) | **0.877 s** | **6.85 ms** | **145.89 tok/s** | 290.3 MiB | 8.62 MiB (`constant = true`) |
| **Heterogeneous Split 16G / 8C** (`--gpu-layers 16`) | **1.468 s** | **11.47 ms** | **87.18 tok/s** | 143.4 MiB | 14.70 MiB (`constant = true`) |
| **Pure CPU AVX-512** (`--device cpu`) | **1.984 s** | **15.50 ms** | **64.52 tok/s** | 0 MiB | 8.62 MiB (`constant = true`) |

![MOHAWK Pure-Rust Distillation Quality, IQ4_XS Quantization & O(1) Memory Efficiency](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm/resolve/main/assets/benchmark_quality_memory.png)

### Distillation Quality & Heterogeneous Split Reference

| Model (`.bssm` v1) | Quantization | Disk Size | PPL ↓ | Top-1 / Top-5 Agree ↑ | Throughput / Speedup |
|---|---|---:|---:|---:|---|
| [`qwen2.5-0.5b-hybrid12-iq4xs.bssm`](https://huggingface.co/BGUST/qwen2.5-0.5b-hybrid12-iq4xs-bssm) | `IQ4_XS` + `imatrix` (4.25 bpw) | 290.9 MiB | **16.72** | **74.1% / 95.7%** | **145.9 tok/s** (`0.877 s` CUDA) · **87.2 tok/s** (Split) · **64.5 tok/s** (AVX-512) |
| `qwen2.5-0.5b-hybrid12-q8.bssm` | `Q8_0` (8.50 bpw) | 549.6 MiB | **13.45** (-96.2%) | **74.1% / 95.7%** | **133.7 tok/s** (CUDA `sm_89`, `8.62 MiB` O(1) arena) |
| `phi-3.5-mini-revmamba2-q4.bssm` (3.8B) | `Q4_0` (4.50 bpw) | 2.38 GiB | — | — | **18.17 tok/s** Split 24G/8C (**37.2×** vs PCIe pager) · **29.56 tok/s** CUDA (**60.3×**) |

---

## Attributions & Third-Party Credits

All references and upstream crates retain their original licenses (see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md)):

| Reference / Crate | License | Role in `bgustssm` |
|---|---|---|
| [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Alibaba Cloud / Qwen Team) | Apache-2.0 | Base teacher model & BPE tokenizer for the distilled Hugging Face demo checkpoint |
| [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow) | MIT | Mathematical reference for `KVALUES_IQ4NL` non-linear lookup table and `IQ4_XS` super-block layout (clean-room Rust/C11/CUDA implementation; no code copied) |
| [`Colibri`](https://github.com/JustVugg/colibri) (JustVugg) | Apache-2.0 | Architectural inspiration for 3-tier VRAM/RAM/NVMe `mmap` `WeightPager` and minimalist C kernel design |
| [`state-spaces/mamba`](https://github.com/state-spaces/mamba) (Dao & Gu) | Apache-2.0 | Mathematical specification of Mamba-1 / Mamba-2 (S6 / SSD) state-space models |
| [`MOHAWK`](https://github.com/goombalab/MOHAWK) (Bick et al., arXiv:2408.10189) | Apache-2.0 | Hybrid Transformer-to-SSM architectural alignment target |
| [`MambaInLlama`](https://github.com/jxiw/MambaInLlama) (Wang et al.) | Apache-2.0 | `(Q, K, V) -> (C, B, X)` projection mapping for distilled checkpoints |
| [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers), `memmap2`, `safetensors`, `crc32fast`, `cc` | Apache-2.0 / MIT | Runtime tokenization, zero-copy `mmap`, checksums, and C11/CUDA build integration |

---

## Contributing

Contributions from the open-source community are warmly welcome!

1. Fork this repository and create a branch (`git checkout -b feat/your-improvement`).
2. Run formatting, linting, and tests before opening a PR:
   ```bash
   cargo fmt --check
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   CARGO_BUILD_JOBS=2 cargo test -j 2
   ```
3. Follow the guidelines in [`CONTRIBUTING.md`](./CONTRIBUTING.md) and never commit `.env` files, credentials, or binary model weights.
4. Open a Pull Request describing **why** the change matters, **what** changed, and **how** it was tested.

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).
