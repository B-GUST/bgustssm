# `bgustssm`

[![Crates.io](https://img.shields.io/crates/v/bgustssm.svg)](https://crates.io/crates/bgustssm) [![Docs.rs](https://docs.rs/bgustssm/badge.svg)](https://docs.rs/bgustssm) [![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgustssm-181717.svg)](https://github.com/B-GUST/bgustssm) [![Showcase](https://img.shields.io/badge/showcase-bgustops.com-f97316.svg)](https://bgustops.com/portfolio/bgustssm) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**Minimalist 100% Rust + C11 AVX-512 + CUDA `sm_89` inference engine for Hybrid Mamba-2 + GQA Sliding-Window Attention, Reversible SSMs, and Sparse MoE (`.bssm` v1) with constant $O(1)$ state memory.**

---

## Key Capabilities

- **Zero-Python Native Runtime** — Clean-room Rust orchestration over hand-tuned C11 AVX-512F/VNNI/BF16 kernels and optional CUDA `sm_89` acceleration (`--features cuda`).
- **Constant $O(1)$ Recurrent State Arena** — `Mamba-2` (SSD) and **Reversible Isomorphic Blocks** maintain fixed-size recurrent state independent of sequence length.
- **Static VRAM Arena & 3-Tier Weight Paging** — `StaticVramArena` eliminates mid-inference VRAM fragmentation; `WeightPager` streams layers across VRAM / RAM / NVMe via zero-copy `mmap` + `madvise` (`MADV_COLD` / `MADV_DONTNEED`) idle page tuning.
- **Quantization SOTA** — `IQ4_XS` (4.25 bpw non-linear 16-value LUT), `Q4_0`, `Q8_0`, and `F32` with CRC32-verified `.bssm` headers.
- **Sparse MoE Execution** — Top-$k$ router gating activating only selected experts per token.
- **Built-in Evaluation Harness** — Declarative benchmark & quality suites (`bgustssm eval`) with perplexity, throughput, and safety assertions.

## Verified Benchmarks

Hardware: **AMD Ryzen 5 8645HS (AVX-512)** + **NVIDIA RTX 4050 Laptop (6 GiB GDDR6, CUDA `sm_89`)**.

| Model (`.bssm` v1) | Quantization | Size | Throughput | Peak State Arena |
|---|---|---:|---:|---:|
| `qwen2.5-0.5b-hybrid12-iq4xs.bssm` | `IQ4_XS` (4.25 bpw) | 305 MB | **206.7 tok/s** (CUDA) · **171.6 tok/s** (AVX-512) | $O(1)$ constant |
| `qwen2.5-0.5b-hybrid12-q8.bssm` | `Q8_0` (8.5 bpw) | 576 MB | **138.4 tok/s** (CUDA) | $O(1)$ constant |
| `smollm2-135m-revmamba2-q4.bssm` | `Q4_0` (4.5 bpw) | 105 MB | **420+ tok/s** (AVX-512) | 9.7 KiB constant |

## Installation & Quickstart

```bash
# Install CLI from crates.io (CPU AVX-512 / scalar)
cargo install bgustssm

# Or add as a Rust library dependency
cargo add bgustssm

# Enable optional CUDA acceleration (requires nvcc / CUDA Toolkit)
cargo install bgustssm --features cuda
```

Run inference or benchmarks against a `.bssm` checkpoint:

```bash
bgustssm run --model ./qwen2.5-0.5b-hybrid12-iq4xs.bssm --tokenizer ./tokenizer.json --prompt "Explain Mamba-2 SSM in 3 bullet points:"
bgustssm bench --model ./qwen2.5-0.5b-hybrid12-iq4xs.bssm --tokens 128
```

## Attributions & Third-Party Credits

All references and upstream crates retain their original licenses (see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md)):

| Reference / Crate | License | Role in `bgustssm` |
|---|---|---|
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
