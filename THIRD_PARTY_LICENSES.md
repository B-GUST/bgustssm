# Third-Party Licenses & Attribution Registry (`bgustssm`)

Este archivo registra desde el día 0 las licencias y créditos de todas las herramientas, referencias matemáticas y patrones de diseño que nutren `bgustssm`.

| Componente / Referencia | Repositorio | Licencia | Tipo de uso en `bgustssm` |
|---|---|---|---|
| `ik_llama.cpp` | https://github.com/ikawrakow/ik_llama.cpp | **MIT** | Referencia de cuantización `IQ4_XS`/`IQ4_KS`, kernels SIMD AVX-512 y baseline de benchmark |
| `Colibri` | https://github.com/JustVugg/colibri | **Apache-2.0** | Inspiración arquitectónica: paginación 3 niveles (VRAM / RAM / NVMe `mmap`), layout Int4 cache-friendly, core C minimalista |
| `Unsloth` (core) | https://github.com/unslothai/unsloth | **Apache-2.0** | Referencia exclusiva para destilación offline (Fase 3): QLoRA 4-bit y *chunked cross-entropy*. *(Cero código copiado de `unsloth-zoo` [LGPL-3.0] ni Studio [AGPL-3.0])* |
| `state-spaces/mamba` | https://github.com/state-spaces/mamba | **Apache-2.0 / BSD-like** *(sin endorsement)* | Referencia matemática Mamba-1/Mamba-2 (S6 / SSD) y pesos preentrenados de validación |
| `MambaInLlama` | https://github.com/jxiw/MambaInLlama | **Apache-2.0** | Receta de transferencia `(Q,K,V) → (C,B,X)` y destilación híbrida (Fase 3) |
| `MOHAWK` | arXiv:2408.10189 (`goombalab/MOHAWK`) | **Apache-2.0** | Destilación progresiva en 3 etapas (*Matrix → Hidden State → End-to-End KL*) |
| `memmap2` | https://github.com/RazrFalcon/memmap2-rs | **MIT / Apache-2.0** | Crate Rust para `mmap` zero-copy del formato `.bssm` |
| `cc-rs` | https://github.com/rust-lang/cc-rs | **MIT / Apache-2.0** | Compilación de los kernels C11/CUDA en `build.rs` |
| `crc32fast` | https://github.com/srijs/rust-crc32fast | **MIT / Apache-2.0** | Verificación de integridad CRC32 del header y tensores `.bssm` |
| `tokenizers` | https://github.com/huggingface/tokenizers | **Apache-2.0** | Tokenización BPE (Fase 1) |
