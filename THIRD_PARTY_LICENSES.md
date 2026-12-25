# Third-Party Licenses & Attribution Registry (`bgustssm`)

Este archivo registra desde el día 0 las licencias y créditos de todas las herramientas, referencias matemáticas y patrones de diseño que nutren `bgustssm`.

| Componente / Referencia | Repositorio | Licencia | Uso / inspiración en `bgustssm` | Para qué sirve |
|---|---|---|---|---|
| `ik_llama.cpp` | https://github.com/ikawrakow/ik_llama.cpp | **MIT** | Referencia matemática y tabla no-lineal `KVALUES_IQ4NL` / formato de super-bloque `IQ4_XS` (4.25 bpw, implementación limpia propia en Rust/C11/CUDA) | Cuantización no-lineal SOTA `IQ4_XS` (Fase 3), kernels SIMD AVX-512 y CUDA `sm_89` |
| `Colibri` | https://github.com/JustVugg/colibri | **Apache-2.0** | Inspiración arquitectónica directa | Paginación 3 niveles (VRAM / RAM / NVMe `mmap`), layout Int4 cache-friendly, core C minimalista que inspiró el `WeightPager` |
| `MOHAWK` (arXiv:2408.10189, goombalab/MOHAWK) | https://github.com/goombalab/MOHAWK | **Apache-2.0** | Receta de destilación adoptada | Destilación progresiva en 3 etapas (*Matrix → Hidden State → End-to-End KL*) para Mamba-2 |
| `MambaInLlama` | https://github.com/jxiw/MambaInLlama | **Apache-2.0** | Receta de transferencia aplicada | Mapeo `(Q,K,V) → (C,B,X)` y destilación híbrida (Fase 3) |
| `state-spaces/mamba` | https://github.com/state-spaces/mamba | **Apache-2.0 / BSD-like** *(sin endorsement)* | Referencia matemática | Especificación Mamba-1/Mamba-2 (S6/SSD) y pesos preentrenados de validación |
| `tokenizers` | https://github.com/huggingface/tokenizers | **Apache-2.0** | Dependencia declarada en `Cargo.toml` | Tokenización BPE usada por la CLI y el harness de evaluación |
| `memmap2` | https://github.com/RazrFalcon/memmap2-rs | **MIT / Apache-2.0** | Dependencia declarada en `Cargo.toml` | `mmap` zero-copy del contenedor `.bssm` |
| `cc-rs` | https://github.com/rust-lang/cc-rs | **MIT / Apache-2.0** | Dependencia de construcción (`build.rs`) | Compilación de los kernels C11/CUDA |
| `crc32fast` | https://github.com/srijs/rust-crc32fast | **MIT / Apache-2.0** | Dependencia declarada en `Cargo.toml` | Verificación de integridad CRC32 del header y tensores `.bssm` |
| `anyhow`, `clap`, `serde`, `serde_json`, `thiserror`, `tracing` | crates.io | **MIT / Apache-2.0** | Dependencias declaradas en `Cargo.toml` | Errores, CLI, (de)serialización y trazado de la aplicación |
| `tempfile` | https://github.com/Stebalien/tempfile | **MIT / Apache-2.0** | Dev-dependency (`[dev-dependencies]`) | Archivos temporales para el suite de pruebas |
