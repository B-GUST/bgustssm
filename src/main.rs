use anyhow::{anyhow, Result};
use bgustssm::{
    build_matrix_report, compare_reports, convert_hf_dir_to_bssm, persist_eval_report,
    persist_perplexity_report, quantize_bssm_file_with_imatrix, run_eval_suite, run_perplexity,
    run_suite, simd_backend_name, BssmFile, DType, EngineSource, EvalReport, EvalStepper,
    EvalSuite, LlamaServerSource, MambaModel, MatrixSpec, MatrixTarget, ModelArch, PagerConfig,
    PerplexityConfig, RubricMode, Sampler, SamplingParams, SsmStateArena, SurrealSinkConfig,
    WeightPager,
};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ArchArg {
    Mamba1,
    Mamba2,
    ReversibleMamba2,
    HybridMamba2,
}

impl From<ArchArg> for ModelArch {
    fn from(value: ArchArg) -> Self {
        match value {
            ArchArg::Mamba1 => ModelArch::Mamba1,
            ArchArg::Mamba2 => ModelArch::Mamba2,
            ArchArg::ReversibleMamba2 => ModelArch::ReversibleMamba2,
            ArchArg::HybridMamba2 => ModelArch::HybridMamba2,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceArg {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QuantArg {
    Q8_0,
    Q4_0,
    Iq4Xs,
}

impl From<QuantArg> for DType {
    fn from(value: QuantArg) -> Self {
        match value {
            QuantArg::Q8_0 => DType::Q8_0,
            QuantArg::Q4_0 => DType::Q4_0,
            QuantArg::Iq4Xs => DType::Iq4Xs,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "bgustssm",
    version,
    about = "100% Rust + C11/SIMD Mamba-2 / Hybrid SSM / Reversible inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inspect a `.bssm` weight container, verify checksums, and report O(1) arena memory.
    Inspect {
        /// Path to the `.bssm` file.
        model: PathBuf,
        /// Verify every tensor's CRC32 checksum.
        #[arg(long, default_value_t = true)]
        verify_crc: bool,
    },
    /// Convert a Hugging Face directory (`config.json` + `*.safetensors`) into `.bssm` v1 in pure Rust.
    Convert {
        /// Directory containing `config.json` and `*.safetensors`.
        #[arg(long)]
        hf_dir: PathBuf,
        /// Output `.bssm` file path.
        #[arg(long)]
        out: PathBuf,
        /// Target SSM architecture tag.
        #[arg(long, value_enum, default_value_t = ArchArg::Mamba2)]
        arch: ArchArg,
    },
    /// Quantize an F32 (or Q8_0) `.bssm` model to mixed-precision `Q8_0`, `Q4_0`, or `IQ4_XS` (4.25 bpw).
    Quantize {
        /// Input F32 or Q8_0 `.bssm` file.
        #[arg(long)]
        input: PathBuf,
        /// Output quantized `.bssm` file.
        #[arg(long)]
        output: PathBuf,
        /// Target quantization format.
        #[arg(long, value_enum, default_value_t = QuantArg::Q4_0)]
        quant: QuantArg,
        /// Optional calibration text corpus for `IQ4_XS` importance-matrix (`imatrix`) weighting.
        #[arg(long)]
        imatrix_corpus: Option<PathBuf>,
        /// Path to `tokenizer.json` (required when `--imatrix-corpus` is set).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Maximum calibration tokens to pass through the model for `imatrix` collection.
        #[arg(long, default_value_t = 256)]
        imatrix_tokens: usize,
    },
    /// Benchmark throughput (`tok/s`) and verify constant O(1) state arena across N steps.
    Bench {
        /// Path to the `.bssm` file.
        #[arg(long)]
        model: PathBuf,
        /// Number of sequential autoregressive steps to run.
        #[arg(long, default_value_t = 256)]
        steps: usize,
        /// Execution backend (`cpu` SIMD or `cuda` GPU Mega-Kernel).
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// Optional strict VRAM budget in MiB (enables 3-tier `WeightPager` on `--device cuda`).
        #[arg(long)]
        vram_mib: Option<usize>,
        /// Host pinned RAM budget in MiB when `--vram-mib` is set.
        #[arg(long, default_value_t = 2048)]
        ram_mib: usize,
        /// Optional heterogeneous split layer count (`0..=n_layers` on RTX CUDA, remainder in-place on multi-core CPU AVX-512 via `cudaHostAllocMapped`).
        #[arg(long)]
        gpu_layers: Option<usize>,
    },
    /// Benchmark Colibri-style 3-tier paging (VRAM <-> Pinned RAM <-> NVMe mmap) under strict budgets.
    PagerBench {
        /// Path to the `.bssm` file.
        #[arg(long)]
        model: PathBuf,
        /// Hard VRAM budget in MiB (can be smaller than the model to exercise LRU eviction).
        #[arg(long, default_value_t = 32)]
        vram_mib: usize,
        /// Hard host pinned RAM budget in MiB.
        #[arg(long, default_value_t = 128)]
        ram_mib: usize,
        /// Number of full sequential passes over all layers.
        #[arg(long, default_value_t = 3)]
        passes: usize,
    },
    /// Run autoregressive token generation with constant O(1) SSM state memory.
    Generate {
        /// Path to the `.bssm` file.
        #[arg(long)]
        model: PathBuf,
        /// Path to Hugging Face `tokenizer.json`.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Input prompt text.
        #[arg(long)]
        prompt: String,
        /// Maximum number of new tokens to generate.
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Sampling temperature (`0.0` = deterministic greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Nucleus sampling top-p threshold.
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// PRNG seed for reproducible sampling.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Execution backend (`cpu` SIMD or `cuda` GPU Mega-Kernel).
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// Optional strict VRAM budget in MiB (enables 3-tier `WeightPager` on `--device cuda`).
        #[arg(long)]
        vram_mib: Option<usize>,
        /// Host pinned RAM budget in MiB when `--vram-mib` is set.
        #[arg(long, default_value_t = 2048)]
        ram_mib: usize,
        /// Optional heterogeneous split GPU layer count (`0..=n_layers` on CUDA, remainder in-place on multi-core CPU AVX-512).
        #[arg(long)]
        gpu_layers: Option<usize>,
        /// Print only the newly generated completion text (without echoing the input prompt).
        #[arg(long, default_value_t = false)]
        only_response: bool,
        /// Repetition penalty applied over the recent token window (`1.0` = disabled, e.g. `1.15`).
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
    },
    /// Run a declarative Promptfoo-inspired evaluation & benchmark suite against a `.bssm` model.
    Eval {
        /// Path to the JSON evaluation suite (see `evals/default_suite.json`).
        #[arg(long)]
        suite: PathBuf,
        /// Path to the `.bssm` model file.
        #[arg(long)]
        model: PathBuf,
        /// Path to Hugging Face `tokenizer.json`.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Execution backend (`cpu` SIMD or `cuda` GPU Mega-Kernel).
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// Optional strict VRAM budget in MiB (enables 3-tier `WeightPager` on `--device cuda`).
        #[arg(long)]
        vram_mib: Option<usize>,
        /// Host pinned RAM budget in MiB when `--vram-mib` is set.
        #[arg(long, default_value_t = 2048)]
        ram_mib: usize,
        /// Optional output path to write the full JSON evaluation report.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional baseline report JSON to compute score/throughput/regression deltas.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// CI gate: exit with non-zero status if `pass_rate < min_pass_rate` (0.0..=1.0).
        #[arg(long, default_value_t = 0.0)]
        min_pass_rate: f64,
        /// Optional SurrealDB HTTP endpoint (e.g. `http://127.0.0.1:8000`); when set, the
        /// evaluation report is persisted into the `mlops_evals` table.
        #[arg(long)]
        surrealdb_url: Option<String>,
        /// Experiment name stored alongside the persisted SurrealDB eval record.
        #[arg(long, default_value = "bgust_ssm_eval")]
        experiment: String,
        /// Optional run id linking the eval record with `mlops_runs.run_id`.
        #[arg(long)]
        run_id: Option<String>,
        /// Optional matrix specification: evaluate the suite against several
        /// targets (`.bssm` cpu/cuda and/or `llama-server` endpoints) and emit a
        /// comparative JSON + Markdown table.
        #[arg(long)]
        matrix: Option<PathBuf>,
        /// Optional output path for the Markdown comparative table.
        #[arg(long)]
        matrix_out_md: Option<PathBuf>,
    },
    /// Measure native perplexity (mean NLL, PPL, bits/byte) over a plain-text corpus.
    Perplexity {
        /// Path to the `.bssm` model file.
        #[arg(long)]
        model: PathBuf,
        /// Path to Hugging Face `tokenizer.json`.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Path to the plain-text corpus (e.g. WikiText-2).
        #[arg(long)]
        corpus: PathBuf,
        /// Sliding-window context length in tokens.
        #[arg(long, default_value_t = 512)]
        context_len: usize,
        /// Sliding-window stride in tokens.
        #[arg(long, default_value_t = 256)]
        stride: usize,
        /// Optional cap on how many corpus tokens are evaluated.
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Execution backend (`cpu` SIMD or `cuda` GPU Mega-Kernel).
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// Optional strict VRAM budget in MiB (enables 3-tier `WeightPager` on `--device cuda`).
        #[arg(long)]
        vram_mib: Option<usize>,
        /// Host pinned RAM budget in MiB when `--vram-mib` is set.
        #[arg(long, default_value_t = 2048)]
        ram_mib: usize,
        /// Optional output path to write the full JSON perplexity report.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional SurrealDB HTTP endpoint (e.g. `http://127.0.0.1:8000`); when set, the
        /// perplexity report is persisted into the `mlops_perplexity` table.
        #[arg(long)]
        surrealdb_url: Option<String>,
        /// Experiment name stored alongside the persisted SurrealDB perplexity record.
        #[arg(long, default_value = "bgust_ssm_ppl")]
        experiment: String,
        /// Optional run id linking the perplexity record with `mlops_runs.run_id`.
        #[arg(long)]
        run_id: Option<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { model, verify_crc } => {
            let file = BssmFile::open(&model, verify_crc)?;
            let arena = SsmStateArena::from_config(&file.config)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "path": model,
                    "simd_backend": simd_backend_name(),
                    "config": file.config,
                    "data_offset": file.data_offset,
                    "tensor_count": file.tensors().len(),
                    "o1_state_arena_bytes": arena.memory_bytes(),
                    "o1_state_arena_mib": (arena.memory_bytes() as f64) / (1024.0 * 1024.0),
                    "tensors": file.tensors(),
                }))?
            );
        }
        Command::Convert { hf_dir, out, arch } => {
            let t0 = Instant::now();
            let cfg = convert_hf_dir_to_bssm(&hf_dir, &out, arch.into())?;
            println!(
                "Converted {} -> {} in {:.2}s (arch={:?}, layers={}, d_model={}, d_state={})",
                hf_dir.display(),
                out.display(),
                t0.elapsed().as_secs_f64(),
                cfg.arch,
                cfg.n_layers,
                cfg.d_model,
                cfg.d_state
            );
        }
        Command::Quantize {
            input,
            output,
            quant,
            imatrix_corpus,
            tokenizer,
            imatrix_tokens,
        } => {
            let t0 = Instant::now();
            let imatrix = if let Some(corpus_path) = imatrix_corpus {
                let tok_path = tokenizer.ok_or_else(|| {
                    anyhow!("--tokenizer is required when --imatrix-corpus is provided")
                })?;
                let tok = Tokenizer::from_file(&tok_path)
                    .map_err(|e| anyhow!("failed to load tokenizer: {e}"))?;
                let text = std::fs::read_to_string(&corpus_path)?;
                let enc = tok
                    .encode(text, false)
                    .map_err(|e| anyhow!("failed to tokenize imatrix corpus: {e}"))?;
                let ids: Vec<u32> = enc
                    .get_ids()
                    .iter()
                    .copied()
                    .take(imatrix_tokens.max(1))
                    .collect();
                let cal_file = BssmFile::open(&input, false)?;
                let mut cal_model = MambaModel::from_bssm(cal_file)?;
                Some(cal_model.collect_imatrix(&ids)?)
            } else {
                None
            };
            let report =
                quantize_bssm_file_with_imatrix(&input, &output, quant.into(), imatrix.as_ref())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "elapsed_secs": t0.elapsed().as_secs_f64(),
                    "imatrix_calibrated": imatrix.is_some(),
                    "report": report,
                }))?
            );
        }
        Command::Bench {
            model,
            steps,
            device,
            vram_mib,
            ram_mib,
            gpu_layers,
        } => {
            let file = BssmFile::open(&model, false)?;
            let mut sampler = Sampler::new(42, SamplingParams::default());
            let mut tok = 1u32 % file.config.vocab_size;

            match device {
                DeviceArg::Cpu => {
                    let _ = (vram_mib, ram_mib, gpu_layers);
                    let mut engine = MambaModel::from_bssm(file)?;
                    let arena_before = engine.arena().memory_bytes();
                    let t0 = Instant::now();
                    for _ in 0..steps {
                        let logits = engine.forward_token(tok)?;
                        tok = sampler.sample(logits)?;
                    }
                    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                    let arena_after = engine.arena().memory_bytes();
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "backend": format!("cpu/{}", simd_backend_name()),
                            "arch": engine.config().arch,
                            "quant": engine.config().quant,
                            "steps": steps,
                            "elapsed_secs": elapsed,
                            "tokens_per_sec": steps as f64 / elapsed,
                            "o1_state_arena_bytes_before": arena_before,
                            "o1_state_arena_bytes_after": arena_after,
                            "state_memory_constant": arena_before == arena_after,
                        }))?
                    );
                }
                DeviceArg::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        let info = bgustssm::cuda_device_info()?;
                        if let Some(gl) = gpu_layers {
                            let mut engine =
                                bgustssm::HeterogeneousSplitModel::from_bssm_split(file, gl)?;
                            let arena_before =
                                engine.vram_arena_bytes() + engine.cpu_arena_bytes();
                            let _ = engine.forward_token(tok)?;
                            engine.reset()?;
                            let t0 = Instant::now();
                            for _ in 0..steps {
                                let logits = engine.forward_token(tok)?;
                                tok = sampler.sample(logits)?;
                            }
                            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                            let arena_after =
                                engine.vram_arena_bytes() + engine.cpu_arena_bytes();
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "backend": format!(
                                        "heterogeneous-split/{} (sm_{}{}) + cpu/{}",
                                        info.name,
                                        info.compute_capability.0,
                                        info.compute_capability.1,
                                        simd_backend_name()
                                    ),
                                    "arch": engine.config().arch,
                                    "quant": engine.config().quant,
                                    "gpu_layers": engine.gpu_layers(),
                                    "cpu_layers": engine.cpu_layers(),
                                    "vram_weights_bytes": engine.vram_weights_bytes(),
                                    "mapped_bridge_bytes": engine.mapped_bridge_bytes(),
                                    "steps": steps,
                                    "elapsed_secs": elapsed,
                                    "tokens_per_sec": steps as f64 / elapsed,
                                    "o1_state_arena_bytes_before": arena_before,
                                    "o1_state_arena_bytes_after": arena_after,
                                    "state_memory_constant": arena_before == arena_after,
                                }))?
                            );
                        } else if let Some(v_mib) = vram_mib {
                            let mut engine = bgustssm::CudaPagedMambaModel::from_bssm_paged(
                                &file,
                                PagerConfig {
                                    vram_budget_bytes: v_mib * 1024 * 1024,
                                    ram_budget_bytes: ram_mib * 1024 * 1024,
                                    prefetch_depth: 1,
                                },
                            )?;
                            let arena_before = engine.vram_arena_bytes();
                            let _ = engine.forward_token(tok)?;
                            engine.reset()?;
                            let t0 = Instant::now();
                            for _ in 0..steps {
                                let logits = engine.forward_token(tok)?;
                                tok = sampler.sample(logits)?;
                            }
                            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                            let arena_after = engine.vram_arena_bytes();
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "backend": format!("cuda-paged/{} (sm_{}{})", info.name, info.compute_capability.0, info.compute_capability.1),
                                    "arch": engine.config().arch,
                                    "quant": engine.config().quant,
                                    "steps": steps,
                                    "elapsed_secs": elapsed,
                                    "tokens_per_sec": steps as f64 / elapsed,
                                    "pager_stats": engine.pager_stats(),
                                    "o1_state_arena_bytes_before": arena_before,
                                    "o1_state_arena_bytes_after": arena_after,
                                    "state_memory_constant": arena_before == arena_after,
                                }))?
                            );
                        } else {
                            let mut engine = bgustssm::CudaMambaModel::from_bssm(&file)?;
                            let arena_before = engine.vram_arena_bytes();
                            let _ = engine.forward_token(tok)?;
                            engine.reset()?;
                            let t0 = Instant::now();
                            for _ in 0..steps {
                                let logits = engine.forward_token(tok)?;
                                tok = sampler.sample(logits)?;
                            }
                            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                            let arena_after = engine.vram_arena_bytes();
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "backend": format!("cuda/{} (sm_{}{})", info.name, info.compute_capability.0, info.compute_capability.1),
                                    "arch": engine.config().arch,
                                    "quant": engine.config().quant,
                                    "steps": steps,
                                    "elapsed_secs": elapsed,
                                    "tokens_per_sec": steps as f64 / elapsed,
                                    "vram_weights_bytes": engine.vram_weights_bytes(),
                                    "o1_state_arena_bytes_before": arena_before,
                                    "o1_state_arena_bytes_after": arena_after,
                                    "state_memory_constant": arena_before == arena_after,
                                }))?
                            );
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (vram_mib, ram_mib);
                        return Err(anyhow!(
                            "bgustssm was built without CUDA support; rebuild with `--features cuda`"
                        ));
                    }
                }
            }
        }
        Command::PagerBench {
            model,
            vram_mib,
            ram_mib,
            passes,
        } => {
            let file = BssmFile::open(&model, false)?;
            let total_weight_bytes: u64 = file.tensors().iter().map(|t| t.byte_len).sum();
            let mut pager = WeightPager::new(
                &file,
                PagerConfig {
                    vram_budget_bytes: vram_mib * 1024 * 1024,
                    ram_budget_bytes: ram_mib * 1024 * 1024,
                    prefetch_depth: 1,
                },
            )?;
            let n_layers = file.config.n_layers as usize;
            let t0 = Instant::now();
            let mut tensors_fetched = 0usize;
            for _ in 0..passes {
                for l in 0..n_layers {
                    tensors_fetched += pager.prefetch_layer(l)?;
                }
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
            let stats = pager.stats().clone();
            let h2d_gb_s = (stats.h2d_bytes_transferred as f64) / (1024.0 * 1024.0 * 1024.0) / elapsed;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "model": model,
                    "cuda_enabled": cfg!(feature = "cuda"),
                    "total_model_bytes": total_weight_bytes,
                    "n_layers": n_layers,
                    "passes": passes,
                    "tensors_fetched": tensors_fetched,
                    "elapsed_secs": elapsed,
                    "effective_h2d_gb_per_sec": h2d_gb_s,
                    "stats": stats,
                }))?
            );
        }
        Command::Generate {
            model,
            tokenizer,
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            device,
            vram_mib,
            ram_mib,
            gpu_layers,
            only_response,
            repeat_penalty,
        } => {
            let tok = Tokenizer::from_file(&tokenizer)
                .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tokenizer.display()))?;
            let encoding = tok
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow!("tokenizer encode error: {e}"))?;
            let prompt_ids = encoding.get_ids();
            if prompt_ids.is_empty() {
                return Err(anyhow!("prompt encoded to 0 tokens"));
            }
            let eos_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"]
                .iter()
                .filter_map(|s| tok.token_to_id(s))
                .collect();

            let file = BssmFile::open(&model, false)?;
            let mut sampler = Sampler::new(seed, SamplingParams { temperature, top_p });
            let t0 = Instant::now();
            let (backend_label, arena_bytes, generated) = match device {
                DeviceArg::Cpu => {
                    let _ = (vram_mib, ram_mib, gpu_layers);
                    let mut engine = MambaModel::from_bssm(file)?;
                    let gen = run_generation(
                        prompt_ids,
                        max_tokens,
                        &mut sampler,
                        &mut engine,
                        &eos_ids,
                        repeat_penalty,
                    )?;
                    (
                        format!("cpu/{}", simd_backend_name()),
                        engine.arena().memory_bytes(),
                        gen,
                    )
                }
                DeviceArg::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        let info = bgustssm::cuda_device_info()?;
                        if let Some(gl) = gpu_layers {
                            let mut engine =
                                bgustssm::HeterogeneousSplitModel::from_bssm_split(file, gl)?;
                            let gen = run_generation(
                                prompt_ids,
                                max_tokens,
                                &mut sampler,
                                &mut engine,
                                &eos_ids,
                                repeat_penalty,
                            )?;
                            (
                                format!(
                                    "split({}g/{}c)/{}+cpu/{}",
                                    engine.gpu_layers(),
                                    engine.cpu_layers(),
                                    info.name,
                                    simd_backend_name()
                                ),
                                engine.vram_arena_bytes() + engine.cpu_arena_bytes(),
                                gen,
                            )
                        } else if let Some(v_mib) = vram_mib {
                            let mut engine = bgustssm::CudaPagedMambaModel::from_bssm_paged(
                                &file,
                                PagerConfig {
                                    vram_budget_bytes: v_mib * 1024 * 1024,
                                    ram_budget_bytes: ram_mib * 1024 * 1024,
                                    prefetch_depth: 1,
                                },
                            )?;
                            let gen = run_generation(
                                prompt_ids,
                                max_tokens,
                                &mut sampler,
                                &mut engine,
                                &eos_ids,
                                repeat_penalty,
                            )?;
                            (
                                format!("cuda-paged/{}", info.name),
                                engine.vram_arena_bytes(),
                                gen,
                            )
                        } else {
                            let mut engine = bgustssm::CudaMambaModel::from_bssm(&file)?;
                            let gen = run_generation(
                                prompt_ids,
                                max_tokens,
                                &mut sampler,
                                &mut engine,
                                &eos_ids,
                                repeat_penalty,
                            )?;
                            (
                                format!("cuda/{}", info.name),
                                engine.vram_arena_bytes(),
                                gen,
                            )
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (vram_mib, ram_mib, gpu_layers);
                        return Err(anyhow!(
                            "bgustssm was built without CUDA support; rebuild with `--features cuda`"
                        ));
                    }
                }
            };
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);

            let decoded = tok
                .decode(&generated, true)
                .map_err(|e| anyhow!("tokenizer decode error: {e}"))?;
            if only_response {
                println!("{decoded}");
            } else {
                println!("{prompt}{decoded}");
            }
            eprintln!(
                "[bgustssm/{backend_label}] prefill={} tok, gen={} tok, {:.2} tok/s, O(1) arena={} B",
                prompt_ids.len(),
                generated.len(),
                (prompt_ids.len() + generated.len()) as f64 / elapsed,
                arena_bytes
            );
        }
        Command::Eval {
            suite,
            model,
            tokenizer,
            device,
            vram_mib,
            ram_mib,
            out,
            compare,
            min_pass_rate,
            surrealdb_url,
            experiment,
            run_id,
            matrix,
            matrix_out_md,
        } => {
            if let Some(matrix_path) = &matrix {
                return run_matrix(
                    matrix_path,
                    &suite,
                    &out,
                    &matrix_out_md,
                    device,
                    vram_mib,
                    ram_mib,
                );
            }
            let eval_suite = EvalSuite::from_file(&suite)?;
            let file = BssmFile::open(&model, false)?;
            let tok = Tokenizer::from_file(&tokenizer)
                .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tokenizer.display()))?;

            let report = match device {
                DeviceArg::Cpu => {
                    let mut engine = MambaModel::from_bssm(file)?;
                    let backend = format!("cpu/{}", simd_backend_name());
                    run_eval_suite(&eval_suite, &model, &backend, &tok, &mut engine)?
                }
                DeviceArg::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        let info = bgustssm::cuda_device_info()?;
                        if let Some(v_mib) = vram_mib {
                            let mut engine = bgustssm::CudaPagedMambaModel::from_bssm_paged(
                                &file,
                                PagerConfig {
                                    vram_budget_bytes: v_mib * 1024 * 1024,
                                    ram_budget_bytes: ram_mib * 1024 * 1024,
                                    prefetch_depth: 1,
                                },
                            )?;
                            let backend = format!("cuda-paged/{} ({v_mib}MiB)", info.name);
                            run_eval_suite(&eval_suite, &model, &backend, &tok, &mut engine)?
                        } else {
                            let mut engine = bgustssm::CudaMambaModel::from_bssm(&file)?;
                            let backend = format!("cuda/{}", info.name);
                            run_eval_suite(&eval_suite, &model, &backend, &tok, &mut engine)?
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (vram_mib, ram_mib);
                        return Err(anyhow!(
                            "bgustssm was built without CUDA support; rebuild with `--features cuda`"
                        ));
                    }
                }
            };

            if let Some(out_path) = &out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
            }

            let comparison = if let Some(base_path) = &compare {
                let raw = std::fs::read_to_string(base_path)?;
                let baseline: EvalReport = serde_json::from_str(&raw)?;
                Some(compare_reports(&baseline, &report))
            } else {
                None
            };

            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "report": report,
                    "comparison": comparison,
                }))?
            );

            if let Some(surreal_url) = surrealdb_url.as_deref() {
                let sink = SurrealSinkConfig::from_env(surreal_url)?;
                let eval_id =
                    persist_eval_report(&sink, &report, run_id.as_deref(), experiment.as_str())?;
                eprintln!("[bgustssm] eval report persisted to SurrealDB (eval_id={eval_id})");
            }

            if report.pass_rate + 1e-9 < min_pass_rate {
                return Err(anyhow!(
                    "eval CI gate failed: pass_rate {:.1}% < min_pass_rate {:.1}%",
                    report.pass_rate * 100.0,
                    min_pass_rate * 100.0
                ));
            }
        }
        Command::Perplexity {
            model,
            tokenizer,
            corpus,
            context_len,
            stride,
            max_tokens,
            device,
            vram_mib,
            ram_mib,
            out,
            surrealdb_url,
            experiment,
            run_id,
        } => {
            let tok = Tokenizer::from_file(&tokenizer)
                .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tokenizer.display()))?;
            let file = BssmFile::open(&model, false)?;
            let cfg = PerplexityConfig {
                context_len,
                stride,
                max_tokens,
            };
            let report = match device {
                DeviceArg::Cpu => {
                    let mut engine = MambaModel::from_bssm(file)?;
                    let backend = format!("cpu/{}", simd_backend_name());
                    run_perplexity(&mut engine, &model, &backend, &corpus, &tok, &cfg)?
                }
                DeviceArg::Cuda => {
                    #[cfg(feature = "cuda")]
                    {
                        let info = bgustssm::cuda_device_info()?;
                        if let Some(v_mib) = vram_mib {
                            let mut engine = bgustssm::CudaPagedMambaModel::from_bssm_paged(
                                &file,
                                PagerConfig {
                                    vram_budget_bytes: v_mib * 1024 * 1024,
                                    ram_budget_bytes: ram_mib * 1024 * 1024,
                                    prefetch_depth: 1,
                                },
                            )?;
                            let backend = format!("cuda-paged/{} ({v_mib}MiB)", info.name);
                            run_perplexity(&mut engine, &model, &backend, &corpus, &tok, &cfg)?
                        } else {
                            let mut engine = bgustssm::CudaMambaModel::from_bssm(&file)?;
                            let backend = format!("cuda/{}", info.name);
                            run_perplexity(&mut engine, &model, &backend, &corpus, &tok, &cfg)?
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (vram_mib, ram_mib);
                        return Err(anyhow!(
                            "bgustssm was built without CUDA support; rebuild with `--features cuda`"
                        ));
                    }
                }
            };

            if let Some(out_path) = &out {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
            }

            println!("{}", serde_json::to_string_pretty(&report)?);

            if let Some(surreal_url) = surrealdb_url.as_deref() {
                let sink = SurrealSinkConfig::from_env(surreal_url)?;
                let ppl_id = persist_perplexity_report(
                    &sink,
                    &report,
                    run_id.as_deref(),
                    experiment.as_str(),
                )?;
                eprintln!("[bgustssm] perplexity report persisted to SurrealDB (ppl_id={ppl_id})");
            }
        }
    }
    Ok(())
}

/// Run the comparison matrix over several targets and print the comparative
/// table as JSON, optionally writing the Markdown rendering to disk.
fn run_matrix(
    matrix_path: &std::path::Path,
    suite_path: &std::path::Path,
    out: &Option<PathBuf>,
    out_md: &Option<PathBuf>,
    device: DeviceArg,
    vram_mib: Option<usize>,
    ram_mib: usize,
) -> Result<()> {
    let spec = MatrixSpec::from_file(matrix_path)?;
    let suite = EvalSuite::from_file(suite_path)?;

    let mut reports: Vec<EvalReport> = Vec::with_capacity(spec.targets.len());
    for target in &spec.targets {
        let report = match target {
            MatrixTarget::Bssm {
                model,
                tokenizer,
                device: target_device,
                ..
            } => {
                let file = BssmFile::open(model, false)?;
                let tok = Tokenizer::from_file(tokenizer)
                    .map_err(|e| anyhow!("failed to load tokenizer {}: {e}", tokenizer.display()))?;
                let effective = match target_device.as_deref() {
                    None => device,
                    Some("cpu") => DeviceArg::Cpu,
                    Some("cuda") => DeviceArg::Cuda,
                    Some(other) => {
                        return Err(anyhow!(
                            "matrix target device '{other}' must be 'cpu' or 'cuda'"
                        ))
                    }
                };
                match effective {
                    DeviceArg::Cpu => {
                        let mut engine = MambaModel::from_bssm(file)?;
                        let backend = format!("cpu/{}", simd_backend_name());
                        let mut source = EngineSource::new(&mut engine, &tok, backend);
                        run_suite(&suite, model, &mut source, RubricMode::Deferred)?
                    }
                    DeviceArg::Cuda => {
                        #[cfg(feature = "cuda")]
                        {
                            let info = bgustssm::cuda_device_info()?;
                            if let Some(v_mib) = vram_mib {
                                let mut engine = bgustssm::CudaPagedMambaModel::from_bssm_paged(
                                    &file,
                                    PagerConfig {
                                        vram_budget_bytes: v_mib * 1024 * 1024,
                                        ram_budget_bytes: ram_mib * 1024 * 1024,
                                        prefetch_depth: 1,
                                    },
                                )?;
                                let backend = format!("cuda-paged/{} ({v_mib}MiB)", info.name);
                                let mut source = EngineSource::new(&mut engine, &tok, backend);
                                run_suite(&suite, model, &mut source, RubricMode::Deferred)?
                            } else {
                                let mut engine = bgustssm::CudaMambaModel::from_bssm(&file)?;
                                let backend = format!("cuda/{}", info.name);
                                let mut source = EngineSource::new(&mut engine, &tok, backend);
                                run_suite(&suite, model, &mut source, RubricMode::Deferred)?
                            }
                        }
                        #[cfg(not(feature = "cuda"))]
                        {
                            let _ = (vram_mib, ram_mib);
                            return Err(anyhow!(
                                "bgustssm was built without CUDA support; rebuild with `--features cuda`"
                            ));
                        }
                    }
                }
            }
            MatrixTarget::LlamaServer { name, .. } => {
                let mut source = LlamaServerSource::from_target(target)?;
                run_suite(&suite, Path::new(name), &mut source, RubricMode::Deferred)?
            }
        };
        reports.push(report);
    }

    let report = build_matrix_report(&spec.name, &suite, &spec.targets, &reports)?;

    if let Some(out_path) = out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    }
    if let Some(md_path) = out_md {
        if let Some(parent) = md_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(md_path, &report.markdown)?;
    }

    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!("[bgustssm] matrix '{}' compared {} targets", spec.name, spec.targets.len());
    Ok(())
}

fn sample_with_repeat_penalty(
    sampler: &mut Sampler,
    logits: &[f32],
    recent: &[u32],
    repeat_penalty: f32,
) -> Result<u32> {
    if (repeat_penalty - 1.0).abs() < 1e-4 || recent.is_empty() {
        return sampler.sample(logits);
    }
    let mut adjusted = logits.to_vec();
    let window_start = recent.len().saturating_sub(64);
    for &tid in &recent[window_start..] {
        if let Some(slot) = adjusted.get_mut(tid as usize) {
            if *slot > 0.0 {
                *slot /= repeat_penalty;
            } else {
                *slot *= repeat_penalty;
            }
        }
    }
    sampler.sample(&adjusted)
}

fn run_generation<E: EvalStepper>(
    prompt_ids: &[u32],
    max_tokens: usize,
    sampler: &mut Sampler,
    engine: &mut E,
    eos_ids: &[u32],
    repeat_penalty: f32,
) -> Result<Vec<u32>> {
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let mut next_tok = 0u32;
    for &id in prompt_ids {
        let logits = engine.step_token(id)?;
        next_tok = sample_with_repeat_penalty(sampler, logits, &history, repeat_penalty)?;
    }
    let mut generated = Vec::with_capacity(max_tokens);
    for _ in 0..max_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        generated.push(next_tok);
        history.push(next_tok);
        let logits = engine.step_token(next_tok)?;
        next_tok = sample_with_repeat_penalty(sampler, logits, &history, repeat_penalty)?;
    }
    Ok(generated)
}
