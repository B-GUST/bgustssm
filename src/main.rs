use anyhow::{anyhow, Result};
use bgustssm::{
    convert_hf_dir_to_bssm, BssmFile, MambaModel, ModelArch, Sampler, SamplingParams, SsmStateArena,
};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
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

#[derive(Parser, Debug)]
#[command(
    name = "bgustssm",
    version,
    about = "100% Rust + C11 Mamba-2 / Hybrid SSM / Reversible inference engine"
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
        Command::Generate {
            model,
            tokenizer,
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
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

            let file = BssmFile::open(&model, false)?;
            let mut engine = MambaModel::from_bssm(file)?;
            let mut sampler = Sampler::new(seed, SamplingParams { temperature, top_p });

            let t0 = Instant::now();
            let mut next_tok = 0u32;
            for &id in prompt_ids {
                let logits = engine.forward_token(id)?;
                next_tok = sampler.sample(logits)?;
            }

            let mut generated = Vec::with_capacity(max_tokens);
            for _ in 0..max_tokens {
                generated.push(next_tok);
                let logits = engine.forward_token(next_tok)?;
                next_tok = sampler.sample(logits)?;
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);

            let decoded = tok
                .decode(&generated, true)
                .map_err(|e| anyhow!("tokenizer decode error: {e}"))?;
            println!("{prompt}{decoded}");
            eprintln!(
                "[bgustssm] prefill={} tok, gen={} tok, {:.2} tok/s, O(1) arena={} B",
                prompt_ids.len(),
                generated.len(),
                (prompt_ids.len() + generated.len()) as f64 / elapsed,
                engine.arena().memory_bytes()
            );
        }
    }
    Ok(())
}
