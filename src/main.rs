use anyhow::Result;
use bgustssm::{BssmFile, SsmStateArena};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "bgustssm",
    version,
    about = "Minimalist C11 + Rust Mamba-2 / Hybrid SSM / Reversible inference engine"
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
    }
    Ok(())
}
