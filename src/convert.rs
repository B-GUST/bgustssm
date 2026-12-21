//! Pure Rust converter from Hugging Face `.safetensors` directories to `.bssm` v1.
//!
//! Zero Python dependencies: maps `.safetensors` files via `memmap2`, decodes
//! `F32` / `F16` / `BF16` tensors cleanly to little-endian `F32`, normalizes
//! `conv1d` 3D weights `[d_inner, 1, d_conv]` → `[d_inner, d_conv]`, and writes
//! a 4096-byte page-aligned `.bssm` v1 file.

use crate::format::{
    write_bssm_file, DType, ModelArch, ModelConfig, TensorInput, FLAG_REVERSIBLE_COUPLING,
    FLAG_TIED_EMBEDDINGS,
};
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde_json::Value;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Convert IEEE-754 binary16 (half precision) bits to `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Convert bfloat16 bits to `f32` (exact shift left by 16 bits).
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_tensor_to_f32_le(dtype: StDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        StDtype::F32 => Ok(raw.to_vec()),
        StDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("F16 tensor byte length {} is not even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for chunk in raw.chunks_exact(2) {
                let f = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        StDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("BF16 tensor byte length {} is not even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for chunk in raw.chunks_exact(2) {
                let f = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("unsupported safetensors dtype {:?} for F32 .bssm export", other),
    }
}

fn normalize_shape(name: &str, shape: &[usize]) -> Vec<u64> {
    // Hugging Face Mamba stores depthwise conv1d weights as [d_inner, 1, d_conv];
    // squeeze the middle singleton axis to match our C11 kernel [d_inner, d_conv].
    if name.ends_with(".conv1d.weight") && shape.len() == 3 && shape[1] == 1 {
        return vec![shape[0] as u64, shape[2] as u64];
    }
    shape.iter().map(|&d| d as u64).collect()
}

fn parse_hf_config(hf_dir: &Path, arch: ModelArch) -> Result<ModelConfig> {
    let cfg_path = hf_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let v: Value = serde_json::from_str(&raw)?;

    let u32_of = |keys: &[&str], default: Option<u32>| -> Result<u32> {
        for &k in keys {
            if let Some(n) = v.get(k).and_then(|x| x.as_u64()) {
                return Ok(n as u32);
            }
        }
        default.ok_or_else(|| anyhow!("missing config key (tried {:?})", keys))
    };

    let d_model = u32_of(&["d_model", "hidden_size"], None)?;
    let n_layers = u32_of(&["n_layer", "num_hidden_layers"], None)?;
    let d_state = u32_of(&["state_size", "d_state"], Some(16))?;
    let d_conv = u32_of(&["conv_kernel", "d_conv"], Some(4))?;
    let expand = u32_of(&["expand"], Some(2))?;
    let n_heads = u32_of(&["num_heads", "n_heads"], Some(1))?;
    let vocab_size = u32_of(&["vocab_size"], None)?;

    let mut flags = 0u32;
    if arch == ModelArch::ReversibleMamba2 {
        flags |= FLAG_REVERSIBLE_COUPLING;
    }
    if v.get("tie_word_embeddings")
        .and_then(|x| x.as_bool())
        .unwrap_or(true)
    {
        flags |= FLAG_TIED_EMBEDDINGS;
    }

    let cfg = ModelConfig {
        arch,
        quant: DType::F32,
        n_layers,
        d_model,
        d_state,
        d_conv,
        expand,
        n_heads,
        vocab_size,
        flags,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn collect_safetensors_files(hf_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(hf_dir)
        .with_context(|| format!("failed to read directory {}", hf_dir.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        bail!("no .safetensors files found in {}", hf_dir.display());
    }
    Ok(files)
}

struct OwnedTensor {
    name: String,
    shape: Vec<u64>,
    data: Vec<u8>,
}

/// Convert a Hugging Face model directory (`config.json` + `*.safetensors`)
/// directly into a 4096-byte page-aligned `.bssm` v1 file in pure Rust.
pub fn convert_hf_dir_to_bssm(
    hf_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    arch: ModelArch,
) -> Result<ModelConfig> {
    let hf_dir = hf_dir.as_ref();
    let cfg = parse_hf_config(hf_dir, arch)?;
    let st_files = collect_safetensors_files(hf_dir)?;

    let mut owned = Vec::new();
    for st_path in st_files {
        let file = File::open(&st_path)?;
        // SAFETY: Read-only mapping validated by SafeTensors::deserialize.
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("invalid safetensors file {}", st_path.display()))?;

        for (name, view) in st.tensors() {
            if name.len() > 63 {
                bail!("tensor name '{}' exceeds 63-byte .bssm limit", name);
            }
            let shape = normalize_shape(&name, view.shape());
            let data = decode_tensor_to_f32_le(view.dtype(), view.data())?;
            owned.push(OwnedTensor { name, shape, data });
        }
    }

    let inputs: Vec<TensorInput<'_>> = owned
        .iter()
        .map(|t| TensorInput {
            name: &t.name,
            dtype: DType::F32,
            shape: &t.shape,
            data: &t.data,
        })
        .collect();

    write_bssm_file(out_path, &cfg, &inputs)?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::BssmFile;
    use safetensors::tensor::TensorView;
    use tempfile::TempDir;

    #[test]
    fn f16_and_bf16_decoders_are_exact_for_standard_values() {
        // 1.0 in f16 = 0x3C00, -2.5 in f16 = 0xC100, 0.0 = 0x0000
        assert!((f16_bits_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_bits_to_f32(0xC100) - (-2.5)).abs() < 1e-6);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);

        // 1.0 in bf16 = 0x3F80, -3.5 in bf16 = 0xC060
        assert!((bf16_bits_to_f32(0x3F80) - 1.0).abs() < 1e-6);
        assert!((bf16_bits_to_f32(0xC060) - (-3.5)).abs() < 1e-6);
    }

    #[test]
    fn converts_hf_safetensors_dir_to_bssm_pure_rust() {
        let dir = TempDir::new().unwrap();
        let cfg_json = serde_json::json!({
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "state_size": 4,
            "conv_kernel": 4,
            "expand": 2,
            "vocab_size": 16,
            "tie_word_embeddings": true
        });
        std::fs::write(dir.path().join("config.json"), cfg_json.to_string()).unwrap();

        // Write a real safetensors file with one BF16 norm tensor and one 3D conv1d tensor
        let norm_bf16: Vec<u8> = [0x3F80u16; 8]
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let conv_f32: Vec<u8> = (0..64)
            .flat_map(|i| (i as f32 * 0.01).to_le_bytes())
            .collect();

        let tensors = vec![
            (
                "backbone.norm_f.weight",
                TensorView::new(StDtype::BF16, vec![8], &norm_bf16).unwrap(),
            ),
            (
                "backbone.layers.0.mixer.conv1d.weight",
                TensorView::new(StDtype::F32, vec![16, 1, 4], &conv_f32).unwrap(),
            ),
        ];
        let st_bytes = safetensors::serialize(tensors, &None).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), st_bytes).unwrap();

        let out_bssm = dir.path().join("model.bssm");
        let cfg = convert_hf_dir_to_bssm(dir.path(), &out_bssm, ModelArch::Mamba2).unwrap();
        assert_eq!(cfg.d_model, 8);
        assert_eq!(cfg.n_layers, 1);

        let loaded = BssmFile::open(&out_bssm, true).unwrap();
        // BF16 decoded to 1.0f32
        assert_eq!(loaded.tensor_f32_slice("backbone.norm_f.weight").unwrap(), &[1.0f32; 8]);
        // 3D conv1d [16, 1, 4] normalized to 2D [16, 4]
        assert_eq!(
            loaded
                .tensor_info("backbone.layers.0.mixer.conv1d.weight")
                .unwrap()
                .shape,
            vec![16, 4]
        );
    }
}
