//! Binary `.bssm` v1 weight container format with 4096-byte page alignment
//! and zero-copy `mmap` loading.
//!
//! Layout:
//! - `[0..64)`                        Fixed 64-byte little-endian header.
//! - `[64..64 + 128 * tensor_count)`  Tensor directory entries.
//! - Padding with zeros to `data_offset` (multiple of 4096 bytes).
//! - `[data_offset..EOF)` Tensor payloads, each starting on a 4096-byte page boundary.

use crc32fast::Hasher;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use thiserror::Error;

pub const BSSM_MAGIC: [u8; 8] = *b"BSSM\0\0\0\0";
pub const BSSM_VERSION_V1: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const TENSOR_ENTRY_SIZE: usize = 128;
pub const PAGE_ALIGNMENT: usize = 4096;

pub const FLAG_REVERSIBLE_COUPLING: u32 = 1 << 0;
pub const FLAG_TIED_EMBEDDINGS: u32 = 1 << 1;
pub const FLAG_HAS_HYBRID_ATTN: u32 = 1 << 2;
pub const FLAG_HAS_MLP: u32 = 1 << 3;
pub const FLAG_HAS_MOE: u32 = 1 << 4;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("file too small ({actual} bytes, minimum {min})")]
    FileTooSmall { actual: usize, min: usize },
    #[error("invalid BSSM magic bytes")]
    InvalidMagic,
    #[error("unsupported BSSM version {0} (expected {BSSM_VERSION_V1})")]
    UnsupportedVersion(u32),
    #[error("unknown architecture id {0}")]
    UnknownArch(u32),
    #[error("unknown dtype id {0}")]
    UnknownDType(u32),
    #[error("invalid hyperparameter '{field}': {detail}")]
    InvalidHyperparam { field: &'static str, detail: &'static str },
    #[error("header/table CRC32 mismatch (expected 0x{expected:08x}, got 0x{actual:08x})")]
    HeaderCrcMismatch { expected: u32, actual: u32 },
    #[error("tensor '{name}' CRC32 mismatch (expected 0x{expected:08x}, got 0x{actual:08x})")]
    TensorCrcMismatch {
        name: String,
        expected: u32,
        actual: u32,
    },
    #[error("alignment violation at '{context}': offset {offset} is not {PAGE_ALIGNMENT}-byte aligned")]
    MisalignedOffset { context: String, offset: u64 },
    #[error("tensor '{name}' bounds [{offset}..{end}) exceed file length {file_len}")]
    OutOfBounds {
        name: String,
        offset: u64,
        end: u64,
        file_len: u64,
    },
    #[error("duplicate tensor name '{0}'")]
    DuplicateTensor(String),
    #[error("invalid tensor name: {0}")]
    InvalidTensorName(String),
    #[error("invalid tensor shape for '{name}': {detail}")]
    InvalidShape { name: String, detail: &'static str },
    #[error("stream writer tensor capacity exceeded (max {max})")]
    TensorCapacityExceeded { max: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ModelArch {
    Mamba1 = 1,
    Mamba2 = 2,
    ReversibleMamba2 = 3,
    HybridMamba2 = 4,
}

impl ModelArch {
    pub fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            1 => Ok(Self::Mamba1),
            2 => Ok(Self::Mamba2),
            3 => Ok(Self::ReversibleMamba2),
            4 => Ok(Self::HybridMamba2),
            other => Err(FormatError::UnknownArch(other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
    Iq4Xs = 4,
}

impl DType {
    pub fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q8_0),
            3 => Ok(Self::Q4_0),
            4 => Ok(Self::Iq4Xs),
            other => Err(FormatError::UnknownDType(other)),
        }
    }

    /// Exact byte length for `num_elements` of this dtype (block size = 32 for Q8_0/Q4_0).
    pub fn expected_byte_len(self, num_elements: u64) -> Option<u64> {
        match self {
            Self::F32 => num_elements.checked_mul(4),
            Self::F16 => num_elements.checked_mul(2),
            Self::Q8_0 => {
                if !num_elements.is_multiple_of(32) {
                    return None;
                }
                (num_elements / 32).checked_mul(34) // 2B f16 scale + 32B int8
            }
            Self::Q4_0 => {
                if !num_elements.is_multiple_of(32) {
                    return None;
                }
                (num_elements / 32).checked_mul(18) // 2B f16 scale + 16B packed nibbles
            }
            Self::Iq4Xs => {
                if !num_elements.is_multiple_of(256) {
                    return None;
                }
                (num_elements / 256).checked_mul(136) // super-block of 256 weights
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub quant: DType,
    pub n_layers: u32,
    pub d_model: u32,
    pub d_state: u32,
    pub d_conv: u32,
    pub expand: u32,
    pub n_heads: u32,
    pub vocab_size: u32,
    pub flags: u32,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.n_layers == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "n_layers",
                detail: "must be >= 1",
            });
        }
        if self.d_model == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "d_model",
                detail: "must be >= 1",
            });
        }
        if self.d_state == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "d_state",
                detail: "must be >= 1",
            });
        }
        if self.d_conv < 2 {
            return Err(FormatError::InvalidHyperparam {
                field: "d_conv",
                detail: "must be >= 2 for causal conv1d state",
            });
        }
        if self.expand == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "expand",
                detail: "must be >= 1",
            });
        }
        if self.n_heads == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "n_heads",
                detail: "must be >= 1",
            });
        }
        if self.vocab_size == 0 {
            return Err(FormatError::InvalidHyperparam {
                field: "vocab_size",
                detail: "must be >= 1",
            });
        }
        if self.d_inner().is_none() {
            return Err(FormatError::InvalidHyperparam {
                field: "d_inner",
                detail: "d_model * expand overflows usize",
            });
        }
        Ok(())
    }

    pub fn d_inner(&self) -> Option<usize> {
        (self.d_model as usize).checked_mul(self.expand as usize)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub data_crc32: u32,
}

impl TensorInfo {
    pub fn num_elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
}

/// Zero-copy memory-mapped `.bssm` container.
pub struct BssmFile {
    mmap: Mmap,
    pub config: ModelConfig,
    pub data_offset: u32,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl BssmFile {
    /// Open and validate a `.bssm` file with zero-copy `mmap`.
    /// When `verify_tensor_crc` is true, every tensor's CRC32 is verified.
    pub fn open(path: impl AsRef<Path>, verify_tensor_crc: bool) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        // SAFETY: We treat the mapped bytes as strictly read-only and validate
        // all header offsets, alignments, lengths, and CRC32 checksums before
        // exposing any slice.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap, verify_tensor_crc)
    }

    fn from_mmap(mmap: Mmap, verify_tensor_crc: bool) -> Result<Self, FormatError> {
        if mmap.len() < HEADER_SIZE {
            return Err(FormatError::FileTooSmall {
                actual: mmap.len(),
                min: HEADER_SIZE,
            });
        }

        let (config, tensor_count, data_offset, expected_crc) = parse_header(&mmap[..HEADER_SIZE])?;
        config.validate()?;

        if !(data_offset as usize).is_multiple_of(PAGE_ALIGNMENT)
            || (data_offset as usize) < HEADER_SIZE
        {
            return Err(FormatError::MisalignedOffset {
                context: "header.data_offset".to_string(),
                offset: data_offset as u64,
            });
        }

        let table_bytes = (tensor_count as usize)
            .checked_mul(TENSOR_ENTRY_SIZE)
            .ok_or(FormatError::FileTooSmall {
                actual: mmap.len(),
                min: usize::MAX,
            })?;
        let table_end = HEADER_SIZE + table_bytes;
        if table_end > data_offset as usize || (data_offset as usize) > mmap.len() {
            return Err(FormatError::FileTooSmall {
                actual: mmap.len(),
                min: table_end.max(data_offset as usize),
            });
        }

        let actual_crc = compute_header_table_crc(&mmap[..56], &mmap[HEADER_SIZE..table_end]);
        if actual_crc != expected_crc {
            return Err(FormatError::HeaderCrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        let mut index = HashMap::with_capacity(tensor_count as usize);
        let file_len = mmap.len() as u64;

        for i in 0..tensor_count as usize {
            let entry_start = HEADER_SIZE + i * TENSOR_ENTRY_SIZE;
            let info = parse_tensor_entry(&mmap[entry_start..entry_start + TENSOR_ENTRY_SIZE])?;
            validate_tensor_bounds(&info, data_offset as u64, file_len)?;
            if verify_tensor_crc {
                let slice =
                    &mmap[info.byte_offset as usize..(info.byte_offset + info.byte_len) as usize];
                let crc = crc32fast::hash(slice);
                if crc != info.data_crc32 {
                    return Err(FormatError::TensorCrcMismatch {
                        name: info.name,
                        expected: info.data_crc32,
                        actual: crc,
                    });
                }
            }
            if index.insert(info.name.clone(), i).is_some() {
                return Err(FormatError::DuplicateTensor(info.name));
            }
            tensors.push(info);
        }

        Ok(Self {
            mmap,
            config,
            data_offset,
            tensors,
            index,
        })
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Zero-copy raw byte slice for `name`. Guaranteed 4096-byte aligned at start.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensor_info(name)?;
        let start = info.byte_offset as usize;
        let end = start + info.byte_len as usize;
        Some(&self.mmap[start..end])
    }

    /// Zero-copy `&[f32]` view into an `F32` tensor on little-endian targets.
    /// Because every `.bssm` tensor is 4096-byte page-aligned, `align_to`
    /// succeeds without copying.
    #[cfg(target_endian = "little")]
    pub fn tensor_f32_slice(&self, name: &str) -> Option<&[f32]> {
        let info = self.tensor_info(name)?;
        if info.dtype != DType::F32 {
            return None;
        }
        let bytes = self.tensor_bytes(name)?;
        // SAFETY: bytes are read-only mmap memory; align_to verifies 4-byte
        // alignment and exact multiple-of-4 length via prefix/suffix checks.
        let (prefix, floats, suffix) = unsafe { bytes.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() {
            Some(floats)
        } else {
            None
        }
    }

    /// Copy `F32` tensor payload into a `Vec<f32>` (safe endian-independent decode).
    pub fn tensor_f32(&self, name: &str) -> Option<Vec<f32>> {
        let info = self.tensor_info(name)?;
        if info.dtype != DType::F32 {
            return None;
        }
        let bytes = self.tensor_bytes(name)?;
        let out = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Some(out)
    }
}

/// Tensor descriptor passed to [`write_bssm_file`].
pub struct TensorInput<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

pub fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Out-of-core streaming `.bssm` v1 writer (`O(1 tensor)` RAM).
///
/// Reserves the 4096-byte aligned header + directory table at the start of the
/// file, streams each tensor payload directly to disk with page alignment and
/// CRC32 hashing, and writes the finalized directory + header CRC on [`finish`].
pub struct BssmStreamWriter {
    file: BufWriter<File>,
    config: ModelConfig,
    max_tensors: usize,
    data_offset: usize,
    cur_offset: u64,
    entries: Vec<TensorInfo>,
    seen_names: HashSet<String>,
}

impl BssmStreamWriter {
    /// Create a streaming `.bssm` file reserving directory slots for up to `max_tensors`.
    pub fn create(
        path: impl AsRef<Path>,
        config: &ModelConfig,
        max_tensors: usize,
    ) -> Result<Self, FormatError> {
        config.validate()?;
        let table_end = HEADER_SIZE + max_tensors * TENSOR_ENTRY_SIZE;
        let data_offset = align_up(table_end.max(PAGE_ALIGNMENT), PAGE_ALIGNMENT);

        let mut file = BufWriter::with_capacity(256 * 1024, File::create(path)?);
        let zeros = [0u8; PAGE_ALIGNMENT];
        let mut remaining = data_offset;
        while remaining > 0 {
            let chunk = remaining.min(PAGE_ALIGNMENT);
            file.write_all(&zeros[..chunk])?;
            remaining -= chunk;
        }

        Ok(Self {
            file,
            config: config.clone(),
            max_tensors,
            data_offset,
            cur_offset: data_offset as u64,
            entries: Vec::with_capacity(max_tensors),
            seen_names: HashSet::with_capacity(max_tensors),
        })
    }

    /// Stream a single validated, 4096-byte page-aligned tensor payload to disk.
    pub fn write_tensor(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        data: &[u8],
    ) -> Result<(), FormatError> {
        if self.entries.len() >= self.max_tensors {
            return Err(FormatError::TensorCapacityExceeded {
                max: self.max_tensors,
            });
        }
        if name.is_empty() || name.len() > 63 {
            return Err(FormatError::InvalidTensorName(name.to_string()));
        }
        if !self.seen_names.insert(name.to_string()) {
            return Err(FormatError::DuplicateTensor(name.to_string()));
        }
        if shape.is_empty() || shape.len() > 4 || shape.contains(&0) {
            return Err(FormatError::InvalidShape {
                name: name.to_string(),
                detail: "ndim must be 1..=4 with non-zero dimensions",
            });
        }
        let elems = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FormatError::InvalidShape {
                name: name.to_string(),
                detail: "element count overflow",
            })?;
        let expected_len = dtype.expected_byte_len(elems).ok_or_else(|| {
            FormatError::InvalidShape {
                name: name.to_string(),
                detail: "element count incompatible with dtype block size",
            }
        })?;
        if data.len() as u64 != expected_len {
            return Err(FormatError::InvalidShape {
                name: name.to_string(),
                detail: "payload byte length does not match shape * dtype",
            });
        }

        let info = TensorInfo {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
            byte_offset: self.cur_offset,
            byte_len: data.len() as u64,
            data_crc32: crc32fast::hash(data),
        };

        self.file.write_all(data)?;
        let end = (self.cur_offset as usize) + data.len();
        let next_aligned = align_up(end, PAGE_ALIGNMENT);
        let pad = next_aligned - end;
        if pad > 0 {
            let zeros = [0u8; PAGE_ALIGNMENT];
            self.file.write_all(&zeros[..pad])?;
        }

        self.cur_offset = next_aligned as u64;
        self.entries.push(info);
        Ok(())
    }

    /// Finalize the `.bssm` header and tensor directory with verified CRC32.
    pub fn finish(mut self) -> Result<(), FormatError> {
        self.file.flush()?;

        let mut table_buf = Vec::with_capacity(self.entries.len() * TENSOR_ENTRY_SIZE);
        for info in &self.entries {
            encode_tensor_entry(info, &mut table_buf);
        }

        let mut header = [0u8; HEADER_SIZE];
        encode_header_prefix(
            &self.config,
            self.entries.len() as u32,
            self.data_offset as u32,
            &mut header[..56],
        );
        let crc = compute_header_table_crc(&header[..56], &table_buf);
        header[56..60].copy_from_slice(&crc.to_le_bytes());
        header[60..64].copy_from_slice(&self.config.flags.to_le_bytes());

        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header)?;
        self.file.write_all(&table_buf)?;
        self.file.flush()?;
        Ok(())
    }
}

/// Write a validated, 4096-byte page-aligned `.bssm` v1 file.
pub fn write_bssm_file(
    path: impl AsRef<Path>,
    config: &ModelConfig,
    tensors: &[TensorInput<'_>],
) -> Result<(), FormatError> {
    let mut writer = BssmStreamWriter::create(path, config, tensors.len())?;
    for t in tensors {
        writer.write_tensor(t.name, t.dtype, t.shape, t.data)?;
    }
    writer.finish()
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn compute_header_table_crc(header_prefix: &[u8], table_bytes: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(header_prefix);
    hasher.update(table_bytes);
    hasher.finalize()
}

fn encode_header_prefix(
    config: &ModelConfig,
    tensor_count: u32,
    data_offset: u32,
    out: &mut [u8],
) {
    out[0..8].copy_from_slice(&BSSM_MAGIC);
    out[8..12].copy_from_slice(&BSSM_VERSION_V1.to_le_bytes());
    out[12..16].copy_from_slice(&(config.arch as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(config.quant as u32).to_le_bytes());
    out[20..24].copy_from_slice(&config.n_layers.to_le_bytes());
    out[24..28].copy_from_slice(&config.d_model.to_le_bytes());
    out[28..32].copy_from_slice(&config.d_state.to_le_bytes());
    out[32..36].copy_from_slice(&config.d_conv.to_le_bytes());
    out[36..40].copy_from_slice(&config.expand.to_le_bytes());
    out[40..44].copy_from_slice(&config.n_heads.to_le_bytes());
    out[44..48].copy_from_slice(&config.vocab_size.to_le_bytes());
    out[48..52].copy_from_slice(&tensor_count.to_le_bytes());
    out[52..56].copy_from_slice(&data_offset.to_le_bytes());
}

fn parse_header(buf: &[u8]) -> Result<(ModelConfig, u32, u32, u32), FormatError> {
    if buf[0..8] != BSSM_MAGIC {
        return Err(FormatError::InvalidMagic);
    }
    let version = read_u32_le(buf, 8);
    if version != BSSM_VERSION_V1 {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let config = ModelConfig {
        arch: ModelArch::from_u32(read_u32_le(buf, 12))?,
        quant: DType::from_u32(read_u32_le(buf, 16))?,
        n_layers: read_u32_le(buf, 20),
        d_model: read_u32_le(buf, 24),
        d_state: read_u32_le(buf, 28),
        d_conv: read_u32_le(buf, 32),
        expand: read_u32_le(buf, 36),
        n_heads: read_u32_le(buf, 40),
        vocab_size: read_u32_le(buf, 44),
        flags: read_u32_le(buf, 60),
    };
    let tensor_count = read_u32_le(buf, 48);
    let data_offset = read_u32_le(buf, 52);
    let expected_crc = read_u32_le(buf, 56);
    Ok((config, tensor_count, data_offset, expected_crc))
}

fn encode_tensor_entry(info: &TensorInfo, out: &mut Vec<u8>) {
    let mut entry = [0u8; TENSOR_ENTRY_SIZE];
    let name_bytes = info.name.as_bytes();
    entry[..name_bytes.len()].copy_from_slice(name_bytes);
    entry[64..68].copy_from_slice(&(info.dtype as u32).to_le_bytes());
    entry[68..72].copy_from_slice(&(info.shape.len() as u32).to_le_bytes());
    for (i, &dim) in info.shape.iter().enumerate() {
        let off = 72 + i * 8;
        entry[off..off + 8].copy_from_slice(&dim.to_le_bytes());
    }
    entry[104..112].copy_from_slice(&info.byte_offset.to_le_bytes());
    entry[112..120].copy_from_slice(&info.byte_len.to_le_bytes());
    entry[120..124].copy_from_slice(&info.data_crc32.to_le_bytes());
    out.extend_from_slice(&entry);
}

fn parse_tensor_entry(entry: &[u8]) -> Result<TensorInfo, FormatError> {
    let nul_pos = entry[0..64].iter().position(|&b| b == 0).unwrap_or(64);
    let name = std::str::from_utf8(&entry[..nul_pos])
        .map_err(|_| FormatError::InvalidTensorName("non-UTF8 bytes".to_string()))?
        .to_string();
    if name.is_empty() {
        return Err(FormatError::InvalidTensorName("empty name".to_string()));
    }
    let dtype = DType::from_u32(read_u32_le(entry, 64))?;
    let ndim = read_u32_le(entry, 68) as usize;
    if ndim == 0 || ndim > 4 {
        return Err(FormatError::InvalidShape {
            name,
            detail: "ndim must be in 1..=4",
        });
    }
    let mut shape = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let dim = read_u64_le(entry, 72 + i * 8);
        if dim == 0 {
            return Err(FormatError::InvalidShape {
                name,
                detail: "zero dimension in shape",
            });
        }
        shape.push(dim);
    }
    Ok(TensorInfo {
        name,
        dtype,
        shape,
        byte_offset: read_u64_le(entry, 104),
        byte_len: read_u64_le(entry, 112),
        data_crc32: read_u32_le(entry, 120),
    })
}

fn validate_tensor_bounds(
    info: &TensorInfo,
    data_offset: u64,
    file_len: u64,
) -> Result<(), FormatError> {
    if info.byte_offset < data_offset
        || !(info.byte_offset as usize).is_multiple_of(PAGE_ALIGNMENT)
    {
        return Err(FormatError::MisalignedOffset {
            context: info.name.clone(),
            offset: info.byte_offset,
        });
    }
    let end = info
        .byte_offset
        .checked_add(info.byte_len)
        .ok_or_else(|| FormatError::OutOfBounds {
            name: info.name.clone(),
            offset: info.byte_offset,
            end: u64::MAX,
            file_len,
        })?;
    if end > file_len {
        return Err(FormatError::OutOfBounds {
            name: info.name.clone(),
            offset: info.byte_offset,
            end,
            file_len,
        });
    }
    let elems = info.num_elements().ok_or_else(|| FormatError::InvalidShape {
        name: info.name.clone(),
        detail: "element count overflow",
    })?;
    let expected = info
        .dtype
        .expected_byte_len(elems)
        .ok_or_else(|| FormatError::InvalidShape {
            name: info.name.clone(),
            detail: "shape incompatible with dtype block size",
        })?;
    if info.byte_len != expected {
        return Err(FormatError::InvalidShape {
            name: info.name.clone(),
            detail: "byte_len does not match shape * dtype",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn sample_config() -> ModelConfig {
        ModelConfig {
            arch: ModelArch::ReversibleMamba2,
            quant: DType::F32,
            n_layers: 2,
            d_model: 16,
            d_state: 8,
            d_conv: 4,
            expand: 2,
            n_heads: 4,
            vocab_size: 256,
            flags: FLAG_REVERSIBLE_COUPLING | FLAG_TIED_EMBEDDINGS,
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn roundtrip_write_and_zero_copy_mmap_read() {
        let tmp = NamedTempFile::new().unwrap();
        let cfg = sample_config();
        let w1 = f32_bytes(&[1.0, -2.5, 3.25, 4.0]);
        let w2 = f32_bytes(&[0.5, 0.25, -0.75, 1.5, 2.0, -1.0]);

        let inputs = [
            TensorInput {
                name: "backbone.norm_f.weight",
                dtype: DType::F32,
                shape: &[4],
                data: &w1,
            },
            TensorInput {
                name: "backbone.layers.0.mixer.A_log",
                dtype: DType::F32,
                shape: &[2, 3],
                data: &w2,
            },
        ];

        write_bssm_file(tmp.path(), &cfg, &inputs).unwrap();
        let loaded = BssmFile::open(tmp.path(), true).unwrap();

        assert_eq!(loaded.config, cfg);
        assert_eq!(loaded.tensors().len(), 2);
        for info in loaded.tensors() {
            assert_eq!(info.byte_offset as usize % PAGE_ALIGNMENT, 0);
        }
        assert_eq!(
            loaded.tensor_f32("backbone.norm_f.weight").unwrap(),
            vec![1.0, -2.5, 3.25, 4.0]
        );
        assert_eq!(
            loaded.tensor_f32("backbone.layers.0.mixer.A_log").unwrap(),
            vec![0.5, 0.25, -0.75, 1.5, 2.0, -1.0]
        );
    }

    #[test]
    fn rejects_corrupted_magic_and_tensor_crc() {
        let tmp = NamedTempFile::new().unwrap();
        let cfg = sample_config();
        let w1 = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        write_bssm_file(
            tmp.path(),
            &cfg,
            &[TensorInput {
                name: "t0",
                dtype: DType::F32,
                shape: &[4],
                data: &w1,
            }],
        )
        .unwrap();

        // Corrupt a payload byte -> CRC mismatch
        let mut raw = std::fs::read(tmp.path()).unwrap();
        raw[PAGE_ALIGNMENT] ^= 0xFF;
        std::fs::write(tmp.path(), &raw).unwrap();
        assert!(matches!(
            BssmFile::open(tmp.path(), true),
            Err(FormatError::TensorCrcMismatch { .. })
        ));

        // Corrupt magic -> InvalidMagic
        raw[0] = b'X';
        std::fs::write(tmp.path(), &raw).unwrap();
        assert!(matches!(
            BssmFile::open(tmp.path(), false),
            Err(FormatError::InvalidMagic)
        ));
    }

    #[test]
    fn rejects_invalid_hyperparams_at_boundary() {
        let mut cfg = sample_config();
        cfg.d_conv = 1;
        assert!(matches!(
            cfg.validate(),
            Err(FormatError::InvalidHyperparam { field: "d_conv", .. })
        ));
    }

    #[test]
    fn stream_writer_handles_overprovisioned_capacity_with_valid_crc() {
        let tmp = NamedTempFile::new().unwrap();
        let cfg = sample_config();
        let w1 = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let w2 = f32_bytes(&[5.0, -6.0, 7.5, 8.25]);

        let mut writer = BssmStreamWriter::create(tmp.path(), &cfg, 16).unwrap();
        writer.write_tensor("a", DType::F32, &[4], &w1).unwrap();
        writer.write_tensor("b", DType::F32, &[4], &w2).unwrap();
        writer.finish().unwrap();

        let loaded = BssmFile::open(tmp.path(), true).unwrap();
        assert_eq!(loaded.tensors().len(), 2);
        assert_eq!(loaded.tensor_f32("a").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(loaded.tensor_f32("b").unwrap(), vec![5.0, -6.0, 7.5, 8.25]);
    }
}
