//! Phase 4: Colibri-inspired 3-Tier Weight Pager (`VRAM <-> Pinned RAM <-> NVMe mmap`).
//!
//! Enables running `.bssm` models whose total weight size exceeds GPU VRAM (e.g. >6 GiB
//! on an RTX 4050) without OOM by strictly enforcing `vram_budget_bytes` and
//! `ram_budget_bytes` via deterministic LRU eviction, pinned hot tensors, and
//! asynchronous H2D DMA transfers (`cudaMemcpyAsync` under `--features cuda`).

use crate::format::BssmFile;
use crate::kernels::release_idle_mmap_slice;
use anyhow::{anyhow, ensure, Result};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};

#[cfg(feature = "cuda")]
use crate::cuda::{CudaDeviceBuffer, CudaPinnedBuffer, CudaStream};

/// Memory tier where a tensor payload currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MemoryTier {
    /// Tier 0: GPU device memory (fastest, smallest budget).
    Vram,
    /// Tier 1: Host pinned RAM buffer (fast DMA staging).
    PinnedRam,
    /// Tier 2: Zero-copy 4096B page-aligned `.bssm` file `mmap` (backing store).
    NvmeMmap,
}

/// Configuration for the 3-tier pager budgets and prefetch behavior.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct PagerConfig {
    /// Hard upper bound for Tier 0 (VRAM) weight residency in bytes.
    pub vram_budget_bytes: usize,
    /// Hard upper bound for Tier 1 (Pinned RAM) weight residency in bytes.
    pub ram_budget_bytes: usize,
    /// Number of upcoming layers to prefetch ahead during sequential execution.
    pub prefetch_depth: usize,
}

impl Default for PagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: 512 * 1024 * 1024, // 512 MiB default budget
            ram_budget_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB host RAM staging
            prefetch_depth: 1,
        }
    }
}

/// Live telemetry counters for 3-tier paging behavior and hit rates.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PagerStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_faults: u64,
    pub vram_evictions: u64,
    pub ram_evictions: u64,
    pub idle_pages_released: u64,
    pub h2d_bytes_transferred: u64,
    pub nvme_bytes_read: u64,
    pub vram_used_bytes: usize,
    pub ram_used_bytes: usize,
    pub vram_budget_bytes: usize,
    pub ram_budget_bytes: usize,
}

enum RamBacking {
    #[cfg(feature = "cuda")]
    Pinned(CudaPinnedBuffer),
    #[cfg(not(feature = "cuda"))]
    Heap(Vec<u8>),
}

impl RamBacking {
    fn from_bytes(src: &[u8]) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let mut buf = CudaPinnedBuffer::alloc(src.len())?;
            buf.as_mut_slice().copy_from_slice(src);
            Ok(Self::Pinned(buf))
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(Self::Heap(src.to_vec()))
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(feature = "cuda")]
            Self::Pinned(b) => b.as_slice(),
            #[cfg(not(feature = "cuda"))]
            Self::Heap(v) => v.as_slice(),
        }
    }
}

trait ByteLen {
    fn byte_len(&self) -> usize;
}

impl ByteLen for RamBacking {
    fn byte_len(&self) -> usize {
        self.as_slice().len()
    }
}

enum VramBacking {
    #[cfg(feature = "cuda")]
    Device(CudaDeviceBuffer),
    #[cfg(not(feature = "cuda"))]
    Simulated(Vec<u8>),
}

impl ByteLen for VramBacking {
    fn byte_len(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Device(b) => b.len(),
            #[cfg(not(feature = "cuda"))]
            Self::Simulated(v) => v.len(),
        }
    }
}

struct TierCache<V: ByteLen> {
    name: &'static str,
    budget: usize,
    slots: HashMap<usize, V>,
    lru: VecDeque<usize>,
}

impl<V: ByteLen> TierCache<V> {
    fn new(name: &'static str, budget: usize) -> Self {
        Self {
            name,
            budget,
            slots: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn contains(&self, id: usize) -> bool {
        self.slots.contains_key(&id)
    }

    fn get(&self, id: usize) -> Option<&V> {
        self.slots.get(&id)
    }

    fn touch(&mut self, id: usize) {
        if let Some(pos) = self.lru.iter().position(|&x| x == id) {
            self.lru.remove(pos);
        }
        self.lru.push_back(id);
    }

    fn evict_for(
        &mut self,
        needed: usize,
        used: &mut usize,
        evictions: &mut u64,
        pinned: &HashSet<usize>,
    ) -> Result<Vec<usize>> {
        let mut evicted_ids = Vec::new();
        while *used + needed > self.budget {
            let pos = self.lru.iter().position(|id| !pinned.contains(id)).ok_or_else(|| {
                anyhow!(
                    "cannot satisfy {} budget ({} B): all resident tensors are pinned",
                    self.name,
                    self.budget
                )
            })?;
            let victim = self.lru.remove(pos).expect("valid lru index");
            if let Some(buf) = self.slots.remove(&victim) {
                *used = used.saturating_sub(buf.byte_len());
                *evictions += 1;
                evicted_ids.push(victim);
            }
        }
        Ok(evicted_ids)
    }

    fn insert(&mut self, id: usize, val: V, used: &mut usize) {
        *used += val.byte_len();
        self.slots.insert(id, val);
        self.lru.push_back(id);
    }
}

struct TensorCatalogEntry {
    name: String,
    byte_len: usize,
}

/// Colibri-inspired 3-tier LRU weight pager over a zero-copy `.bssm` file.
pub struct WeightPager<'a> {
    file: &'a BssmFile,
    cfg: PagerConfig,
    catalog: Vec<TensorCatalogEntry>,
    name_to_id: HashMap<String, usize>,
    pinned: HashSet<usize>,

    ram: TierCache<RamBacking>,
    vram: TierCache<VramBacking>,

    #[cfg(feature = "cuda")]
    stream: CudaStream,

    stats: PagerStats,
}

impl<'a> WeightPager<'a> {
    /// Build a 3-tier pager indexing all tensors in `file` under strict memory budgets.
    pub fn new(file: &'a BssmFile, cfg: PagerConfig) -> Result<Self> {
        ensure!(cfg.vram_budget_bytes > 0, "vram_budget_bytes must be > 0");
        ensure!(cfg.ram_budget_bytes > 0, "ram_budget_bytes must be > 0");

        let mut catalog = Vec::with_capacity(file.tensors().len());
        let mut name_to_id = HashMap::with_capacity(file.tensors().len());
        for (idx, info) in file.tensors().iter().enumerate() {
            catalog.push(TensorCatalogEntry {
                name: info.name.clone(),
                byte_len: info.byte_len as usize,
            });
            name_to_id.insert(info.name.clone(), idx);
        }

        #[cfg(feature = "cuda")]
        let stream = CudaStream::new()?;

        Ok(Self {
            file,
            cfg,
            catalog,
            name_to_id,
            pinned: HashSet::new(),
            ram: TierCache::new("RAM", cfg.ram_budget_bytes),
            vram: TierCache::new("VRAM", cfg.vram_budget_bytes),
            #[cfg(feature = "cuda")]
            stream,
            stats: PagerStats {
                vram_budget_bytes: cfg.vram_budget_bytes,
                ram_budget_bytes: cfg.ram_budget_bytes,
                ..PagerStats::default()
            },
        })
    }

    pub fn tensor_id(&self, name: &str) -> Option<usize> {
        self.name_to_id.get(name).copied()
    }

    pub fn tensor_count(&self) -> usize {
        self.catalog.len()
    }

    pub fn stats(&self) -> &PagerStats {
        &self.stats
    }

    /// Report the fastest tier currently holding `id`.
    pub fn tier_of(&self, id: usize) -> MemoryTier {
        if self.vram.contains(id) {
            MemoryTier::Vram
        } else if self.ram.contains(id) {
            MemoryTier::PinnedRam
        } else {
            MemoryTier::NvmeMmap
        }
    }

    /// Pin a hot tensor (e.g. embeddings / norm_f) so LRU never evicts it.
    pub fn pin(&mut self, id: usize) -> Result<()> {
        ensure!(id < self.catalog.len(), "invalid tensor id {id}");
        self.pinned.insert(id);
        Ok(())
    }

    pub fn unpin(&mut self, id: usize) {
        self.pinned.remove(&id);
    }

    /// Explicitly demote (`MADV_COLD`) or drop (`MADV_DONTNEED`, when `aggressive == true`)
    /// OS page-cache pages for all unpinned tensors currently residing only in Tier 2 (`NvmeMmap`).
    pub fn tune_idle_pages(&mut self, aggressive: bool) -> usize {
        let mut tuned = 0usize;
        for (id, entry) in self.catalog.iter().enumerate() {
            if self.pinned.contains(&id) || self.vram.contains(id) || self.ram.contains(id) {
                continue;
            }
            if let Some(bytes) = self.file.tensor_bytes(&entry.name) {
                release_idle_mmap_slice(bytes, aggressive);
                self.stats.idle_pages_released += 1;
                tuned += 1;
            }
        }
        tuned
    }

    /// Ensure tensor `id` is staged in Tier 1 (`PinnedRam`), reading from Tier 2 (`NvmeMmap`)
    /// and evicting unpinned LRU entries if required.
    pub fn fetch_to_ram(&mut self, id: usize) -> Result<&[u8]> {
        ensure!(id < self.catalog.len(), "invalid tensor id {id}");
        if self.ram.contains(id) {
            self.stats.ram_hits += 1;
            self.ram.touch(id);
            return Ok(self.ram.get(id).expect("checked").as_slice());
        }

        let needed = self.catalog[id].byte_len;
        ensure!(
            needed <= self.cfg.ram_budget_bytes,
            "tensor '{}' ({needed} B) exceeds ram_budget_bytes ({} B)",
            self.catalog[id].name,
            self.cfg.ram_budget_bytes
        );

        let evicted = self.ram.evict_for(
            needed,
            &mut self.stats.ram_used_bytes,
            &mut self.stats.ram_evictions,
            &self.pinned,
        )?;
        for victim_id in evicted {
            if let Some(bytes) = self.file.tensor_bytes(&self.catalog[victim_id].name) {
                release_idle_mmap_slice(bytes, false);
                self.stats.idle_pages_released += 1;
            }
        }

        let src = self
            .file
            .tensor_bytes(&self.catalog[id].name)
            .ok_or_else(|| anyhow!("missing tensor bytes for '{}'", self.catalog[id].name))?;
        let backing = RamBacking::from_bytes(src)?;
        self.stats.nvme_faults += 1;
        self.stats.nvme_bytes_read += src.len() as u64;
        self.ram.insert(id, backing, &mut self.stats.ram_used_bytes);

        Ok(self.ram.get(id).expect("just inserted").as_slice())
    }

    /// Ensure tensor `id` is resident in Tier 0 (`Vram`), promoting from `PinnedRam` (or
    /// `NvmeMmap -> PinnedRam`) via `cudaMemcpyAsync` under `--features cuda`.
    pub fn fetch_to_vram(&mut self, id: usize) -> Result<MemoryTier> {
        ensure!(id < self.catalog.len(), "invalid tensor id {id}");
        if self.vram.contains(id) {
            self.stats.vram_hits += 1;
            self.vram.touch(id);
            return Ok(MemoryTier::Vram);
        }

        let needed = self.catalog[id].byte_len;
        ensure!(
            needed <= self.cfg.vram_budget_bytes,
            "tensor '{}' ({needed} B) exceeds vram_budget_bytes ({} B)",
            self.catalog[id].name,
            self.cfg.vram_budget_bytes
        );

        // Stage into Tier 1 Pinned RAM first (async DMA requires pinned host staging)
        let _ = self.fetch_to_ram(id)?;
        let _ = self.vram.evict_for(
            needed,
            &mut self.stats.vram_used_bytes,
            &mut self.stats.vram_evictions,
            &self.pinned,
        )?;

        let host_slice = self.ram.get(id).expect("staged in ram").as_slice();
        let vram_buf = {
            #[cfg(feature = "cuda")]
            {
                let mut dev = CudaDeviceBuffer::alloc(host_slice.len())?;
                self.stream.copy_h2d_async(&mut dev, host_slice)?;
                self.stream.sync()?;
                VramBacking::Device(dev)
            }
            #[cfg(not(feature = "cuda"))]
            {
                VramBacking::Simulated(host_slice.to_vec())
            }
        };

        self.stats.h2d_bytes_transferred += host_slice.len() as u64;
        self.vram.insert(id, vram_buf, &mut self.stats.vram_used_bytes);
        Ok(MemoryTier::Vram)
    }

    /// Return the GPU device pointer for a tensor already resident in Tier 0 (`Vram`).
    #[cfg(feature = "cuda")]
    pub fn vram_device_ptr(&self, id: usize) -> Option<*const std::ffi::c_void> {
        self.vram.get(id).map(|b| match b {
            VramBacking::Device(dev) => dev.as_ptr(),
        })
    }

    /// Prefetch all tensors belonging to `layer_idx` (`backbone.layers.{layer_idx}.*`)
    /// into Tier 0 (`Vram`) up to budget, returning how many tensors were promoted.
    pub fn prefetch_layer(&mut self, layer_idx: usize) -> Result<usize> {
        let prefix = format!("backbone.layers.{layer_idx}.");
        let ids: Vec<usize> = self
            .catalog
            .iter()
            .enumerate()
            .filter(|(_, e)| e.name.starts_with(&prefix))
            .map(|(idx, _)| idx)
            .collect();
        let mut promoted = 0usize;
        for id in ids {
            if self.catalog[id].byte_len <= self.cfg.vram_budget_bytes
                && self.catalog[id].byte_len <= self.cfg.ram_budget_bytes
            {
                self.fetch_to_vram(id)?;
                promoted += 1;
            }
        }
        Ok(promoted)
    }

    /// Prefetch the next `prefetch_depth` layers ahead of `current_layer`.
    pub fn prefetch_ahead(&mut self, current_layer: usize, total_layers: usize) -> Result<usize> {
        let mut count = 0usize;
        for step in 1..=self.cfg.prefetch_depth {
            let next = current_layer + step;
            if next < total_layers {
                count += self.prefetch_layer(next)?;
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{write_bssm_file, DType, ModelArch, ModelConfig, TensorInput};
    use tempfile::NamedTempFile;

    fn write_paged_fixture(n_layers: usize, tensor_bytes: usize) -> NamedTempFile {
        let cfg = ModelConfig {
            arch: ModelArch::ReversibleMamba2,
            quant: DType::F32,
            n_layers: n_layers as u32,
            d_model: 32,
            d_state: 8,
            d_conv: 4,
            expand: 2,
            n_heads: 4,
            vocab_size: 64,
            flags: 0,
        };
        let n_f32 = tensor_bytes / 4;
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for l in 0..n_layers {
            let mut bytes = Vec::with_capacity(tensor_bytes);
            for i in 0..n_f32 {
                let v = (l as f32) + (i as f32) * 0.01;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((
                format!("backbone.layers.{l}.mixer.in_proj.weight"),
                vec![n_f32 as u64],
                bytes,
            ));
        }
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        let tmp = NamedTempFile::new().unwrap();
        write_bssm_file(tmp.path(), &cfg, &inputs).unwrap();
        tmp
    }

    #[test]
    fn three_tier_pager_enforces_strict_vram_and_ram_budgets_with_lru_and_pinning() {
        // 6 layers * 4096 B = 24 KiB total model, running inside an 8 KiB VRAM + 12 KiB RAM cap!
        let fixture = write_paged_fixture(6, 4096);
        let file = BssmFile::open(fixture.path(), true).unwrap();
        let mut pager = WeightPager::new(
            &file,
            PagerConfig {
                vram_budget_bytes: 8192,
                ram_budget_bytes: 12288,
                prefetch_depth: 1,
            },
        )
        .unwrap();

        // Pin layer 0 in VRAM so it is never evicted
        pager.pin(0).unwrap();
        assert_eq!(pager.fetch_to_vram(0).unwrap(), MemoryTier::Vram);
        assert_eq!(pager.tier_of(0), MemoryTier::Vram);

        // Stream layers 1..6 sequentially — total weights (24 KiB) are 3x larger than VRAM (8 KiB)
        for l in 1..6 {
            pager.fetch_to_vram(l).unwrap();
            assert!(
                pager.stats().vram_used_bytes <= 8192,
                "VRAM budget violated at layer {l}: {}",
                pager.stats().vram_used_bytes
            );
            assert!(
                pager.stats().ram_used_bytes <= 12288,
                "RAM budget violated at layer {l}: {}",
                pager.stats().ram_used_bytes
            );
            // Pinned layer 0 must remain resident in VRAM across every eviction
            assert_eq!(pager.tier_of(0), MemoryTier::Vram);
        }

        // Fetching layer 0 again must be a VRAM hit (zero extra evictions or NVMe faults)
        let faults_before = pager.stats().nvme_faults;
        pager.fetch_to_vram(0).unwrap();
        assert_eq!(pager.stats().nvme_faults, faults_before);
        assert!(pager.stats().vram_hits >= 1);
        assert!(pager.stats().vram_evictions >= 4);
        assert!(pager.stats().ram_evictions >= 3);
        assert!(pager.stats().h2d_bytes_transferred >= 6 * 4096);
    }

    #[test]
    fn prefetch_ahead_promotes_next_layer_without_exceeding_budget() {
        let fixture = write_paged_fixture(4, 4096);
        let file = BssmFile::open(fixture.path(), false).unwrap();
        let mut pager = WeightPager::new(
            &file,
            PagerConfig {
                vram_budget_bytes: 8192,
                ram_budget_bytes: 16384,
                prefetch_depth: 1,
            },
        )
        .unwrap();

        assert_eq!(pager.prefetch_layer(0).unwrap(), 1);
        assert_eq!(pager.prefetch_ahead(0, 4).unwrap(), 1);
        assert_eq!(pager.tier_of(0), MemoryTier::Vram);
        assert_eq!(pager.tier_of(1), MemoryTier::Vram);
        assert_eq!(pager.tier_of(2), MemoryTier::NvmeMmap);
    }
}
