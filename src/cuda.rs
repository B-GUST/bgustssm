//! Safe Rust FFI wrapper over the `bgustssm` CUDA Mega-Kernel (`kernels/mamba_step.cu`).
//!
//! Keeps all model weights (F32, Q8_0, or Q4_0 — dequantized on-the-fly in GPU registers)
//! and the constant O(1) recurrent SSM/Conv1D arena resident in GPU VRAM.

use crate::format::{BssmFile, DType, ModelArch, ModelConfig, FLAG_REVERSIBLE_COUPLING, FLAG_TIED_EMBEDDINGS};
use anyhow::{anyhow, ensure, Result};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr::NonNull;

const RMS_NORM_EPS: f32 = 1e-5;

#[repr(C)]
struct BssmCudaContext {
    _private: [u8; 0],
}

#[repr(C)]
struct BssmCudaConfig {
    n_layers: u32,
    d_model: u32,
    d_inner: u32,
    d_state: u32,
    d_conv: u32,
    dt_rank: u32,
    vocab_size: u32,
    use_reversible: u32,
    tied_embeddings: u32,
    rms_norm_eps: f32,
}

#[repr(C)]
struct BssmCudaLayerWeightsHost {
    norm_w: *const f32,
    in_proj_w: *const c_void,
    in_proj_bytes: usize,
    in_proj_dtype: u32,
    conv1d_w: *const f32,
    conv1d_b: *const f32,
    x_proj_w: *const c_void,
    x_proj_bytes: usize,
    x_proj_dtype: u32,
    dt_proj_w: *const c_void,
    dt_proj_bytes: usize,
    dt_proj_dtype: u32,
    dt_proj_b: *const f32,
    a_log: *const f32,
    d_skip: *const f32,
    out_proj_w: *const c_void,
    out_proj_bytes: usize,
    out_proj_dtype: u32,
}

extern "C" {
    fn bssm_cuda_device_info(
        name_buf: *mut c_char,
        name_buf_len: usize,
        free_bytes: *mut usize,
        total_bytes: *mut usize,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
    ) -> c_int;

    fn bssm_cuda_ctx_create(
        cfg: *const BssmCudaConfig,
        emb_w: *const c_void,
        emb_bytes: usize,
        emb_dtype: u32,
        norm_f_w: *const f32,
        lm_head_w: *const c_void,
        lm_head_bytes: usize,
        lm_head_dtype: u32,
        layers: *const BssmCudaLayerWeightsHost,
        out_vram_weights_bytes: *mut usize,
        out_vram_arena_bytes: *mut usize,
    ) -> *mut BssmCudaContext;

    fn bssm_cuda_ctx_destroy(ctx: *mut BssmCudaContext);
    fn bssm_cuda_ctx_reset(ctx: *mut BssmCudaContext) -> c_int;
    fn bssm_cuda_forward_token(
        ctx: *mut BssmCudaContext,
        token_id: u32,
        out_logits_host: *mut f32,
    ) -> c_int;

    pub(crate) fn bssm_cuda_alloc_pinned(bytes: usize) -> *mut c_void;
    pub(crate) fn bssm_cuda_free_pinned(ptr: *mut c_void);
    pub(crate) fn bssm_cuda_alloc_device(bytes: usize) -> *mut c_void;
    pub(crate) fn bssm_cuda_free_device(ptr: *mut c_void);
    pub(crate) fn bssm_cuda_stream_create() -> *mut c_void;
    pub(crate) fn bssm_cuda_stream_destroy(stream: *mut c_void);
    pub(crate) fn bssm_cuda_memcpy_h2d_async(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn bssm_cuda_memcpy_d2h_async(
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn bssm_cuda_stream_sync(stream: *mut c_void) -> c_int;
}

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub compute_capability: (i32, i32),
}

fn alloc_cuda_nonnull(
    len: usize,
    label: &str,
    alloc_fn: unsafe extern "C" fn(usize) -> *mut c_void,
) -> Result<NonNull<u8>> {
    ensure!(len > 0, "{label} len must be > 0");
    let raw = unsafe { alloc_fn(len) };
    NonNull::new(raw as *mut u8).ok_or_else(|| anyhow!("{label}({len} bytes) failed"))
}

/// Safe RAII wrapper over CUDA pinned host memory (`cudaHostAlloc`) for fast async DMA.
pub struct CudaPinnedBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for CudaPinnedBuffer {}
unsafe impl Sync for CudaPinnedBuffer {}

impl CudaPinnedBuffer {
    pub fn alloc(len: usize) -> Result<Self> {
        let ptr = alloc_cuda_nonnull(len, "cudaHostAlloc", bssm_cuda_alloc_pinned)?;
        Ok(Self { ptr, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for CudaPinnedBuffer {
    fn drop(&mut self) {
        unsafe { bssm_cuda_free_pinned(self.ptr.as_ptr() as *mut c_void) };
    }
}

/// Safe RAII wrapper over GPU VRAM allocation (`cudaMalloc`).
pub struct CudaDeviceBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for CudaDeviceBuffer {}
unsafe impl Sync for CudaDeviceBuffer {}

impl CudaDeviceBuffer {
    pub fn alloc(len: usize) -> Result<Self> {
        let ptr = alloc_cuda_nonnull(len, "cudaMalloc", bssm_cuda_alloc_device)?;
        Ok(Self { ptr, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr() as *const c_void
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr() as *mut c_void
    }
}

impl Drop for CudaDeviceBuffer {
    fn drop(&mut self) {
        unsafe { bssm_cuda_free_device(self.ptr.as_ptr() as *mut c_void) };
    }
}

/// Safe RAII wrapper over a non-blocking CUDA stream for async H2D/D2H transfers.
pub struct CudaStream {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let raw = unsafe { bssm_cuda_stream_create() };
        let raw = NonNull::new(raw).ok_or_else(|| anyhow!("cudaStreamCreate failed"))?;
        Ok(Self { raw })
    }

    pub fn copy_h2d_async(&self, dst: &mut CudaDeviceBuffer, src: &[u8]) -> Result<()> {
        ensure!(
            src.len() <= dst.len(),
            "H2D copy overflow: src={} > dst={}",
            src.len(),
            dst.len()
        );
        let rc = unsafe {
            bssm_cuda_memcpy_h2d_async(
                dst.as_mut_ptr(),
                src.as_ptr() as *const c_void,
                src.len(),
                self.raw.as_ptr(),
            )
        };
        ensure!(rc == 0, "cudaMemcpyAsync H2D failed");
        Ok(())
    }

    pub fn copy_d2h_async(&self, dst: &mut [u8], src: &CudaDeviceBuffer) -> Result<()> {
        ensure!(
            dst.len() <= src.len(),
            "D2H copy overflow: dst={} > src={}",
            dst.len(),
            src.len()
        );
        let rc = unsafe {
            bssm_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                src.as_ptr(),
                dst.len(),
                self.raw.as_ptr(),
            )
        };
        ensure!(rc == 0, "cudaMemcpyAsync D2H failed");
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        let rc = unsafe { bssm_cuda_stream_sync(self.raw.as_ptr()) };
        ensure!(rc == 0, "cudaStreamSynchronize failed");
        Ok(())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        unsafe { bssm_cuda_stream_destroy(self.raw.as_ptr()) };
    }
}

/// Query CUDA device 0 name, VRAM headroom, and compute capability.
pub fn cuda_device_info() -> Result<CudaDeviceInfo> {
    let mut buf = [0i8; 256];
    let mut free_b = 0usize;
    let mut total_b = 0usize;
    let mut major: c_int = 0;
    let mut minor: c_int = 0;
    let rc = unsafe {
        bssm_cuda_device_info(
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
            &mut free_b,
            &mut total_b,
            &mut major,
            &mut minor,
        )
    };
    ensure!(rc == 0, "CUDA device unavailable (code {rc})");
    let name = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned();
    Ok(CudaDeviceInfo {
        name,
        free_vram_bytes: free_b,
        total_vram_bytes: total_b,
        compute_capability: (major, minor),
    })
}

fn dtype_code(dt: DType) -> Result<u32> {
    match dt {
        DType::F32 => Ok(0),
        DType::Q8_0 => Ok(3),
        DType::Q4_0 => Ok(4),
        other => Err(anyhow!("unsupported CUDA weight dtype {:?}", other)),
    }
}

fn require_raw_tensor<'a>(file: &'a BssmFile, name: &str) -> Result<(&'a [u8], u32)> {
    let info = file
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing required tensor '{name}'"))?;
    let bytes = file
        .tensor_bytes(name)
        .ok_or_else(|| anyhow!("missing byte slice for '{name}'"))?;
    Ok((bytes, dtype_code(info.dtype)?))
}

fn require_f32_ptr(file: &BssmFile, name: &str) -> Result<*const f32> {
    Ok(file
        .tensor_f32_slice(name)
        .ok_or_else(|| anyhow!("missing aligned F32 tensor '{name}'"))?
        .as_ptr())
}

fn optional_f32_ptr(file: &BssmFile, name: &str) -> Result<*const f32> {
    if file.tensor_info(name).is_some() {
        require_f32_ptr(file, name)
    } else {
        Ok(std::ptr::null())
    }
}

/// GPU-resident Mamba-2 / ReversibleMamba2 autoregressive inference engine.
pub struct CudaMambaModel {
    ctx: NonNull<BssmCudaContext>,
    config: ModelConfig,
    logits_host: Vec<f32>,
    vram_weights_bytes: usize,
    vram_arena_bytes: usize,
    steps_processed: u64,
}

unsafe impl Send for CudaMambaModel {}

impl Drop for CudaMambaModel {
    fn drop(&mut self) {
        unsafe { bssm_cuda_ctx_destroy(self.ctx.as_ptr()) };
    }
}

impl CudaMambaModel {
    /// Validate `.bssm` weights, upload them to GPU VRAM (keeping quantized tensors packed),
    /// and allocate the constant O(1) VRAM state arena.
    pub fn from_bssm(file: &BssmFile) -> Result<Self> {
        let cfg = &file.config;
        let d_model = cfg.d_model as usize;
        let d_inner = cfg.d_inner().ok_or_else(|| anyhow!("d_inner overflow"))?;
        let d_state = cfg.d_state as usize;
        let d_conv = cfg.d_conv as usize;
        let vocab_size = cfg.vocab_size as usize;
        let n_layers = cfg.n_layers as usize;

        let use_reversible = cfg.arch == ModelArch::ReversibleMamba2
            || (cfg.flags & FLAG_REVERSIBLE_COUPLING) != 0;
        if use_reversible {
            ensure!(
                d_model.is_multiple_of(2),
                "reversible coupling requires even d_model"
            );
        }

        let dt_proj0 = file
            .tensor_info("backbone.layers.0.mixer.dt_proj.weight")
            .ok_or_else(|| anyhow!("missing layer 0 dt_proj.weight"))?;
        ensure!(
            dt_proj0.shape.len() == 2 && dt_proj0.shape[0] as usize == d_inner,
            "layer 0 dt_proj.weight shape mismatch"
        );
        let dt_rank = dt_proj0.shape[1] as usize;

        let (emb_bytes, emb_dtype) = require_raw_tensor(file, "backbone.embeddings.weight")?;
        let norm_f_ptr = require_f32_ptr(file, "backbone.norm_f.weight")?;

        let (lm_head_ptr, lm_head_len, lm_head_dtype, tied_flag) =
            if file.tensor_info("lm_head.weight").is_some() {
                let (b, dt) = require_raw_tensor(file, "lm_head.weight")?;
                (b.as_ptr() as *const c_void, b.len(), dt, 0u32)
            } else if (cfg.flags & FLAG_TIED_EMBEDDINGS) != 0 {
                (std::ptr::null(), 0, emb_dtype, 1u32)
            } else {
                return Err(anyhow!(
                    "missing 'lm_head.weight' and FLAG_TIED_EMBEDDINGS not set"
                ));
            };

        let mut host_layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("backbone.layers.{i}");
            let (in_b, in_dt) = require_raw_tensor(file, &format!("{p}.mixer.in_proj.weight"))?;
            let (xp_b, xp_dt) = require_raw_tensor(file, &format!("{p}.mixer.x_proj.weight"))?;
            let (dt_b, dt_dt) = require_raw_tensor(file, &format!("{p}.mixer.dt_proj.weight"))?;
            let (op_b, op_dt) = require_raw_tensor(file, &format!("{p}.mixer.out_proj.weight"))?;

            host_layers.push(BssmCudaLayerWeightsHost {
                norm_w: require_f32_ptr(file, &format!("{p}.norm.weight"))?,
                in_proj_w: in_b.as_ptr() as *const c_void,
                in_proj_bytes: in_b.len(),
                in_proj_dtype: in_dt,
                conv1d_w: require_f32_ptr(file, &format!("{p}.mixer.conv1d.weight"))?,
                conv1d_b: optional_f32_ptr(file, &format!("{p}.mixer.conv1d.bias"))?,
                x_proj_w: xp_b.as_ptr() as *const c_void,
                x_proj_bytes: xp_b.len(),
                x_proj_dtype: xp_dt,
                dt_proj_w: dt_b.as_ptr() as *const c_void,
                dt_proj_bytes: dt_b.len(),
                dt_proj_dtype: dt_dt,
                dt_proj_b: optional_f32_ptr(file, &format!("{p}.mixer.dt_proj.bias"))?,
                a_log: require_f32_ptr(file, &format!("{p}.mixer.A_log"))?,
                d_skip: optional_f32_ptr(file, &format!("{p}.mixer.D"))?,
                out_proj_w: op_b.as_ptr() as *const c_void,
                out_proj_bytes: op_b.len(),
                out_proj_dtype: op_dt,
            });
        }

        let cuda_cfg = BssmCudaConfig {
            n_layers: n_layers as u32,
            d_model: d_model as u32,
            d_inner: d_inner as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            dt_rank: dt_rank as u32,
            vocab_size: vocab_size as u32,
            use_reversible: u32::from(use_reversible),
            tied_embeddings: tied_flag,
            rms_norm_eps: RMS_NORM_EPS,
        };

        let mut vram_weights_bytes = 0usize;
        let mut vram_arena_bytes = 0usize;
        let raw_ctx = unsafe {
            bssm_cuda_ctx_create(
                &cuda_cfg,
                emb_bytes.as_ptr() as *const c_void,
                emb_bytes.len(),
                emb_dtype,
                norm_f_ptr,
                lm_head_ptr,
                lm_head_len,
                lm_head_dtype,
                host_layers.as_ptr(),
                &mut vram_weights_bytes,
                &mut vram_arena_bytes,
            )
        };
        let ctx = NonNull::new(raw_ctx).ok_or_else(|| {
            anyhow!("bssm_cuda_ctx_create failed (CUDA OOM or missing GPU driver)")
        })?;

        Ok(Self {
            ctx,
            config: cfg.clone(),
            logits_host: vec![0.0f32; vocab_size],
            vram_weights_bytes,
            vram_arena_bytes,
            steps_processed: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn vram_weights_bytes(&self) -> usize {
        self.vram_weights_bytes
    }

    pub fn vram_arena_bytes(&self) -> usize {
        self.vram_arena_bytes
    }

    pub fn steps_processed(&self) -> u64 {
        self.steps_processed
    }

    /// Zero VRAM recurrent states without reallocating.
    pub fn reset(&mut self) -> Result<()> {
        let rc = unsafe { bssm_cuda_ctx_reset(self.ctx.as_ptr()) };
        ensure!(rc == 0, "bssm_cuda_ctx_reset failed (code {rc})");
        self.steps_processed = 0;
        Ok(())
    }

    /// Process one token entirely on GPU and return host logits slice (zero heap allocs).
    pub fn forward_token(&mut self, token_id: u32) -> Result<&[f32]> {
        ensure!(
            token_id < self.config.vocab_size,
            "token_id {token_id} out of range (vocab_size={})",
            self.config.vocab_size
        );
        let rc = unsafe {
            bssm_cuda_forward_token(self.ctx.as_ptr(), token_id, self.logits_host.as_mut_ptr())
        };
        ensure!(rc == 0, "bssm_cuda_forward_token failed (code {rc})");
        self.steps_processed += 1;
        Ok(&self.logits_host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{write_bssm_file, TensorInput};
    use crate::model::MambaModel;
    use crate::quant::quantize_bssm_file;
    use tempfile::NamedTempFile;

    fn det_f32_bytes(len: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = ((i as f32 * 0.13 + seed).sin()) * 0.15;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_test_model(arch: ModelArch) -> NamedTempFile {
        let d_model = 64usize;
        let expand = 2usize;
        let d_inner = d_model * expand;
        let d_state = 16usize;
        let d_conv = 4usize;
        let dt_rank = 32usize;
        let vocab_size = 128usize;
        let n_layers = 2usize;

        let mut flags = FLAG_TIED_EMBEDDINGS;
        if arch == ModelArch::ReversibleMamba2 {
            flags |= FLAG_REVERSIBLE_COUPLING;
        }
        let cfg = ModelConfig {
            arch,
            quant: DType::F32,
            n_layers: n_layers as u32,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: expand as u32,
            n_heads: 4,
            vocab_size: vocab_size as u32,
            flags,
        };

        let ones = |n: usize| -> Vec<u8> {
            vec![1.0f32; n]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };

        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            (
                "backbone.embeddings.weight".into(),
                vec![vocab_size as u64, d_model as u64],
                det_f32_bytes(vocab_size * d_model, 0.1),
            ),
            (
                "backbone.norm_f.weight".into(),
                vec![d_model as u64],
                ones(d_model),
            ),
        ];
        for i in 0..n_layers {
            let p = format!("backbone.layers.{i}");
            let s = (i + 1) as f32;
            owned.push((format!("{p}.norm.weight"), vec![d_model as u64], ones(d_model)));
            owned.push((
                format!("{p}.mixer.in_proj.weight"),
                vec![(2 * d_inner) as u64, d_model as u64],
                det_f32_bytes(2 * d_inner * d_model, s + 0.2),
            ));
            owned.push((
                format!("{p}.mixer.conv1d.weight"),
                vec![d_inner as u64, d_conv as u64],
                det_f32_bytes(d_inner * d_conv, s + 0.3),
            ));
            owned.push((
                format!("{p}.mixer.conv1d.bias"),
                vec![d_inner as u64],
                det_f32_bytes(d_inner, s + 0.4),
            ));
            owned.push((
                format!("{p}.mixer.x_proj.weight"),
                vec![(dt_rank + 2 * d_state) as u64, d_inner as u64],
                det_f32_bytes((dt_rank + 2 * d_state) * d_inner, s + 0.5),
            ));
            owned.push((
                format!("{p}.mixer.dt_proj.weight"),
                vec![d_inner as u64, dt_rank as u64],
                det_f32_bytes(d_inner * dt_rank, s + 0.6),
            ));
            owned.push((
                format!("{p}.mixer.dt_proj.bias"),
                vec![d_inner as u64],
                det_f32_bytes(d_inner, s + 0.7),
            ));
            owned.push((
                format!("{p}.mixer.A_log"),
                vec![d_inner as u64, d_state as u64],
                det_f32_bytes(d_inner * d_state, s + 0.8),
            ));
            owned.push((format!("{p}.mixer.D"), vec![d_inner as u64], ones(d_inner)));
            owned.push((
                format!("{p}.mixer.out_proj.weight"),
                vec![d_model as u64, d_inner as u64],
                det_f32_bytes(d_model * d_inner, s + 0.9),
            ));
        }

        let tmp = NamedTempFile::new().unwrap();
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        write_bssm_file(tmp.path(), &cfg, &inputs).unwrap();
        tmp
    }

    fn assert_cpu_cuda_parity(path: &std::path::Path, tol: f32) {
        let f_cpu = BssmFile::open(path, true).unwrap();
        let f_gpu = BssmFile::open(path, false).unwrap();
        let mut cpu = MambaModel::from_bssm(f_cpu).unwrap();
        let mut gpu = CudaMambaModel::from_bssm(&f_gpu).unwrap();

        assert_eq!(gpu.vram_arena_bytes(), cpu.arena().memory_bytes());

        for &tok in &[3u32, 17, 5, 42, 3] {
            let l_cpu = cpu.forward_token(tok).unwrap().to_vec();
            let l_gpu = gpu.forward_token(tok).unwrap().to_vec();
            let max_diff = l_cpu
                .iter()
                .zip(l_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < tol,
                "CPU vs CUDA logit mismatch for tok={tok}: max_diff={max_diff} (tol={tol})"
            );
        }

        // Verify deterministic reset on GPU
        cpu.reset();
        gpu.reset().unwrap();
        let l_cpu_r = cpu.forward_token(3).unwrap().to_vec();
        let l_gpu_r = gpu.forward_token(3).unwrap().to_vec();
        let diff_r = l_cpu_r
            .iter()
            .zip(l_gpu_r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_r < tol, "post-reset parity mismatch: {diff_r}");
    }

    #[test]
    fn cuda_megakernel_exact_parity_f32_q8_0_q4_0_and_reversible() {
        let info = cuda_device_info().unwrap();
        assert!(!info.name.is_empty());
        assert!(info.total_vram_bytes > 0);

        // 1. Standard Mamba2 in F32, Q8_0, and Q4_0
        let f32_m2 = build_test_model(ModelArch::Mamba2);
        let q8_m2 = NamedTempFile::new().unwrap();
        let q4_m2 = NamedTempFile::new().unwrap();
        quantize_bssm_file(f32_m2.path(), q8_m2.path(), DType::Q8_0).unwrap();
        quantize_bssm_file(f32_m2.path(), q4_m2.path(), DType::Q4_0).unwrap();

        assert_cpu_cuda_parity(f32_m2.path(), 1e-4);
        assert_cpu_cuda_parity(q8_m2.path(), 1e-4);
        assert_cpu_cuda_parity(q4_m2.path(), 1e-4);

        // 2. ReversibleMamba2 in Q4_0
        let f32_rev = build_test_model(ModelArch::ReversibleMamba2);
        let q4_rev = NamedTempFile::new().unwrap();
        quantize_bssm_file(f32_rev.path(), q4_rev.path(), DType::Q4_0).unwrap();
        assert_cpu_cuda_parity(q4_rev.path(), 1e-4);

        // 3. Pinned host memory + async H2D/D2H roundtrip (Phase 4 primitives)
        let mut pinned_src = CudaPinnedBuffer::alloc(4096).unwrap();
        for (i, b) in pinned_src.as_mut_slice().iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) & 0xFF) as u8;
        }
        let mut dev = CudaDeviceBuffer::alloc(4096).unwrap();
        let mut pinned_dst = CudaPinnedBuffer::alloc(4096).unwrap();
        let stream = CudaStream::new().unwrap();
        stream.copy_h2d_async(&mut dev, pinned_src.as_slice()).unwrap();
        stream.copy_d2h_async(pinned_dst.as_mut_slice(), &dev).unwrap();
        stream.sync().unwrap();
        assert_eq!(pinned_src.as_slice(), pinned_dst.as_slice());
    }
}
