//! Safe Rust wrappers over the pure C11 SSM & Reversible kernels.
//!
//! Boundary discipline: all slice lengths are validated in Rust before
//! crossing the `extern "C"` FFI boundary.

use crate::format::DType;
use crate::quant::{IQ4_XS_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K};
use anyhow::{bail, ensure, Result};
use std::ffi::{c_void, CStr};
use std::os::raw::c_char;

extern "C" {
    fn bssm_simd_backend_name() -> *const c_char;
    fn bssm_prefetch_mmap(ptr: *const c_void, len: usize);
    fn bssm_release_idle_mmap(ptr: *const c_void, len: usize, aggressive: std::os::raw::c_int);
    fn bssm_rmsnorm_f32(out: *mut f32, x: *const f32, weight: *const f32, n: usize, eps: f32);
    fn bssm_matvec_f32(out: *mut f32, weight: *const f32, x: *const f32, rows: usize, cols: usize);
    fn bssm_matvec_q8_0_f32(
        out: *mut f32,
        weight_q8: *const u8,
        x: *const f32,
        rows: usize,
        cols: usize,
    );
    fn bssm_matvec_q4_0_f32(
        out: *mut f32,
        weight_q4: *const u8,
        x: *const f32,
        rows: usize,
        cols: usize,
    );
    fn bssm_matvec_iq4_xs_f32(
        out: *mut f32,
        weight_iq4: *const u8,
        x: *const f32,
        rows: usize,
        cols: usize,
    );
    fn bssm_dequant_row_q8_0(out: *mut f32, row_q8: *const u8, cols: usize);
    fn bssm_dequant_row_q4_0(out: *mut f32, row_q4: *const u8, cols: usize);
    fn bssm_dequant_row_iq4_xs(out: *mut f32, row_iq4: *const u8, cols: usize);
    fn bssm_silu_f32(out: *mut f32, x: *const f32, n: usize);
    fn bssm_conv1d_step_f32(
        out: *mut f32,
        conv_state: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        d_inner: usize,
        d_conv: usize,
    );
    fn bssm_mamba_scan_step_f32(
        y: *mut f32,
        ssm_state: *mut f32,
        x: *const f32,
        dt_raw: *const f32,
        a_log: *const f32,
        b: *const f32,
        c: *const f32,
        d_skip: *const f32,
        d_inner: usize,
        d_state: usize,
    );
    fn bssm_reversible_couple_f32(
        y1: *mut f32,
        y2: *mut f32,
        x1: *const f32,
        x2: *const f32,
        f_x2: *const f32,
        g_y1: *const f32,
        half_dim: usize,
    );
    fn bssm_reversible_uncouple_f32(
        x1: *mut f32,
        x2: *mut f32,
        y1: *const f32,
        y2: *const f32,
        f_x2: *const f32,
        g_y1: *const f32,
        half_dim: usize,
    );
    fn bssm_rope_neox_f32(
        x: *mut f32,
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        rope_theta: f32,
    );
    fn bssm_gqa_swa_step_f32(
        out: *mut f32,
        k_ring: *mut f32,
        v_ring: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window_size: usize,
        pos: usize,
    );
}

/// Active C11 SIMD backend compiled into the kernel library (`"avx512"`, `"avx2"`, or `"scalar"`).
pub fn simd_backend_name() -> &'static str {
    unsafe { CStr::from_ptr(bssm_simd_backend_name()) }
        .to_str()
        .unwrap_or("unknown")
}

/// Issue an asynchronous OS page-cache prefetch hint (`madvise(MADV_WILLNEED)`)
/// for a zero-copy `mmap` weight slab (used by Colibri-MoE speculative next-layer prefetch).
pub fn prefetch_mmap_slice(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    unsafe { bssm_prefetch_mmap(bytes.as_ptr() as *const c_void, bytes.len()) };
}

/// Advise the OS page cache to demote (`MADV_COLD`) or drop (`MADV_DONTNEED`, when
/// `aggressive == true`) idle read-only `.bssm` `mmap` weight pages to reclaim host RAM.
pub fn release_idle_mmap_slice(bytes: &[u8], aggressive: bool) {
    if bytes.is_empty() {
        return;
    }
    unsafe {
        bssm_release_idle_mmap(
            bytes.as_ptr() as *const c_void,
            bytes.len(),
            std::os::raw::c_int::from(aggressive),
        )
    };
}

pub fn rmsnorm_f32(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) -> Result<()> {
    let n = x.len();
    ensure!(out.len() == n && weight.len() == n, "rmsnorm_f32 length mismatch");
    unsafe { bssm_rmsnorm_f32(out.as_mut_ptr(), x.as_ptr(), weight.as_ptr(), n, eps) };
    Ok(())
}

pub fn matvec_f32(out: &mut [f32], weight: &[f32], x: &[f32], rows: usize, cols: usize) -> Result<()> {
    ensure!(out.len() == rows, "matvec_f32 out length != rows");
    ensure!(x.len() == cols, "matvec_f32 x length != cols");
    ensure!(weight.len() == rows * cols, "matvec_f32 weight length != rows * cols");
    let pool = matvec_pool();
    if pool.threads > 1 && rows >= 256 && rows.saturating_mul(cols) >= 131_072 {
        pool.run_f32(out, weight, x, rows, cols);
    } else {
        unsafe { bssm_matvec_f32(out.as_mut_ptr(), weight.as_ptr(), x.as_ptr(), rows, cols) };
    }
    Ok(())
}

/// On-the-fly quantized SIMD GEMV for `Q8_0`, `Q4_0`, or `IQ4_XS` weights (multi-core AVX-512/AVX2).
pub fn matvec_quant_f32(
    dtype: DType,
    out: &mut [f32],
    weight: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let (block_elems, block_bytes, kernel): (
        usize,
        usize,
        unsafe extern "C" fn(*mut f32, *const u8, *const f32, usize, usize),
    ) = match dtype {
        DType::Q8_0 => (QK, Q8_0_BLOCK_BYTES, bssm_matvec_q8_0_f32),
        DType::Q4_0 => (QK, Q4_0_BLOCK_BYTES, bssm_matvec_q4_0_f32),
        DType::Iq4Xs => (QK_K, IQ4_XS_BLOCK_BYTES, bssm_matvec_iq4_xs_f32),
        other => bail!("matvec_quant_f32 does not support {:?}", other),
    };
    ensure!(
        cols.is_multiple_of(block_elems),
        "quantized matvec cols ({cols}) must be multiple of {block_elems}"
    );
    ensure!(out.len() == rows && x.len() == cols, "quantized matvec io mismatch");
    let row_bytes = (cols / block_elems) * block_bytes;
    let expected = rows * row_bytes;
    ensure!(weight.len() == expected, "quantized matvec weight bytes mismatch");
    let pool = matvec_pool();
    if pool.threads > 1 && rows >= 256 && rows.saturating_mul(cols) >= 131_072 {
        pool.run_quant(kernel, out, weight, x, rows, cols, row_bytes);
    } else {
        unsafe { kernel(out.as_mut_ptr(), weight.as_ptr(), x.as_ptr(), rows, cols) };
    }
    Ok(())
}

/// Zero-dependency persistent worker threadpool for saturating host DDR5 bandwidth
/// across multi-core AVX-512/AVX2 during CPU / heterogeneous split inference.
#[derive(Clone, Copy)]
enum MatvecJobKind {
    F32 {
        out: usize,
        weight: usize,
        x: usize,
        rows: usize,
        cols: usize,
    },
    Quant {
        kernel: unsafe extern "C" fn(*mut f32, *const u8, *const f32, usize, usize),
        out: usize,
        weight: usize,
        x: usize,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
}

struct PoolState {
    gen: u64,
    job: Option<MatvecJobKind>,
}

struct MatvecPool {
    threads: usize,
    state: std::sync::Arc<(std::sync::Mutex<PoolState>, std::sync::Condvar)>,
    remaining: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    run_lock: std::sync::Mutex<()>,
}

fn matvec_pool() -> &'static MatvecPool {
    static POOL: std::sync::OnceLock<MatvecPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(4);
        let threads = std::env::var("BGUST_CPU_CORES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 32))
            .unwrap_or(default_threads);

        let state = std::sync::Arc::new((
            std::sync::Mutex::new(PoolState { gen: 0, job: None }),
            std::sync::Condvar::new(),
        ));
        let remaining = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        for worker_idx in 1..threads {
            let st = std::sync::Arc::clone(&state);
            let rem = std::sync::Arc::clone(&remaining);
            let _ = std::thread::Builder::new()
                .name(format!("bgustssm-cpu-{worker_idx}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let job = {
                            let (lock, cv) = &*st;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.gen == seen_gen {
                                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            seen_gen = guard.gen;
                            guard.job
                        };
                        if let Some(j) = job {
                            execute_chunk(j, worker_idx, threads);
                        }
                        rem.fetch_sub(1, std::sync::atomic::Ordering::Release);
                    }
                });
        }

        MatvecPool {
            threads,
            state,
            remaining,
            run_lock: std::sync::Mutex::new(()),
        }
    })
}

#[inline]
fn execute_chunk(job: MatvecJobKind, tid: usize, threads: usize) {
    match job {
        MatvecJobKind::F32 {
            out,
            weight,
            x,
            rows,
            cols,
        } => {
            let chunk = rows.div_ceil(threads);
            let r0 = (tid * chunk).min(rows);
            let r1 = (r0 + chunk).min(rows);
            if r0 < r1 {
                unsafe {
                    bssm_matvec_f32(
                        (out as *mut f32).add(r0),
                        (weight as *const f32).add(r0 * cols),
                        x as *const f32,
                        r1 - r0,
                        cols,
                    );
                }
            }
        }
        MatvecJobKind::Quant {
            kernel,
            out,
            weight,
            x,
            rows,
            cols,
            row_bytes,
        } => {
            let chunk = rows.div_ceil(threads);
            let r0 = (tid * chunk).min(rows);
            let r1 = (r0 + chunk).min(rows);
            if r0 < r1 {
                unsafe {
                    kernel(
                        (out as *mut f32).add(r0),
                        (weight as *const u8).add(r0 * row_bytes),
                        x as *const f32,
                        r1 - r0,
                        cols,
                    );
                }
            }
        }
    }
}

impl MatvecPool {
    fn dispatch(&self, job: MatvecJobKind) {
        let _serial = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let workers = self.threads - 1;
        self.remaining
            .store(workers, std::sync::atomic::Ordering::Release);
        {
            let (lock, cv) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.job = Some(job);
            guard.gen = guard.gen.wrapping_add(1);
            cv.notify_all();
        }
        execute_chunk(job, 0, self.threads);
        while self.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }

    fn run_f32(&self, out: &mut [f32], weight: &[f32], x: &[f32], rows: usize, cols: usize) {
        self.dispatch(MatvecJobKind::F32 {
            out: out.as_mut_ptr() as usize,
            weight: weight.as_ptr() as usize,
            x: x.as_ptr() as usize,
            rows,
            cols,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn run_quant(
        &self,
        kernel: unsafe extern "C" fn(*mut f32, *const u8, *const f32, usize, usize),
        out: &mut [f32],
        weight: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
        row_bytes: usize,
    ) {
        self.dispatch(MatvecJobKind::Quant {
            kernel,
            out: out.as_mut_ptr() as usize,
            weight: weight.as_ptr() as usize,
            x: x.as_ptr() as usize,
            rows,
            cols,
            row_bytes,
        });
    }
}

/// Dequantize a single `Q8_0`, `Q4_0`, or `IQ4_XS` row into `out`.
pub fn dequant_row_f32(dtype: DType, out: &mut [f32], row_bytes: &[u8]) -> Result<()> {
    let (block_elems, block_bytes, kernel): (
        usize,
        usize,
        unsafe extern "C" fn(*mut f32, *const u8, usize),
    ) = match dtype {
        DType::Q8_0 => (QK, Q8_0_BLOCK_BYTES, bssm_dequant_row_q8_0),
        DType::Q4_0 => (QK, Q4_0_BLOCK_BYTES, bssm_dequant_row_q4_0),
        DType::Iq4Xs => (QK_K, IQ4_XS_BLOCK_BYTES, bssm_dequant_row_iq4_xs),
        other => bail!("dequant_row_f32 does not support {:?}", other),
    };
    let cols = out.len();
    ensure!(
        cols.is_multiple_of(block_elems),
        "dequant row cols ({cols}) must be multiple of {block_elems}"
    );
    ensure!(
        row_bytes.len() == (cols / block_elems) * block_bytes,
        "dequant row byte length mismatch"
    );
    unsafe { kernel(out.as_mut_ptr(), row_bytes.as_ptr(), cols) };
    Ok(())
}

pub fn silu_f32(out: &mut [f32], x: &[f32]) -> Result<()> {
    ensure!(out.len() == x.len(), "silu_f32 length mismatch");
    unsafe { bssm_silu_f32(out.as_mut_ptr(), x.as_ptr(), x.len()) };
    Ok(())
}

pub fn conv1d_step_f32(
    out: &mut [f32],
    conv_state: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    d_inner: usize,
    d_conv: usize,
) -> Result<()> {
    ensure!(d_conv >= 2, "d_conv must be >= 2");
    ensure!(out.len() == d_inner && x.len() == d_inner, "conv1d_step_f32 io length mismatch");
    ensure!(
        conv_state.len() == d_inner * (d_conv - 1),
        "conv1d_step_f32 conv_state length mismatch"
    );
    ensure!(weight.len() == d_inner * d_conv, "conv1d_step_f32 weight length mismatch");
    let bias_ptr = match bias {
        Some(b) => {
            ensure!(b.len() == d_inner, "conv1d_step_f32 bias length mismatch");
            b.as_ptr()
        }
        None => std::ptr::null(),
    };
    unsafe {
        bssm_conv1d_step_f32(
            out.as_mut_ptr(),
            conv_state.as_mut_ptr(),
            x.as_ptr(),
            weight.as_ptr(),
            bias_ptr,
            d_inner,
            d_conv,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn mamba_scan_step_f32(
    y: &mut [f32],
    ssm_state: &mut [f32],
    x: &[f32],
    dt_raw: &[f32],
    a_log: &[f32],
    b: &[f32],
    c: &[f32],
    d_skip: Option<&[f32]>,
    d_inner: usize,
    d_state: usize,
) -> Result<()> {
    ensure!(
        y.len() == d_inner && x.len() == d_inner && dt_raw.len() == d_inner,
        "mamba_scan_step_f32 d_inner length mismatch"
    );
    ensure!(
        ssm_state.len() == d_inner * d_state && a_log.len() == d_inner * d_state,
        "mamba_scan_step_f32 state/a_log length mismatch"
    );
    ensure!(
        b.len() == d_state && c.len() == d_state,
        "mamba_scan_step_f32 b/c length mismatch"
    );
    let d_ptr = match d_skip {
        Some(d) => {
            ensure!(d.len() == d_inner, "mamba_scan_step_f32 d_skip length mismatch");
            d.as_ptr()
        }
        None => std::ptr::null(),
    };
    unsafe {
        bssm_mamba_scan_step_f32(
            y.as_mut_ptr(),
            ssm_state.as_mut_ptr(),
            x.as_ptr(),
            dt_raw.as_ptr(),
            a_log.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            d_ptr,
            d_inner,
            d_state,
        );
    }
    Ok(())
}

pub fn reversible_couple_f32(
    y1: &mut [f32],
    y2: &mut [f32],
    x1: &[f32],
    x2: &[f32],
    f_x2: &[f32],
    g_y1: &[f32],
) -> Result<()> {
    let n = x1.len();
    ensure!(
        y1.len() == n && y2.len() == n && x2.len() == n && f_x2.len() == n && g_y1.len() == n,
        "reversible_couple_f32 length mismatch"
    );
    unsafe {
        bssm_reversible_couple_f32(
            y1.as_mut_ptr(),
            y2.as_mut_ptr(),
            x1.as_ptr(),
            x2.as_ptr(),
            f_x2.as_ptr(),
            g_y1.as_ptr(),
            n,
        );
    }
    Ok(())
}

/// Apply exact HF NeoX-style RoPE in-place to `x` of shape `[n_heads, head_dim]`.
pub fn rope_neox_f32(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
) -> Result<()> {
    ensure!(n_heads >= 1 && head_dim >= 2 && head_dim.is_multiple_of(2), "invalid RoPE dims");
    ensure!(x.len() == n_heads * head_dim, "rope_neox_f32 length mismatch");
    ensure!(rope_theta > 0.0 && rope_theta.is_finite(), "invalid rope_theta");
    unsafe { bssm_rope_neox_f32(x.as_mut_ptr(), n_heads, head_dim, pos, rope_theta) };
    Ok(())
}

/// Bounded O(1) Grouped-Query Sliding-Window Attention decode step.
#[allow(clippy::too_many_arguments)]
pub fn gqa_swa_step_f32(
    out: &mut [f32],
    k_ring: &mut [f32],
    v_ring: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window_size: usize,
    pos: usize,
) -> Result<()> {
    ensure!(
        n_heads >= 1 && n_kv_heads >= 1 && n_heads.is_multiple_of(n_kv_heads),
        "gqa_swa_step_f32 invalid GQA head counts ({n_heads}/{n_kv_heads})"
    );
    ensure!(head_dim >= 2 && window_size >= 1, "gqa_swa_step_f32 invalid head_dim/window_size");
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let ring_len = window_size * kv_dim;
    ensure!(out.len() == q_dim && q.len() == q_dim, "gqa_swa_step_f32 q/out length mismatch");
    ensure!(k.len() == kv_dim && v.len() == kv_dim, "gqa_swa_step_f32 k/v length mismatch");
    ensure!(
        k_ring.len() == ring_len && v_ring.len() == ring_len,
        "gqa_swa_step_f32 ring buffer length mismatch"
    );
    unsafe {
        bssm_gqa_swa_step_f32(
            out.as_mut_ptr(),
            k_ring.as_mut_ptr(),
            v_ring.as_mut_ptr(),
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            n_heads,
            n_kv_heads,
            head_dim,
            window_size,
            pos,
        );
    }
    Ok(())
}

pub fn reversible_uncouple_f32(
    x1: &mut [f32],
    x2: &mut [f32],
    y1: &[f32],
    y2: &[f32],
    f_x2: &[f32],
    g_y1: &[f32],
) -> Result<()> {
    let n = y1.len();
    ensure!(
        x1.len() == n && x2.len() == n && y2.len() == n && f_x2.len() == n && g_y1.len() == n,
        "reversible_uncouple_f32 length mismatch"
    );
    unsafe {
        bssm_reversible_uncouple_f32(
            x1.as_mut_ptr(),
            x2.as_mut_ptr(),
            y1.as_ptr(),
            y2.as_ptr(),
            f_x2.as_ptr(),
            g_y1.as_ptr(),
            n,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "mismatch at index {i}: got {x}, expected {y} (tol={tol})"
            );
        }
    }

    #[test]
    fn c11_rmsnorm_matches_reference() {
        let x = [1.0f32, -2.0, 3.0, -4.0];
        let w = [1.0f32, 0.5, 2.0, 1.5];
        let mut out = [0.0f32; 4];
        rmsnorm_f32(&mut out, &x, &w, 1e-5).unwrap();

        let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f32 + 1e-5).sqrt();
        let expected: Vec<f32> = x.iter().zip(w.iter()).map(|(a, b)| a / rms * b).collect();
        assert_close(&out, &expected, 1e-6);
    }

    #[test]
    fn c11_conv1d_causal_step_tracks_window_exact() {
        // 1 channel, d_conv = 4, weights = [1, 2, 3, 4], bias = 0.5
        let w = [1.0f32, 2.0, 3.0, 4.0];
        let bias = [0.5f32];
        let mut state = [0.0f32; 3];
        let mut out = [0.0f32; 1];

        // Sequence: [1.0, 2.0, 3.0, 4.0]
        // t=0: [0,0,0,1] . [1,2,3,4] + 0.5 = 4.5
        conv1d_step_f32(&mut out, &mut state, &[1.0], &w, Some(&bias), 1, 4).unwrap();
        assert_close(&out, &[4.5], 1e-6);

        // t=1: [0,0,1,2] . [1,2,3,4] + 0.5 = 3 + 8 + 0.5 = 11.5
        conv1d_step_f32(&mut out, &mut state, &[2.0], &w, Some(&bias), 1, 4).unwrap();
        assert_close(&out, &[11.5], 1e-6);

        // t=2: [0,1,2,3] . [1,2,3,4] + 0.5 = 2 + 6 + 12 + 0.5 = 20.5
        conv1d_step_f32(&mut out, &mut state, &[3.0], &w, Some(&bias), 1, 4).unwrap();
        assert_close(&out, &[20.5], 1e-6);

        // t=3: [1,2,3,4] . [1,2,3,4] + 0.5 = 1 + 4 + 9 + 16 + 0.5 = 30.5
        conv1d_step_f32(&mut out, &mut state, &[4.0], &w, Some(&bias), 1, 4).unwrap();
        assert_close(&out, &[30.5], 1e-6);
    }

    #[test]
    fn c11_mamba_scan_step_matches_analytic_recurrence() {
        let d_inner = 2;
        let d_state = 2;
        let mut state = vec![0.0f32; d_inner * d_state];
        let mut y = vec![0.0f32; d_inner];
        let x = [1.0f32, -0.5];
        let dt_raw = [0.0f32, 0.5];
        let a_log = [0.0f32, -0.5, 0.2, -1.0];
        let b = [0.4f32, -0.3];
        let c = [0.7f32, 0.2];
        let d_skip = [1.0f32, 0.5];

        mamba_scan_step_f32(
            &mut y,
            &mut state,
            &x,
            &dt_raw,
            &a_log,
            &b,
            &c,
            Some(&d_skip),
            d_inner,
            d_state,
        )
        .unwrap();

        let mut ref_state = vec![0.0f32; d_inner * d_state];
        let mut ref_y = vec![0.0f32; d_inner];
        for i in 0..d_inner {
            let dt = (1.0 + dt_raw[i].exp()).ln();
            let mut acc = d_skip[i] * x[i];
            for s in 0..d_state {
                let da = (dt * (-a_log[i * d_state + s].exp())).exp();
                let h = da * ref_state[i * d_state + s] + dt * b[s] * x[i];
                ref_state[i * d_state + s] = h;
                acc += h * c[s];
            }
            ref_y[i] = acc;
        }
        assert_close(&y, &ref_y, 1e-6);
        assert_close(&state, &ref_state, 1e-6);
    }

    #[test]
    fn c11_reversible_coupling_is_exact_bijection() {
        let x1 = [1.25f32, -3.5, 0.75, 4.125];
        let x2 = [-0.5f32, 2.0, -1.75, 0.25];
        let f_x2 = [0.1f32, -0.2, 0.3, -0.4];
        let g_y1 = [-0.5f32, 0.6, -0.7, 0.8];

        let mut y1 = [0.0f32; 4];
        let mut y2 = [0.0f32; 4];
        reversible_couple_f32(&mut y1, &mut y2, &x1, &x2, &f_x2, &g_y1).unwrap();

        let mut rec_x1 = [0.0f32; 4];
        let mut rec_x2 = [0.0f32; 4];
        reversible_uncouple_f32(&mut rec_x1, &mut rec_x2, &y1, &y2, &f_x2, &g_y1).unwrap();

        assert_close(&rec_x1, &x1, 1e-6);
        assert_close(&rec_x2, &x2, 1e-6);
    }

    #[test]
    fn c11_simd_q8_0_and_q4_0_matvec_match_dequantized_f32() {
        use crate::quant::{dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0};
        let rows = 4;
        let cols = 64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * 1.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.31).cos()).collect();

        // Q8_0 SIMD GEMV vs dequantized F32 GEMV (exact mathematical parity)
        let q8 = quantize_q8_0(&w).unwrap();
        let w_deq8 = dequantize_q8_0(&q8).unwrap();
        let mut out_q8 = vec![0.0f32; rows];
        let mut out_ref8 = vec![0.0f32; rows];
        matvec_quant_f32(DType::Q8_0, &mut out_q8, &q8, &x, rows, cols).unwrap();
        matvec_f32(&mut out_ref8, &w_deq8, &x, rows, cols).unwrap();
        assert_close(&out_q8, &out_ref8, 1e-4);

        // Q4_0 SIMD GEMV vs dequantized F32 GEMV (exact mathematical parity)
        let q4 = quantize_q4_0(&w).unwrap();
        let w_deq4 = dequantize_q4_0(&q4).unwrap();
        let mut out_q4 = vec![0.0f32; rows];
        let mut out_ref4 = vec![0.0f32; rows];
        matvec_quant_f32(DType::Q4_0, &mut out_q4, &q4, &x, rows, cols).unwrap();
        matvec_f32(&mut out_ref4, &w_deq4, &x, rows, cols).unwrap();
        assert_close(&out_q4, &out_ref4, 1e-4);

        // Row dequant helpers match Rust dequantizers
        let mut row0_q8 = vec![0.0f32; cols];
        dequant_row_f32(
            DType::Q8_0,
            &mut row0_q8,
            &q8[..(cols / QK) * Q8_0_BLOCK_BYTES],
        )
        .unwrap();
        assert_close(&row0_q8, &w_deq8[..cols], 1e-6);

        let mut row0_q4 = vec![0.0f32; cols];
        dequant_row_f32(
            DType::Q4_0,
            &mut row0_q4,
            &q4[..(cols / QK) * Q4_0_BLOCK_BYTES],
        )
        .unwrap();
        assert_close(&row0_q4, &w_deq4[..cols], 1e-6);
    }

    #[test]
    fn c11_simd_iq4_xs_matvec_and_dequant_match_reference() {
        use crate::quant::{dequantize_iq4_xs, quantize_iq4_xs};
        // Exercise both single-thread and multi-core MatvecPool paths (256x512 >= 131_072)
        for &(rows, cols) in &[(4usize, 512usize), (256usize, 512usize)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.13).sin() * 1.2 + ((i as f32) * 0.037).cos() * 0.4)
                .collect();
            let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.29).cos()).collect();

            let iq4 = quantize_iq4_xs(&w).unwrap();
            let w_deq = dequantize_iq4_xs(&iq4).unwrap();
            let mut out_iq4 = vec![0.0f32; rows];
            let mut out_ref = vec![0.0f32; rows];
            matvec_quant_f32(DType::Iq4Xs, &mut out_iq4, &iq4, &x, rows, cols).unwrap();
            matvec_f32(&mut out_ref, &w_deq, &x, rows, cols).unwrap();
            assert_close(&out_iq4, &out_ref, 1e-3);

            let mut row0 = vec![0.0f32; cols];
            dequant_row_f32(
                DType::Iq4Xs,
                &mut row0,
                &iq4[..(cols / QK_K) * IQ4_XS_BLOCK_BYTES],
            )
            .unwrap();
            assert_close(&row0, &w_deq[..cols], 1e-6);
        }
    }
}
