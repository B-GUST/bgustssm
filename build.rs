use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.h");
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.c");
    println!("cargo:rerun-if-changed=kernels/mamba_step.h");
    println!("cargo:rerun-if-changed=kernels/mamba_step.cu");
    println!("cargo:rerun-if-env-changed=BGUSTSSM_PORTABLE");
    println!("cargo:rerun-if-env-changed=BGUSTSSM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let mut build = cc::Build::new();
    build
        .file("kernels/ssm_kernels.c")
        .include("kernels")
        .std("c11")
        .opt_level(3)
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Werror");

    // Enable host SIMD (AVX-512 / AVX2 / FMA on x86_64) unless portable build requested.
    if env::var("BGUSTSSM_PORTABLE").as_deref() != Ok("1") {
        build.flag_if_supported("-march=native");
    }

    build.compile("bgustssm_kernels");

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        compile_cuda_megakernel();
    }
}

fn find_cuda_root() -> PathBuf {
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(key) {
            let p = PathBuf::from(val);
            if p.join("bin/nvcc").exists() {
                return p;
            }
        }
    }
    for candidate in ["/opt/cuda", "/usr/local/cuda"] {
        let p = PathBuf::from(candidate);
        if p.join("bin/nvcc").exists() {
            return p;
        }
    }
    panic!(
        "CUDA feature enabled, but nvcc was not found in CUDA_HOME, CUDA_PATH, /opt/cuda, or /usr/local/cuda"
    );
}

fn compile_cuda_megakernel() {
    let cuda_root = find_cuda_root();
    let nvcc = cuda_root.join("bin/nvcc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let obj_path = out_dir.join("mamba_step.o");
    let lib_path = out_dir.join("libbgustssm_cuda.a");
    let arch = env::var("BGUSTSSM_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    let status = Command::new(&nvcc)
        .arg("-c")
        .arg("kernels/mamba_step.cu")
        .arg("-o")
        .arg(&obj_path)
        .arg("-Ikernels")
        .arg("-O3")
        .arg("-std=c++17")
        .arg(format!("-arch={arch}"))
        .arg("-Xcompiler")
        .arg("-fPIC")
        .status()
        .expect("failed to invoke nvcc");
    assert!(status.success(), "nvcc failed to compile kernels/mamba_step.cu");

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed to create libbgustssm_cuda.a");

    let lib64 = cuda_root.join("lib64");
    let lib_dir = if lib64.exists() {
        lib64
    } else {
        cuda_root.join("lib")
    };
    assert!(
        Path::new(&lib_dir).exists(),
        "CUDA library directory not found under {}",
        cuda_root.display()
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bgustssm_cuda");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
