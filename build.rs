fn main() {
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.h");
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.c");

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
    if std::env::var("BGUSTSSM_PORTABLE").as_deref() != Ok("1") {
        build.flag_if_supported("-march=native");
    }

    build.compile("bgustssm_kernels");
}
