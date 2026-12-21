fn main() {
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.h");
    println!("cargo:rerun-if-changed=kernels/ssm_kernels.c");

    cc::Build::new()
        .file("kernels/ssm_kernels.c")
        .include("kernels")
        .std("c11")
        .opt_level(3)
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Werror")
        .compile("bgustssm_kernels");
}
