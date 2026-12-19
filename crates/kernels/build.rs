use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=LIU_CUDA_ARCH");
    let arch = env::var("LIU_CUDA_ARCH").unwrap_or_else(|_| "sm_120".into());
    let sm = arch.strip_prefix("sm_").and_then(|s| s.parse::<u16>().ok());
    assert!(
        sm.is_some_and(|n| n >= 80 && arch == format!("sm_{n}")),
        "LIU_CUDA_ARCH must be a BF16 CUDA target such as sm_89 or sm_120"
    );
    println!("cargo:rerun-if-changed=cu");
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(cuda.join("bin/nvcc"))
        .args([
            "--lib",
            &format!("-arch={arch}"),
            "-O3",
            "-Xcompiler=-fPIC",
            "cu/ops.cu",
            "cu/sampling.cu",
            "cu/embedding.cu",
            "cu/attention.cu",
            "-o",
        ])
        .arg(out.join("libgemma.a"))
        .status()
        .expect("nvcc is required");
    assert!(status.success(), "CUDA compilation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=gemma");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
