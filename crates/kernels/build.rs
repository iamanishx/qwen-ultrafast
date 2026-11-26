//! Compiles every `cu/*.cu` to a cubin with nvcc and embeds the results.
//!
//! `NVCC` selects the compiler (default `/usr/local/cuda/bin/nvcc`), `QUF_SM` the target
//! (default `sm_100a`, i.e. B200). With `QUF_SKIP_NVCC=1` empty cubins are embedded so the
//! Rust code can be type-checked on a machine without the CUDA toolkit.
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let arch = env::var("QUF_SM").unwrap_or_else(|_| "sm_100a".into());
    let skip = env::var("QUF_SKIP_NVCC").is_ok_and(|v| v == "1");
    for var in ["NVCC", "QUF_SM", "QUF_SKIP_NVCC"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=cu");

    let mut sources: Vec<PathBuf> = fs::read_dir("cu")
        .unwrap()
        .map(|e| e.unwrap().path())
        .inspect(|p| println!("cargo:rerun-if-changed={}", p.display()))
        .filter(|p| p.extension().is_some_and(|e| e == "cu"))
        .collect();
    sources.sort();

    let mut children = Vec::new();
    let mut entries = Vec::new();
    for src in &sources {
        let stem = src.file_stem().unwrap().to_str().unwrap().to_string();
        let cubin = out.join(format!("{stem}.cubin"));
        if skip {
            fs::write(&cubin, b"").unwrap();
        } else {
            let child = Command::new(&nvcc)
                .arg(format!("-arch={arch}"))
                // Blocks have 1024 threads and an SM 65536 registers: 64 per thread at most.
                .args(["-cubin", "-O3", "-std=c++17", "-Icu", "-diag-suppress", "177", "-maxrregcount=64"])
                .arg(src)
                .arg("-o")
                .arg(&cubin)
                .spawn()
                .unwrap_or_else(|e| panic!("cannot run {nvcc}: {e}"));
            children.push((src.clone(), child));
        }
        entries.push(format!("({stem:?}, include_bytes!({:?}) as &[u8])", cubin.to_str().unwrap()));
    }
    for (src, mut child) in children {
        assert!(child.wait().unwrap().success(), "nvcc failed on {}", src.display());
    }
    fs::write(
        out.join("cubins.rs"),
        format!("pub const CUBINS: &[(&str, &[u8])] = &[{}];\n", entries.join(",\n")),
    )
    .unwrap();
}
