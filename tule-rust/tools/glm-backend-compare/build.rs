use std::{env, path::PathBuf, process::Command};
fn main() {
    let root = PathBuf::from(env::var("LLAMA_ROOT").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("setup.o");
    assert!(Command::new("cc")
        .args(["-O2", "-fPIC", "-c", "setup.c", "-o"])
        .arg(&obj)
        .arg("-I")
        .arg(root.join("include"))
        .arg("-I")
        .arg(root.join("ggml/include"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new("ar")
        .arg("rcs")
        .arg(out.join("libsetup.a"))
        .arg(obj)
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("build-vulkan/bin").display()
    );
    println!("cargo:rustc-link-lib=static=setup");
    for s in ["llama", "ggml", "ggml-base"] {
        println!("cargo:rustc-link-lib={s}");
    }
    println!("cargo:rerun-if-changed=setup.c");
    println!("cargo:rerun-if-env-changed=LLAMA_ROOT");
    for header in ["include/llama.h", "ggml/include/ggml-backend.h"] {
        println!("cargo:rerun-if-changed={}", root.join(header).display());
    }
}
