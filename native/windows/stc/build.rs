use std::{env, path::PathBuf};
fn main() {
    let cuda = PathBuf::from(env::var_os("CUDA_PATH").expect("CUDA_PATH"));
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/stc-test");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    for name in ["stc.lib", "codec.dll.lib"] {
        println!("cargo:rerun-if-changed={}", out.join(name).display());
    }
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib/arm64").display()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    for l in ["stc", "codec.dll", "cudart", "cublas"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
}
