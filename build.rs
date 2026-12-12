//! Build script: ICU bindings for the tokenizer (macOS system `libicucore`) and the
//! mlx-c link flags (Metal GPU kernels).
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if os != "macos" || arch != "aarch64" {
        panic!("cenu-moe currently supports Apple silicon macOS only (Metal via mlx-c)");
    }
    icu();
    mlx();
}

/// The tokenizer uses ICU (NFC normalisation and the pre-tokenizer regex) from the system.
fn icu() {
    println!("cargo:rustc-link-lib=icucore");
    let functions = [
        ("unorm2_getNFCInstance", "e: *mut i32", "P"),
        ("unorm2_normalize", "n: P, src: *const u16, len: i32, dst: *mut u16, cap: i32, e: *mut i32", "i32"),
        ("uregex_open", "p: *const u16, len: i32, flags: u32, parse: P, e: *mut i32", "P"),
        ("uregex_setText", "r: P, s: *const u16, len: i32, e: *mut i32", "()"),
        ("uregex_findNext", "r: P, e: *mut i32", "i8"),
        ("uregex_start", "r: P, g: i32, e: *mut i32", "i32"),
        ("uregex_end", "r: P, g: i32, e: *mut i32", "i32"),
        ("uregex_close", "r: P", "()"),
    ];
    let mut code = String::from("extern \"C\" {\n");
    for (name, args, ret) in functions {
        code.push_str(&format!("    #[link_name = \"{name}\"]\n    fn {name}({args}) -> {ret};\n"));
    }
    code.push_str("}\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("icu.rs");
    fs::write(out, code).expect("write ICU bindings");
}

/// Links mlx-c (default: Homebrew, `brew install mlx-c`; override with MLX_C_PREFIX) and checks
/// that its headers match the FFI declarations in src/gpu.rs.
fn mlx() {
    println!("cargo:rerun-if-env-changed=MLX_C_PREFIX");
    let prefix = PathBuf::from(env::var_os("MLX_C_PREFIX").unwrap_or_else(|| "/opt/homebrew/opt/mlx-c".into()));
    let includes = prefix.join("include");
    let lib = prefix.join("lib");
    println!("cargo:rerun-if-changed=scripts/mlx-abi.c");
    assert!(lib.join("libmlxc.dylib").is_file(), "mlx-c not found: `brew install mlx-c` or set MLX_C_PREFIX");
    let checked = Command::new("clang").arg("-fsyntax-only").arg("-I").arg(includes).arg("scripts/mlx-abi.c").status().expect("run clang for the mlx-c header check");
    assert!(checked.success(), "mlx-c headers do not match the FFI contract (scripts/mlx-abi.c)");
    // mlx links libpng from Homebrew; make it findable when present.
    let png = PathBuf::from(env::var("LIBPNG_PREFIX").unwrap_or_else(|_| "/opt/homebrew/opt/libpng".into())).join("lib");
    if png.is_dir() {
        println!("cargo:rustc-link-search=native={}", png.display());
    }
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlxc");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
