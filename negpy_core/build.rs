//! Builds LibRaw (pinned submodule, unpatched) and NegPy's C++ shim around it.
//!
//! The options match rawpy's LibRaw build (rawpy/setup.py: CMake Release, X3F and 6by9 RPi
//! loaders), so a file this build decodes comes out the same as through rawpy. LibRaw's
//! optional codecs that need a system library (lossy DNG: libjpeg; LCMS colour profiles) are
//! left out: a file that needs one fails here, and the caller falls back to rawpy.

use std::path::{Path, PathBuf};

fn cpp_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            cpp_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "cpp")
            // *_ph.cpp are empty stand-ins for builds without the real code.
            && !p.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_ph"))
        {
            out.push(p);
        }
    }
}

fn main() {
    let libraw = PathBuf::from("third_party/LibRaw");
    let src = libraw.join("src");
    if !src.is_dir() {
        panic!("third_party/LibRaw is empty: run `git submodule update --init`");
    }
    let mut files = Vec::new();
    cpp_files(&src, &mut files);

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include(&libraw)
        .files(&files)
        .file("cpp/negpy_libraw.cpp")
        .define("USE_X3FTOOLS", None)
        .define("USE_6BY9RPI", None)
        .define("NDEBUG", None)
        // LibRaw is noisy under modern warnings; it is third-party code we do not change.
        .warnings(false)
        .opt_level(3);
    if !build.get_compiler().is_like_msvc() {
        build.flag("-fvisibility=hidden").flag("-std=c++11");
    }
    if cfg!(not(target_os = "windows")) {
        // Deflate-compressed DNG, as in rawpy's build (DNGDEFLATECODEC).
        build.define("USE_ZLIB", None);
        println!("cargo:rustc-link-lib=z");
    }
    build.compile("negpy_libraw");

    println!("cargo:rerun-if-changed=cpp/negpy_libraw.cpp");
    println!("cargo:rerun-if-changed=third_party/LibRaw/src");
    println!("cargo:rerun-if-changed=third_party/LibRaw/libraw");
}
