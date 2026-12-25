//! Shared shim plumbing for live sandbox tests: building the static musl
//! binaries that run in a sandbox and the address the shim's net bridge
//! listens on.

use std::path::{Path, PathBuf};

/// Where the shim's net bridge listens inside the sandbox.
pub(crate) const BRIDGE_PROXY_URL: &str = "http://127.0.0.1:18080";

/// Builds the static musl shim and returns its path.
pub(crate) fn build_shim() -> PathBuf {
    build_static("ctx-shim")
}

/// Builds one of the workspace's binaries for musl and returns its path.
pub(crate) fn build_static(package: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = std::process::Command::new(cargo)
        .current_dir(&root)
        .args([
            "build",
            "-p",
            package,
            "--release",
            "--target",
            "x86_64-unknown-linux-musl",
        ])
        .status()
        .expect("cargo should run");
    assert!(status.success(), "the musl {package} build should succeed");
    root.join("target/x86_64-unknown-linux-musl/release")
        .join(package)
        .canonicalize()
        .expect("the binary should exist")
}
