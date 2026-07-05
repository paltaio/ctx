//! Shared shim plumbing for live sandbox tests: building the static musl
//! shim and the address its in-sandbox net bridge listens on.

use std::path::{Path, PathBuf};

/// Where the shim's net bridge listens inside the sandbox.
pub(crate) const BRIDGE_PROXY_URL: &str = "http://127.0.0.1:18080";

/// Builds the static musl shim and returns its path.
pub(crate) fn build_shim() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = std::process::Command::new(cargo)
        .current_dir(&root)
        .args([
            "build",
            "-p",
            "ctx-shim",
            "--release",
            "--target",
            "x86_64-unknown-linux-musl",
        ])
        .status()
        .expect("cargo should run");
    assert!(status.success(), "the musl shim build should succeed");
    root.join("target/x86_64-unknown-linux-musl/release/ctx-shim")
        .canonicalize()
        .expect("the shim binary should exist")
}
