//! Shared plumbing for tests that build the sandbox image: the dedicated
//! test tag and the repo root anchoring the build context.

use std::path::{Path, PathBuf};

/// The dedicated tag live tests build, so layer cache persists across
/// runs without touching any other image.
pub(crate) const TEST_TAG: &str = "ctx-sandbox-test:latest";

pub(crate) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
