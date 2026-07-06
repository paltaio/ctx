//! Shared plumbing for tests that build the sandbox image or run the
//! claude binary from the engine-bin cache: the dedicated test tag, the
//! repo root anchoring the build context, and the machine-shared claude
//! download seeded into per-test state dirs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ctx::image::cache::{BinaryCache, CLAUDE_PIN};

/// The dedicated tag live tests build, so layer cache persists across
/// runs without touching any other image.
pub(crate) const TEST_TAG: &str = "ctx-sandbox-test:latest";

pub(crate) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The pins a live claude session records.
pub(crate) fn claude_pins() -> BTreeMap<String, String> {
    BTreeMap::from([("claude".to_owned(), CLAUDE_PIN.to_owned())])
}

/// Ensures the pinned claude binary sits in the machine-shared cache
/// under `target/` (one real download per machine, reused thereafter)
/// and returns that cache.
async fn shared_claude_cache() -> BinaryCache {
    let cache = BinaryCache::new(repo_root().join("target/engine-bin"));
    if !cache.valid("claude", CLAUDE_PIN).await {
        eprintln!("downloading claude {CLAUDE_PIN} into the shared test cache");
        cache
            .ensure("claude", CLAUDE_PIN, |line| eprintln!("{line}"))
            .await
            .expect("the shared claude download should succeed");
    }
    cache
}

/// Seeds a test state dir's engine-bin cache with the pinned claude
/// binary, hardlinking from the shared cache where the filesystem
/// allows and copying otherwise.
pub(crate) async fn seed_claude_cache(state_dir: &Path) {
    let shared = shared_claude_cache().await;
    let source = shared.version_dir("claude", CLAUDE_PIN);
    let target = BinaryCache::new(state_dir).version_dir("claude", CLAUDE_PIN);
    fs::create_dir_all(&target).expect("the state cache dir should create");
    for entry in fs::read_dir(&source).expect("the shared cache dir should read") {
        let entry = entry.expect("the shared cache entry should read");
        let to = target.join(entry.file_name());
        if to.exists() {
            continue;
        }
        if fs::hard_link(entry.path(), &to).is_err() {
            fs::copy(entry.path(), &to).expect("the cached file should copy");
        }
    }
}
