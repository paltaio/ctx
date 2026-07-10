//! Shared plumbing for tests that build the sandbox image or run a
//! pinned engine binary from the engine-bin cache: the dedicated test
//! tag, the repo root anchoring the build context, and machine-shared
//! engine downloads seeded into per-test state dirs.

use std::fs;
use std::path::{Path, PathBuf};

use ctx::image::cache::BinaryCache;

/// The dedicated tag live tests build, so layer cache persists across
/// runs without touching any other image.
pub(crate) const TEST_TAG: &str = "ctx-sandbox-test:latest";

pub(crate) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Ensures the pinned engine binary sits in the machine-shared cache
/// under `target/` (one real download per machine, reused thereafter)
/// and returns that cache.
async fn shared_cache(engine: &str, pin: &str) -> BinaryCache {
    let cache = BinaryCache::new(repo_root().join("target/engine-bin"));
    if !cache.valid(engine, pin).await {
        eprintln!("downloading {engine} {pin} into the shared test cache");
        cache
            .ensure(engine, pin, |line| eprintln!("{line}"))
            .await
            .expect("the shared engine download should succeed");
    }
    cache
}

/// Seeds a test state dir's engine-bin cache with the pinned engine
/// binary, hardlinking from the shared cache where the filesystem
/// allows and copying otherwise.
pub(crate) async fn seed_engine_cache(state_dir: &Path, engine: &str, pin: &str) {
    let shared = shared_cache(engine, pin).await;
    let source = shared.version_dir(engine, pin);
    let target = BinaryCache::new(state_dir).version_dir(engine, pin);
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
