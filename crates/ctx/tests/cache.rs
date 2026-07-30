//! The engine-binary cache against local mock release channels: the
//! atomic publish protocol, checksum verification, corrupt-entry
//! replacement, concurrent fetchers, and the codex and opencode
//! tarball paths.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fmt::Write as _;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::Ordering;

use ctx::image::cache::{BinaryCache, FetchError};
use ctx::wire::ErrorCode;

#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only the release origins")]
mod common_http;
use common_http::{codex_release_origin, opencode_release_origin, release_origin};

const VERSION: &str = "9.9.9";

const CODEX_ASSET: &str = "codex-x86_64-unknown-linux-musl.tar.gz";
const CODEX_ENTRY: &str = "codex-x86_64-unknown-linux-musl";

const OPENCODE_ASSET: &str = "opencode-linux-x64.tar.gz";
const OPENCODE_ENTRY: &str = "opencode";

fn fake_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-claude\n".to_vec()
}

fn codex_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-codex\n".to_vec()
}

fn opencode_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-opencode\n".to_vec()
}

/// A gzipped tarball holding the given entries at mode 0755.
fn tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut builder = tar::Builder::new(gz);
    for (name, contents) in entries {
        let mut header = tar::Header::new_gnu();
        header.set_size(contents.len() as u64);
        header.set_mode(0o755);
        builder.append_data(&mut header, name, *contents).unwrap();
    }
    builder.into_inner().unwrap().finish().unwrap()
}

fn dotfiles(dir: &Path) -> Vec<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with('.'))
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut out = String::new();
    for b in digest.as_ref() {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn cache_against(state: &Path, base_url: &str) -> BinaryCache {
    BinaryCache::new(state).with_base_url("claude", base_url)
}

#[tokio::test]
async fn a_fetch_publishes_the_verified_binary_and_its_sidecar() {
    let binary = fake_binary();
    let (base, _) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let state = tempfile::tempdir().unwrap();
    let cache = cache_against(state.path(), &base);

    let mut progress = Vec::new();
    let dir = cache
        .ensure("claude", VERSION, |line| progress.push(line))
        .await
        .unwrap();
    assert_eq!(dir, state.path().join("image/bin/claude").join(VERSION));
    assert!(cache.valid("claude", VERSION).await);
    assert_eq!(
        fs::read(cache.binary_path("claude", VERSION)).unwrap(),
        binary
    );
    let mode = fs::metadata(cache.binary_path("claude", VERSION))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o755, "the published binary is executable");
    assert!(
        progress.iter().any(|line| line.contains(VERSION)),
        "fetch progress names the version: {progress:?}"
    );
    // No temp file survives the publish.
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_complete_entry_makes_the_fetch_a_no_op() {
    let binary = fake_binary();
    let (base, downloads) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let state = tempfile::tempdir().unwrap();
    let cache = cache_against(state.path(), &base);

    cache.ensure("claude", VERSION, |_| {}).await.unwrap();
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
    cache.ensure("claude", VERSION, |_| {}).await.unwrap();
    assert_eq!(
        downloads.load(Ordering::Relaxed),
        1,
        "a complete entry is not refetched"
    );
}

#[tokio::test]
async fn a_checksum_mismatch_publishes_nothing() {
    let binary = fake_binary();
    let (base, _) = release_origin(VERSION, binary, &sha256_hex(b"something else")).await;
    let state = tempfile::tempdir().unwrap();
    let cache = cache_against(state.path(), &base);

    let err = cache.ensure("claude", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Checksum { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("claude", VERSION).await);
    assert!(!cache.binary_path("claude", VERSION).exists());
}

#[tokio::test]
async fn a_size_corrupted_entry_is_invalid_and_replaced_in_place() {
    let binary = fake_binary();
    let (base, downloads) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let state = tempfile::tempdir().unwrap();
    let cache = cache_against(state.path(), &base);

    cache.ensure("claude", VERSION, |_| {}).await.unwrap();
    let published = cache.binary_path("claude", VERSION);
    fs::write(&published, b"truncated").unwrap();
    assert!(
        !cache.valid("claude", VERSION).await,
        "the size guard flags the corrupt entry"
    );

    let mut progress = Vec::new();
    cache
        .ensure("claude", VERSION, |line| progress.push(line))
        .await
        .unwrap();
    assert_eq!(downloads.load(Ordering::Relaxed), 2);
    assert!(cache.valid("claude", VERSION).await);
    assert_eq!(fs::read(&published).unwrap(), binary);
    assert!(
        progress.iter().any(|line| line.contains("corrupt")),
        "the replacement is reported: {progress:?}"
    );
}

#[tokio::test]
async fn concurrent_fetchers_both_succeed_and_leave_one_valid_entry() {
    let binary = fake_binary();
    let (base, _) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let state = tempfile::tempdir().unwrap();
    // Two independent cache handles over one directory, as two processes
    // sharing a state dir would race.
    let first = cache_against(state.path(), &base);
    let second = cache_against(state.path(), &base);

    let (a, b) = tokio::join!(
        first.ensure("claude", VERSION, |_| {}),
        second.ensure("claude", VERSION, |_| {}),
    );
    a.unwrap();
    b.unwrap();
    assert!(first.valid("claude", VERSION).await);
    assert_eq!(
        fs::read(first.binary_path("claude", VERSION)).unwrap(),
        binary
    );
}

#[tokio::test]
async fn a_version_without_an_upstream_manifest_is_not_found() {
    let binary = fake_binary();
    let (base, _) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let state = tempfile::tempdir().unwrap();
    let cache = cache_against(state.path(), &base);

    let err = cache.ensure("claude", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn an_engine_without_a_channel_is_invalid() {
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path());

    let err = cache.ensure("nope", "1.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::UnknownEngine { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
}

#[tokio::test]
async fn a_codex_fetch_unpacks_the_tarball_and_publishes_the_binary() {
    let binary = codex_binary();
    let tarball = tar_gz(&[(CODEX_ENTRY, &binary)]);
    let digest = sha256_hex(&tarball);
    let (base, downloads, heads) =
        codex_release_origin(VERSION, CODEX_ASSET, tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let mut progress = Vec::new();
    let dir = cache
        .ensure("codex", VERSION, |line| progress.push(line))
        .await
        .unwrap();
    assert_eq!(dir, state.path().join("image/bin/codex").join(VERSION));
    assert!(cache.valid("codex", VERSION).await);
    assert_eq!(
        fs::read(cache.binary_path("codex", VERSION)).unwrap(),
        binary
    );
    let mode = fs::metadata(cache.binary_path("codex", VERSION))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o755, "the published binary is executable");
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
    assert!(
        progress.iter().any(|line| line.contains(VERSION)),
        "fetch progress names the version: {progress:?}"
    );
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

    // The release lookup carries the headers the GitHub API requires.
    let heads = heads.lock().unwrap();
    let api_head = heads
        .iter()
        .find(|head| head.contains("/releases/tags/"))
        .unwrap();
    assert!(
        api_head.to_ascii_lowercase().contains("user-agent:"),
        "the API request names a User-Agent: {api_head}"
    );
    assert!(
        api_head.contains("application/vnd.github+json"),
        "the API request accepts the GitHub media type: {api_head}"
    );
}

#[tokio::test]
async fn a_codex_checksum_mismatch_publishes_nothing() {
    let tarball = tar_gz(&[(CODEX_ENTRY, &codex_binary())]);
    let (base, _, _) = codex_release_origin(
        VERSION,
        CODEX_ASSET,
        tarball,
        &sha256_hex(b"something else"),
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Checksum { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("codex", VERSION).await);
    assert!(!cache.binary_path("codex", VERSION).exists());
}

#[tokio::test]
async fn a_codex_version_without_an_upstream_release_is_not_found() {
    let tarball = tar_gz(&[(CODEX_ENTRY, &codex_binary())]);
    let digest = sha256_hex(&tarball);
    let (base, _, _) = codex_release_origin(VERSION, CODEX_ASSET, tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn a_codex_release_missing_the_linux_asset_is_not_found() {
    let tarball = tar_gz(&[(CODEX_ENTRY, &codex_binary())]);
    let digest = sha256_hex(&tarball);
    let (base, _, _) = codex_release_origin(
        VERSION,
        "codex-aarch64-apple-darwin.tar.gz",
        tarball,
        &digest,
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn a_malformed_codex_tarball_publishes_nothing() {
    let junk = b"not a tarball at all".to_vec();
    let digest = sha256_hex(&junk);
    let (base, _, _) = codex_release_origin(VERSION, CODEX_ASSET, junk, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Archive { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("codex", VERSION).await);
    assert!(!cache.binary_path("codex", VERSION).exists());
    let leftovers = dotfiles(&cache.version_dir("codex", VERSION));
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_codex_tarball_with_extra_entries_is_rejected() {
    let binary = codex_binary();
    let tarball = tar_gz(&[(CODEX_ENTRY, binary.as_slice()), ("README.md", b"docs")]);
    let digest = sha256_hex(&tarball);
    let (base, _, _) = codex_release_origin(VERSION, CODEX_ASSET, tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Archive { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("codex", VERSION).await);
}

#[tokio::test]
async fn an_opencode_fetch_unpacks_the_tarball_and_publishes_the_binary() {
    let binary = opencode_binary();
    let tarball = tar_gz(&[(OPENCODE_ENTRY, binary.as_slice())]);
    let digest = sha256_hex(&tarball);
    let (base, downloads, _) =
        opencode_release_origin(VERSION, OPENCODE_ASSET, tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("opencode", &base);

    let dir = cache.ensure("opencode", VERSION, |_| {}).await.unwrap();
    assert_eq!(dir, state.path().join("image/bin/opencode").join(VERSION));
    assert!(cache.valid("opencode", VERSION).await);
    assert_eq!(
        fs::read(cache.binary_path("opencode", VERSION)).unwrap(),
        binary
    );
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
    // The sidecar carries the digest with its sha256: prefix stripped.
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["checksum"], digest);
}

#[tokio::test]
async fn an_opencode_version_without_an_upstream_release_is_not_found() {
    let tarball = tar_gz(&[(OPENCODE_ENTRY, &opencode_binary())]);
    let digest = sha256_hex(&tarball);
    let (base, _, _) = opencode_release_origin(VERSION, OPENCODE_ASSET, tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("opencode", &base);

    let err = cache.ensure("opencode", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn an_opencode_release_missing_the_linux_asset_is_not_found() {
    let tarball = tar_gz(&[(OPENCODE_ENTRY, &opencode_binary())]);
    let digest = sha256_hex(&tarball);
    let (base, _, _) =
        opencode_release_origin(VERSION, "opencode-linux-arm64.tar.gz", tarball, &digest).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("opencode", &base);

    let err = cache.ensure("opencode", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}
