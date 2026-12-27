//! The engine-binary cache against local mock release channels: the
//! atomic publish protocol, checksum verification, corrupt-entry
//! replacement, concurrent fetchers, the codex and opencode tarball
//! paths, codex's companion code-mode host, grok's pinned-checksum bare
//! binary, antigravity's pinned release, and the faults the mock
//! channels inject.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::assert_matches;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ctx::image::cache::{ANTIGRAVITY_PIN, BinaryCache, FetchError};
use ctx::wire::ErrorCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio::time::timeout;

#[path = "common/archive.rs"]
mod common_archive;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only the release origins")]
mod common_http;
use common_archive::{sha256_hex, tar_gz};
use common_http::{
    Fault, Origin, ReleaseAsset, Until, antigravity_release_origin, codex_release_origin,
    grok_release_origin, opencode_release_origin, release_origin,
};

const VERSION: &str = "9.9.9";

const CODEX_ASSET: &str = "codex-x86_64-unknown-linux-musl.tar.gz";
const CODEX_ENTRY: &str = "codex-x86_64-unknown-linux-musl";
const CODEX_HOST_ASSET: &str = "codex-code-mode-host-x86_64-unknown-linux-musl.tar.gz";
const CODEX_HOST_ENTRY: &str = "codex-code-mode-host-x86_64-unknown-linux-musl";
const CODEX_HOST: &str = "codex-code-mode-host";

const OPENCODE_ASSET: &str = "opencode-linux-x64.tar.gz";
const OPENCODE_ENTRY: &str = "opencode";

/// The build the pinned antigravity release is published under.
const ANTIGRAVITY_EXECUTION_ID: &str = "4620199824064512";
const ANTIGRAVITY_ENTRY: &str = "antigravity";

fn fake_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-claude\n".to_vec()
}

fn codex_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-codex\n".to_vec()
}

fn codex_host() -> Vec<u8> {
    b"#!/bin/sh\necho fake-code-mode-host\n".to_vec()
}

fn opencode_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-opencode\n".to_vec()
}

fn grok_binary() -> Vec<u8> {
    b"#!/bin/sh\necho fake-grok\n".to_vec()
}

fn dotfiles(dir: &Path) -> Vec<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with('.'))
        .collect()
}

fn cache_against(state: &Path, base_url: &str) -> BinaryCache {
    BinaryCache::new(state).with_base_url("claude", base_url)
}

/// A release asset whose reported digest matches its bytes.
fn asset(name: &'static str, body: Vec<u8>) -> ReleaseAsset {
    ReleaseAsset {
        name,
        digest: sha256_hex(&body),
        body,
    }
}

/// The code-mode host tarball asset every well-formed codex release
/// carries beside the binary.
fn codex_host_asset() -> ReleaseAsset {
    asset(
        CODEX_HOST_ASSET,
        tar_gz(&[(CODEX_HOST_ENTRY, &codex_host())]),
    )
}

/// A codex release: the given binary tarball asset plus the host.
fn codex_release(binary_asset: ReleaseAsset) -> Vec<ReleaseAsset> {
    vec![binary_asset, codex_host_asset()]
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
async fn a_codex_fetch_unpacks_the_tarball_and_publishes_the_binary_and_host() {
    let binary = codex_binary();
    let host_asset = codex_host_asset();
    let host_digest = host_asset.digest.clone();
    let (base, downloads, heads) = codex_release_origin(
        VERSION,
        vec![
            asset(CODEX_ASSET, tar_gz(&[(CODEX_ENTRY, &binary)])),
            host_asset,
        ],
    )
    .await;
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
    // The code-mode host lands beside the binary, executable, and the
    // sidecar covers it.
    let host = dir.join(CODEX_HOST);
    assert_eq!(fs::read(&host).unwrap(), codex_host());
    let mode = fs::metadata(&host).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755, "the published host is executable");
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["companions"][0]["name"], CODEX_HOST);
    assert_eq!(record["companions"][0]["size"], codex_host().len());
    assert_eq!(record["companions"][0]["checksum"], host_digest);
    assert_eq!(
        downloads.load(Ordering::Relaxed),
        2,
        "one download per asset"
    );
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
async fn a_codex_entry_missing_or_short_of_its_host_is_invalid_and_refetched() {
    let (base, downloads, _) = codex_release_origin(
        VERSION,
        codex_release(asset(
            CODEX_ASSET,
            tar_gz(&[(CODEX_ENTRY, &codex_binary())]),
        )),
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let dir = cache.ensure("codex", VERSION, |_| {}).await.unwrap();
    let host = dir.join(CODEX_HOST);
    fs::remove_file(&host).unwrap();
    assert!(
        !cache.valid("codex", VERSION).await,
        "a missing host invalidates the entry"
    );
    cache.ensure("codex", VERSION, |_| {}).await.unwrap();
    assert_eq!(
        downloads.load(Ordering::Relaxed),
        4,
        "both assets are refetched"
    );
    assert!(cache.valid("codex", VERSION).await);
    assert_eq!(fs::read(&host).unwrap(), codex_host());

    fs::write(&host, b"short").unwrap();
    assert!(
        !cache.valid("codex", VERSION).await,
        "the size guard covers the host"
    );
    cache.ensure("codex", VERSION, |_| {}).await.unwrap();
    assert_eq!(downloads.load(Ordering::Relaxed), 6);
    assert!(cache.valid("codex", VERSION).await);
    assert_eq!(fs::read(&host).unwrap(), codex_host());
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_codex_entry_recorded_without_its_host_is_stale_and_replaced_in_place() {
    let binary = codex_binary();
    let (base, downloads, _) = codex_release_origin(
        VERSION,
        codex_release(asset(CODEX_ASSET, tar_gz(&[(CODEX_ENTRY, &binary)]))),
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    // An entry published before the host was a companion: the record
    // lists none, and only the binary sits in the version dir.
    let dir = cache.version_dir("codex", VERSION);
    fs::create_dir_all(&dir).unwrap();
    let published = cache.binary_path("codex", VERSION);
    let old_binary = b"#!/bin/sh\necho stale-codex\n";
    fs::write(&published, old_binary).unwrap();
    fs::write(
        dir.join("meta.json"),
        format!(
            r#"{{"version":"{VERSION}","size":{},"checksum":"stale"}}"#,
            old_binary.len()
        ),
    )
    .unwrap();
    assert!(
        !cache.valid("codex", VERSION).await,
        "a record without the host is stale"
    );

    let mut progress = Vec::new();
    cache
        .ensure("codex", VERSION, |line| {
            assert!(
                published.is_file(),
                "the binary is absent while the fetch runs, after: {progress:?}"
            );
            progress.push(line);
        })
        .await
        .unwrap();
    assert_eq!(
        downloads.load(Ordering::Relaxed),
        2,
        "both assets are fetched"
    );
    assert!(cache.valid("codex", VERSION).await);
    assert_eq!(fs::read(&published).unwrap(), binary);
    assert_eq!(fs::read(dir.join(CODEX_HOST)).unwrap(), codex_host());
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["companions"][0]["name"], CODEX_HOST);
    assert!(
        progress
            .iter()
            .any(|line| line.contains("corrupt") && line.contains(&dir.display().to_string())),
        "the replacement names the version dir: {progress:?}"
    );
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_codex_checksum_mismatch_publishes_nothing() {
    let (base, _, _) = codex_release_origin(
        VERSION,
        codex_release(ReleaseAsset {
            name: CODEX_ASSET,
            body: tar_gz(&[(CODEX_ENTRY, &codex_binary())]),
            digest: sha256_hex(b"something else"),
        }),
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
async fn a_codex_host_checksum_mismatch_publishes_nothing() {
    let (base, _, _) = codex_release_origin(
        VERSION,
        vec![
            asset(CODEX_ASSET, tar_gz(&[(CODEX_ENTRY, &codex_binary())])),
            ReleaseAsset {
                name: CODEX_HOST_ASSET,
                body: tar_gz(&[(CODEX_HOST_ENTRY, &codex_host())]),
                digest: sha256_hex(b"something else"),
            },
        ],
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Checksum { .. }), "{err:?}");
    assert!(!cache.valid("codex", VERSION).await);
    let dir = cache.version_dir("codex", VERSION);
    assert!(!cache.binary_path("codex", VERSION).exists());
    assert!(!dir.join(CODEX_HOST).exists());
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_codex_version_without_an_upstream_release_is_not_found() {
    let (base, _, _) = codex_release_origin(
        VERSION,
        codex_release(asset(
            CODEX_ASSET,
            tar_gz(&[(CODEX_ENTRY, &codex_binary())]),
        )),
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn a_codex_release_missing_the_linux_asset_is_not_found() {
    let (base, _, _) = codex_release_origin(
        VERSION,
        codex_release(asset(
            "codex-aarch64-apple-darwin.tar.gz",
            tar_gz(&[(CODEX_ENTRY, &codex_binary())]),
        )),
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::AssetNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
    let message = err.to_string();
    assert!(
        message.contains(VERSION) && message.contains(CODEX_ASSET),
        "the error names the release and the missing asset: {message}"
    );
}

#[tokio::test]
async fn a_codex_release_missing_the_host_asset_is_not_found() {
    let (base, downloads, _) = codex_release_origin(
        VERSION,
        vec![asset(
            CODEX_ASSET,
            tar_gz(&[(CODEX_ENTRY, &codex_binary())]),
        )],
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("codex", &base);

    let err = cache.ensure("codex", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::AssetNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
    assert!(
        err.to_string().contains(CODEX_HOST_ASSET),
        "the error names the missing host asset: {err}"
    );
    assert_eq!(
        downloads.load(Ordering::Relaxed),
        0,
        "nothing is downloaded"
    );
}

#[tokio::test]
async fn a_malformed_codex_tarball_publishes_nothing() {
    let (base, _, _) = codex_release_origin(
        VERSION,
        codex_release(asset(CODEX_ASSET, b"not a tarball at all".to_vec())),
    )
    .await;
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
    let (base, _, _) =
        codex_release_origin(VERSION, codex_release(asset(CODEX_ASSET, tarball))).await;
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
    let tarball_asset = asset(
        OPENCODE_ASSET,
        tar_gz(&[(OPENCODE_ENTRY, binary.as_slice())]),
    );
    let digest = tarball_asset.digest.clone();
    let (base, downloads, _) = opencode_release_origin(VERSION, vec![tarball_asset]).await;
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
    // The sidecar carries the digest with its sha256: prefix stripped
    // and lists no companions.
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["checksum"], digest);
    assert!(record.get("companions").is_none(), "{record}");
}

#[tokio::test]
async fn a_grok_fetch_publishes_the_binary_against_the_pinned_checksum() {
    let binary = grok_binary();
    let (base, downloads) = grok_release_origin(VERSION, binary.clone()).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("grok", &base)
        .with_checksum("grok", &sha256_hex(&binary));

    let mut progress = Vec::new();
    let dir = cache
        .ensure("grok", VERSION, |line| progress.push(line))
        .await
        .unwrap();
    assert_eq!(dir, state.path().join("image/bin/grok").join(VERSION));
    assert!(cache.valid("grok", VERSION).await);
    assert_eq!(
        fs::read(cache.binary_path("grok", VERSION)).unwrap(),
        binary
    );
    let mode = fs::metadata(cache.binary_path("grok", VERSION))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o755, "the published binary is executable");
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
    // The sidecar carries the pinned checksum and lists no companions.
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["checksum"], sha256_hex(&binary));
    assert!(record.get("companions").is_none(), "{record}");
    assert!(
        progress.iter().any(|line| line.contains(VERSION)),
        "fetch progress names the version: {progress:?}"
    );
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_grok_checksum_mismatch_publishes_nothing() {
    let (base, _) = grok_release_origin(VERSION, grok_binary()).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("grok", &base)
        .with_checksum("grok", &sha256_hex(b"something else"));

    let err = cache.ensure("grok", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Checksum { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("grok", VERSION).await);
    assert!(!cache.binary_path("grok", VERSION).exists());
    let leftovers = dotfiles(&cache.version_dir("grok", VERSION));
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

#[tokio::test]
async fn a_grok_download_of_the_wrong_size_fails_the_checksum() {
    let binary = grok_binary();
    let truncated = binary[..binary.len() - 4].to_vec();
    let (base, _) = grok_release_origin(VERSION, truncated).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("grok", &base)
        .with_checksum("grok", &sha256_hex(&binary));

    let err = cache.ensure("grok", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::Checksum { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    assert!(!cache.valid("grok", VERSION).await);
    assert!(!cache.binary_path("grok", VERSION).exists());
}

#[tokio::test]
async fn a_grok_version_without_an_upstream_release_is_not_found() {
    let binary = grok_binary();
    let (base, _) = grok_release_origin(VERSION, binary.clone()).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("grok", &base)
        .with_checksum("grok", &sha256_hex(&binary));

    let err = cache.ensure("grok", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

/// A mock channel serving `archive` as the pinned antigravity release.
async fn antigravity_origin(archive: Vec<u8>) -> (Origin, Arc<AtomicUsize>) {
    antigravity_release_origin(ANTIGRAVITY_PIN, ANTIGRAVITY_EXECUTION_ID, archive).await
}

/// A cache reading the channel at `base`, its release pinned to the
/// archive with the given checksum.
fn antigravity_cache(state: &Path, base: &str, checksum: &str) -> BinaryCache {
    BinaryCache::new(state)
        .with_base_url("antigravity", base)
        .with_checksum("antigravity", checksum)
}

#[tokio::test]
async fn an_antigravity_fetch_publishes_the_binary_against_the_pinned_checksum() {
    let binary = b"#!/bin/sh\necho fake-antigravity\n".to_vec();
    let archive = tar_gz(&[(ANTIGRAVITY_ENTRY, &binary)]);
    let digest = sha256_hex(&archive);
    let (base, downloads) = antigravity_origin(archive).await;
    let state = tempfile::tempdir().unwrap();
    let cache = antigravity_cache(state.path(), &base, &digest);

    let dir = cache
        .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
        .await
        .unwrap();
    assert_eq!(
        dir,
        state
            .path()
            .join("image/bin/antigravity")
            .join(ANTIGRAVITY_PIN)
    );
    assert!(cache.valid("antigravity", ANTIGRAVITY_PIN).await);
    let published = cache.binary_path("antigravity", ANTIGRAVITY_PIN);
    assert_eq!(fs::read(&published).unwrap(), binary);
    let mode = fs::metadata(&published).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755, "the published binary is executable");
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(record["checksum"], digest);
    assert!(record.get("companions").is_none(), "{record}");
    let leftovers = dotfiles(&dir);
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

    cache
        .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
        .await
        .unwrap();
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn an_antigravity_checksum_mismatch_publishes_nothing() {
    let archive = tar_gz(&[(ANTIGRAVITY_ENTRY, b"bin")]);
    let (base, _) = antigravity_origin(archive).await;
    let state = tempfile::tempdir().unwrap();
    // The built-in checksum, which no mock archive matches.
    let cache = BinaryCache::new(state.path()).with_base_url("antigravity", &base);

    let err = cache
        .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
        .await
        .unwrap_err();
    assert_matches!(
        &err,
        FetchError::Checksum { expected, .. }
            if expected == "67034c90fbd89a50bf474a1031c2aef8a4af9233ee9bab085a103636cd417ff0"
    );
    assert_eq!(err.wire_code(), ErrorCode::Engine);
    let dir = cache.version_dir("antigravity", ANTIGRAVITY_PIN);
    assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
}

#[tokio::test]
async fn an_antigravity_release_gone_from_the_channel_is_not_found() {
    let archive = tar_gz(&[(ANTIGRAVITY_ENTRY, b"bin")]);
    // The version exists under another build only.
    let (base, _) = antigravity_release_origin(ANTIGRAVITY_PIN, "1", archive).await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("antigravity", &base);

    let err = cache
        .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
        .await
        .unwrap_err();
    assert_matches!(err, FetchError::VersionNotFound { .. });
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn an_antigravity_version_other_than_the_pin_is_refused_without_a_request() {
    let archive = tar_gz(&[(ANTIGRAVITY_ENTRY, b"bin")]);
    let digest = sha256_hex(&archive);
    let (base, downloads) = antigravity_origin(archive).await;
    let state = tempfile::tempdir().unwrap();
    let cache = antigravity_cache(state.path(), &base, &digest);

    let err = cache
        .ensure("antigravity", "1.6.5", |_| {})
        .await
        .unwrap_err();
    assert_matches!(err, FetchError::Unverifiable { .. });
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    assert_eq!(
        err.to_string(),
        format!(
            "engine antigravity 1.6.5 cannot be verified: only the pinned version \
             {ANTIGRAVITY_PIN} can be"
        )
    );
    assert_eq!(downloads.load(Ordering::Relaxed), 0);
    assert!(!cache.version_dir("antigravity", "1.6.5").exists());
}

/// Whether a fetch failed the way a case expects.
type Rejects = fn(&FetchError) -> bool;

#[tokio::test]
async fn antigravity_fetch_rejects_a_bad_archive() {
    // Random bytes, so the archive is as long as the binary and each cut
    // falls inside its data.
    let mut binary = vec![0; 200_000];
    getrandom::fill(&mut binary).unwrap();
    let archive = tar_gz(&[(ANTIGRAVITY_ENTRY, &binary)]);
    let half = archive.len() / 2;
    let mut tarball = Vec::new();
    flate2::read::GzDecoder::new(archive.as_slice())
        .read_to_end(&mut tarball)
        .unwrap();
    let mut short_tar = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    short_tar.write_all(&tarball[..tarball.len() / 2]).unwrap();

    let download: Rejects = |e| matches!(e, FetchError::Download { .. });
    let checksum: Rejects = |e| matches!(e, FetchError::Checksum { .. });
    let unpack: Rejects = |e| matches!(e, FetchError::Archive { .. });
    let whole = || archive.clone();
    // What the channel serves, the fault on the way, and the failure. The
    // truncated archives carry a matching checksum, so only unpacking can
    // reject them.
    let cases: [(&str, Vec<u8>, Option<Fault>, Rejects); 6] = [
        ("cut at once", whole(), Some(Fault::Cut(0)), download),
        ("cut halfway", whole(), Some(Fault::Cut(half)), download),
        ("altered", whole(), Some(Fault::Alter), checksum),
        ("truncated gzip", archive[..half].to_vec(), None, unpack),
        ("truncated tar", short_tar.finish().unwrap(), None, unpack),
        ("empty", Vec::new(), None, unpack),
    ];
    let (good, _) = antigravity_origin(whole()).await;
    for (name, served, fault, rejected) in cases {
        let state = tempfile::tempdir().unwrap();
        let digest = sha256_hex(&served);
        let (base, _) = antigravity_origin(served).await;
        let faulty = fault.is_some();
        base.inject("/cli_linux_x64.tar.gz", fault);
        let cache = antigravity_cache(state.path(), &base, &digest);

        let err = cache
            .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
            .await
            .unwrap_err();
        assert!(rejected(&err), "{name}: {err:?}");
        assert_eq!(err.wire_code(), ErrorCode::Engine, "{name}");
        assert!(!cache.valid("antigravity", ANTIGRAVITY_PIN).await, "{name}");
        let dir = cache.version_dir("antigravity", ANTIGRAVITY_PIN);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "{name}: leftovers");
        base.assert_faults_used();

        // The same channel serves the archive whole the next time; one
        // that only has a broken archive is replaced.
        let cache = if faulty {
            cache
        } else {
            antigravity_cache(state.path(), &good, &sha256_hex(&archive))
        };
        cache
            .ensure("antigravity", ANTIGRAVITY_PIN, |_| {})
            .await
            .unwrap();
        assert!(cache.valid("antigravity", ANTIGRAVITY_PIN).await, "{name}");
        let published = cache.binary_path("antigravity", ANTIGRAVITY_PIN);
        assert!(fs::read(published).unwrap() == binary, "{name}");
    }
}

#[tokio::test]
async fn an_opencode_version_without_an_upstream_release_is_not_found() {
    let (base, _, _) = opencode_release_origin(
        VERSION,
        vec![asset(
            OPENCODE_ASSET,
            tar_gz(&[(OPENCODE_ENTRY, &opencode_binary())]),
        )],
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("opencode", &base);

    let err = cache.ensure("opencode", "0.0.0", |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::VersionNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

#[tokio::test]
async fn an_opencode_release_missing_the_linux_asset_is_not_found() {
    let (base, _, _) = opencode_release_origin(
        VERSION,
        vec![asset(
            "opencode-linux-arm64.tar.gz",
            tar_gz(&[(OPENCODE_ENTRY, &opencode_binary())]),
        )],
    )
    .await;
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path()).with_base_url("opencode", &base);

    let err = cache.ensure("opencode", VERSION, |_| {}).await.unwrap_err();
    assert!(matches!(err, FetchError::AssetNotFound { .. }), "{err:?}");
    assert_eq!(err.wire_code(), ErrorCode::NotFound);
}

/// Sends a GET for the path and leaves the response unread.
async fn request(base: &str, path: &str) -> TcpStream {
    let address = base.strip_prefix("http://").unwrap();
    let mut conn = TcpStream::connect(address).await.unwrap();
    let head = format!("GET {path} HTTP/1.1\r\nHost: {address}\r\n\r\n");
    conn.write_all(head.as_bytes()).await.unwrap();
    conn
}

/// Reads a response up to the end of the connection: its status, its
/// declared length and the body that arrived.
async fn response(mut conn: TcpStream) -> (u16, usize, Vec<u8>) {
    let mut bytes = Vec::new();
    timeout(Duration::from_secs(10), conn.read_to_end(&mut bytes))
        .await
        .expect("the connection should end")
        .unwrap();
    let end = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let body = bytes.split_off(end);
    let head = String::from_utf8(bytes).unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let length = head
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    (status, length, body)
}

#[tokio::test]
async fn a_damaged_response_hits_one_request_for_one_asset() {
    let body = b"0123456789".to_vec();
    let (base, _, _) = opencode_release_origin(
        VERSION,
        vec![asset("one", body.clone()), asset("two", body.clone())],
    )
    .await;
    base.inject("/one", [Fault::Cut(4), Fault::Alter, Fault::Overstate(5)]);

    let whole = (200, 10, body);
    let two = response(request(&base, "/download/two").await).await;
    assert_eq!(two, whole, "the other asset is served whole");
    for expected in [
        (200, 10, b"0123".to_vec()),
        (200, 10, b"0123456788".to_vec()),
        (200, 15, b"0123456789".to_vec()),
        whole,
    ] {
        let one = response(request(&base, "/download/one").await).await;
        assert_eq!(one, expected);
    }
    base.assert_faults_used();
}

#[tokio::test]
async fn a_silent_response_stops_where_it_was_told_until_released() {
    let (base, downloads) = grok_release_origin(VERSION, b"0123456789".to_vec()).await;
    let path = format!("/grok-{VERSION}-linux-x86_64");
    let gate = Arc::new(Semaphore::new(0));
    let until = Until::Closed(Arc::clone(&gate));
    base.inject(
        &path,
        [Fault::Silent(until.clone()), Fault::Stall(3, until)],
    );

    let silent = request(&base, &path).await;
    // Faults go out in the order requests arrive, so the first request has
    // to be in before the second is sent.
    timeout(Duration::from_secs(10), async {
        while downloads.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the first request should arrive");
    let quiet = timeout(Duration::from_millis(100), silent.readable()).await;
    assert!(quiet.is_err(), "not even a status line arrives");
    let mut stalled = request(&base, &path).await;
    let mut arrived = Vec::new();
    timeout(Duration::from_secs(10), async {
        while !arrived.ends_with(b"\r\n\r\n012") {
            stalled.read_buf(&mut arrived).await.unwrap();
        }
    })
    .await
    .expect("the first body bytes should arrive");
    let quiet = timeout(Duration::from_millis(100), stalled.readable()).await;
    assert!(quiet.is_err(), "nothing follows the third byte");

    gate.close();
    assert_eq!(response(silent).await, (200, 10, b"0123456789".to_vec()));
    let mut rest = Vec::new();
    timeout(Duration::from_secs(10), stalled.read_to_end(&mut rest))
        .await
        .expect("the connection should end")
        .unwrap();
    assert_eq!(rest, b"3456789");

    let pause = Duration::from_millis(150);
    base.inject(&path, [Fault::Stall(3, Until::After(pause))]);
    let start = Instant::now();
    let (_, _, body) = response(request(&base, &path).await).await;
    assert_eq!(body, b"0123456789");
    assert!(start.elapsed() >= pause);
    base.assert_faults_used();
}

#[tokio::test]
async fn a_failing_status_repeats_before_the_asset_is_served() {
    let binary = fake_binary();
    let (base, _) = release_origin(VERSION, binary.clone(), &sha256_hex(&binary)).await;
    let path = format!("/{VERSION}/linux-x64/claude");
    let unavailable = Fault::Status("503 Service Unavailable");
    base.inject("/claude", std::iter::repeat_n(unavailable, 2));
    for _ in 0..2 {
        let failed = response(request(&base, &path).await).await;
        assert_eq!(failed, (503, 0, Vec::new()));
    }
    base.assert_faults_used();
    let served = response(request(&base, &path).await).await;
    assert_eq!(served, (200, binary.len(), binary));
}
