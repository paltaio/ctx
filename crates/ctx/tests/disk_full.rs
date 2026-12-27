//! Failed writes, each injected by the kernel into a copy of the test run
//! as a child process. A binary fetch on a full disk, a small tmpfs in a
//! mount namespace of its own, publishes nothing, names the cause, and
//! works again once there is room. So does one whose last write alone
//! fails.
//!
//! A turn whose engine exits when the disk is full dies with that cause. An
//! engine that answers anyway completes its turn, with one error that its
//! state was not saved. The next turn goes through in both cases, on a new
//! conversation when the engine has none to resume.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use ctx::harness::HarnessConfig;
use ctx::image::cache::{ANTIGRAVITY_PIN, BinaryCache};
use ctx::session::ManagerConfig;
use ctx::wire::{EngineDeathPolicy, Event, Policies, SessionState, error_chain};
use tempfile::TempDir;

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/archive.rs"]
mod common_archive;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only two release origins")]
mod common_http;
use common_archive::{sha256_hex, tar_gz};
use common_fake::{ScriptEngine, create_spec, wait_state, wait_until};
use common_http::{antigravity_release_origin, grok_release_origin};

/// Names the directory a child works in.
const DIR: &str = "CTX_TEST_FAULT_DIR";

const DISK_BYTES: usize = 1024 * 1024;

/// What tmpfs allocates by.
const PAGE: usize = 4096;

const GROK_VERSION: &str = "9.9.9";

fn random(len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    getrandom::fill(&mut bytes).unwrap();
    bytes
}

/// Fetches with `free` bytes left on the disk, then again with the disk
/// empty but for what the first fetch left.
async fn fetch(name: &str, disk: &Path, free: usize, cache: BinaryCache, target: (&str, &str)) {
    let (engine, version) = target;
    let filler = disk.join("filler");
    fs::write(&filler, vec![0; DISK_BYTES - free]).unwrap();

    let failed = cache.ensure(engine, version, |_| {}).await;
    let Err(err) = failed else {
        panic!("{name}: a fetch without room succeeded");
    };
    let detail = error_chain(&err);
    assert!(
        detail.contains("No space left on device") || detail.contains("no storage space"),
        "{name}: {detail}"
    );
    assert!(!cache.valid(engine, version).await, "{name}");
    let left = fs::read_dir(cache.version_dir(engine, version)).unwrap();
    assert_eq!(left.count(), 0, "{name}: leftovers");

    fs::remove_file(&filler).unwrap();
    cache.ensure(engine, version, |_| {}).await.unwrap();
    assert!(cache.valid(engine, version).await, "{name}");
}

async fn fetches(disk: &Path) {
    // The archive does not fit; its last bytes alone do not; it fits, but
    // the binary it unpacks to does not.
    for (name, binary, free) in [
        ("download", random(50 * PAGE), 16 * PAGE),
        ("end of the download", random(PAGE + 100), PAGE),
        ("unpacking", vec![0; 128 * PAGE], 16 * PAGE),
    ] {
        let archive = tar_gz(&[("antigravity", &binary)]);
        let digest = sha256_hex(&archive);
        let (base, _) =
            antigravity_release_origin(ANTIGRAVITY_PIN, "4620199824064512", archive).await;
        let state = tempfile::tempdir_in(disk).unwrap();
        let cache = BinaryCache::new(state.path())
            .with_base_url("antigravity", &base)
            .with_checksum("antigravity", &digest);
        fetch(name, disk, free, cache, ("antigravity", ANTIGRAVITY_PIN)).await;
    }

    // The binary fits exactly, which leaves no room for its record.
    let (cache, _state) = grok_cache(disk, random(PAGE)).await;
    fetch("record", disk, PAGE, cache, ("grok", GROK_VERSION)).await;
}

/// A cache under `dir` against a channel serving `binary`, with the
/// directory that holds it.
async fn grok_cache(dir: &Path, binary: Vec<u8>) -> (BinaryCache, TempDir) {
    let digest = sha256_hex(&binary);
    let (base, _) = grok_release_origin(GROK_VERSION, binary).await;
    let state = tempfile::tempdir_in(dir).unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("grok", &base)
        .with_checksum("grok", &digest);
    (cache, state)
}

/// Runs a turn whose engine keeps its state on the full disk: the kernel
/// refuses its write, and it exits. A send after that, with room again,
/// goes through on the same session.
async fn turn(disk: &Path) {
    let filler = disk.join("filler");
    let state = disk.join("state");
    // The file exists, so opening it needs no room.
    fs::write(&state, "").unwrap();
    let mut left = fs::File::create(&filler).unwrap();
    let full = std::io::copy(&mut std::io::repeat(0), &mut left).unwrap_err();
    assert_eq!(full.kind(), std::io::ErrorKind::StorageFull);
    drop(left);

    let writes = |script: String| format!("#record {}\n{script}", state.display());
    let rig = common_fake::rig_with(
        ScriptEngine::antigravity_acp(&[
            writes(common_antigravity::done("never said")),
            writes(common_antigravity::done("worked")),
        ]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = create_spec("work");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(
        events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "{events:#?}"
    );
    let told = "antigravity could not save its state: no space left on device";
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(log) if log.level == "error" && log.message == told)),
        "{events:#?}"
    );

    fs::remove_file(&filler).unwrap();
    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(text) if text.text == "worked")),
        "{events:#?}"
    );
    let written = fs::read_to_string(&state).unwrap();
    assert!(written.contains("session/prompt"), "{written}");
}

/// The CLI answers on a full disk and leaves an empty conversation file. It
/// can neither resume nor load that one once there is room, so the next turn
/// opens another conversation and gets the input. The log lines and the
/// answers are those of the real CLI on a full tmpfs.
#[tokio::test]
async fn an_answer_on_a_full_disk_completes_and_the_next_turn_goes_through() {
    let data = "/ctx/profile/antigravity/.gemini/antigravity-cli";
    let id = common_antigravity::SID;
    let logged = [
        format!(
            "#stderr E1227 21:40:00.020054 40 errorreport.go:271] Failed to save trajectory for \
             workspace file:///workspace: write {data}/implicit/x.tmp: no space left on device"
        ),
        format!(
            "#stderr E1227 21:40:00.024954 40 errorreport.go:271] failed to create persistent \
             trajectory in store 1: open backend {data}/conversations/{id}.db: set auto_vacuum: \
             database or disk is full"
        ),
    ];
    let mut first = common_antigravity::handshake();
    first.splice(3..3, logged);
    first.extend(common_antigravity::answer(1, "answered"));
    first.push(common_antigravity::ended("end_turn"));
    first.push("#drain".to_owned());
    let unread = format!("Failed to read session {id}; retry, or load it with session/load");
    let refused = [
        common_antigravity::initialized(),
        "#await session/resume 3".to_owned(),
        common_antigravity::error(3, -32603, &unread),
        "#await session/load 4".to_owned(),
        common_antigravity::error(4, -32603, &common_antigravity::never_saved()),
        "#drain".to_owned(),
    ];
    let engine = ScriptEngine::antigravity_acp(&[
        common_fake::lines(&first),
        common_fake::lines(&refused),
        common_antigravity::done("worked"),
    ]);
    let rig = common_fake::rig_with(
        Arc::clone(&engine),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "{events:#?}"
    );
    let shows = |events: &[Event], words: &str| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(text) if text.text == words))
    };
    assert!(shows(&events, "answered"), "{events:#?}");
    let errors: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Log(log) if log.level == "error" => Some(log.message.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        errors,
        ["antigravity could not save its state: no space left on device"]
    );

    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| shows(events, "worked")).await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let turns: Vec<_> = engine
        .specs()
        .into_iter()
        .map(|spec| (spec.engine_session, spec.prompt.ends_with("again")))
        .collect();
    assert_eq!(
        turns,
        [(None, false), (Some(id.to_owned()), true), (None, true),]
    );
}

/// Runs the named test again in a child that has [`DIR`] set to a fresh
/// directory. The shell `setup` gets that directory as `$0` and the
/// child's command line as `$@`.
fn run_child(test: &str, wrapper: &[&str], setup: &str) {
    let dir = tempfile::tempdir().unwrap();
    // Piped, since a limit on file sizes also binds a log file.
    let output = Command::new(wrapper[0])
        .args(&wrapper[1..])
        .args(["-c", setup])
        .arg(dir.path())
        .arg(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture"])
        .env(DIR, dir.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn disk_full_fetch_and_turn() {
    if let Some(disk) = std::env::var_os(DIR) {
        fetches(Path::new(&disk)).await;
        turn(Path::new(&disk)).await;
        return;
    }
    let mount = format!("mount -t tmpfs -o size={DISK_BYTES} tmpfs \"$0\" && exec \"$@\"");
    run_child(
        "disk_full_fetch_and_turn",
        &["unshare", "-Urm", "sh"],
        &mount,
    );
}

/// The kernel refuses the end of the binary while the small record beside
/// it still fits, so nothing but the refused write tells that the file is
/// short.
#[tokio::test]
async fn a_failed_last_write_fails_the_fetch() {
    if let Some(dir) = std::env::var_os(DIR) {
        let (cache, _state) = grok_cache(Path::new(&dir), random(PAGE + 100)).await;
        let result = cache.ensure("grok", GROK_VERSION, |_| {}).await;
        assert!(result.is_err(), "a short binary was reported as fetched");
        let left = fs::read_dir(cache.version_dir("grok", GROK_VERSION)).unwrap();
        assert_eq!(left.count(), 0, "leftovers");
        return;
    }
    // With the signal ignored, a write past the limit is an error.
    let limit = format!("trap '' XFSZ; exec prlimit --fsize={PAGE} \"$@\"");
    run_child("a_failed_last_write_fails_the_fetch", &["sh"], &limit);
}
