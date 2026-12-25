//! A state directory written by a release binary opens through the same
//! recovery steps `ctx serve` runs at start: its sessions, fork lineage,
//! key ownership, pending retry, and profile links read back as stored.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::store::{FsStore, RetryMeta, Store};
use ctx::wire::{
    ErrorCode, Event, ForkInitiator, ForkWorkspace, Hello, KeyList, KeyListOk, Lineage, Request,
    ResFrame, SessionFork, SessionList, SessionListOk, SessionState, SessionSummary,
};
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/release_state.rs"]
mod common_release_state;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;
use common_release_state::{
    ENGINE_SESSIONS, FORK, KEY_ID, KEY_TOKEN, KEYED, RETRY_DUE_MS, fixture, hold_retry, layout,
    materialize,
};
use common_wire::Client;

const WAIT: Duration = Duration::from_secs(10);

/// A core over a fake sandbox driver, recovered and serving on a unix
/// socket.
struct Daemon {
    socket: PathBuf,
    driver: Arc<FakeDriver>,
    /// The sessions the start sweep adopted for their pending retry.
    adopted: Vec<String>,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn start(state_dir: &Path, socket: PathBuf) -> Daemon {
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.to_owned(),
            ..Config::default()
        })
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    ctx.manager()
        .reconcile_orphans(&ctx.registry())
        .await
        .unwrap();
    let adopted = ctx.adopt_pending_retries().await.unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    for _ in 0..1000 {
        if socket.exists() {
            return Daemon {
                socket,
                driver,
                adopted,
                _task: task,
            };
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("server socket never appeared");
}

/// A connection with host authority, or a key's when `key` is given.
async fn client(daemon: &Daemon, key: Option<&str>) -> Client<UnixStream> {
    let mut client = common_wire::connect(&daemon.socket).await;
    let hello = Request::Hello(Hello {
        proto: vec![3],
        key: key.map(str::to_owned),
        caps: Vec::new(),
    });
    let res = request(&mut client, &hello).await;
    assert!(res.ok, "hello failed: {res:?}");
    client
}

async fn request(client: &mut Client<UnixStream>, req: &Request) -> ResFrame {
    common_wire::send_req(client, "r", req).await;
    common_wire::next_res(client, WAIT).await
}

async fn sessions(client: &mut Client<UnixStream>) -> Vec<SessionSummary> {
    let res = request(client, &Request::SessionList(SessionList { filter: None })).await;
    assert!(res.ok, "session.list failed: {res:?}");
    let listed: SessionListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    listed.sessions
}

fn row(sid: &str, state: SessionState, engine: &str, pin: &str, profile: &str) -> SessionSummary {
    SessionSummary {
        session: sid.to_owned(),
        state,
        engine: engine.to_owned(),
        pins: BTreeMap::from([(engine.to_owned(), pin.to_owned())]),
        profiles: BTreeMap::from([(engine.to_owned(), profile.to_owned())]),
        kit: None,
        lineage: None,
    }
}

/// Every symlink under `dir`, as its path below `root` and its target.
fn links(root: &Path, dir: &Path, into: &mut BTreeMap<PathBuf, PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let (path, kind) = (entry.path(), entry.file_type().unwrap());
        if kind.is_symlink() {
            let name = path.strip_prefix(root).unwrap().to_owned();
            into.insert(name, fs::read_link(&path).unwrap());
        } else if kind.is_dir() {
            links(root, &path, into);
        }
    }
}

#[tokio::test]
async fn a_release_state_dir_opens_with_its_sessions_keys_and_links() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let stored = FsStore::open(&state_dir).unwrap().read_meta(KEYED).unwrap();
    assert_eq!(stored.owner.as_deref(), Some(KEY_ID));
    assert_eq!(
        stored.agents["a1"].retry,
        Some(RetryMeta {
            kind: "rate_limit".to_owned(),
            due_ms: RETRY_DUE_MS,
            charged_s: 60,
            undelivered: 0,
            nudge: None,
        })
    );
    hold_retry(&state_dir);

    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let mut expected: Vec<SessionSummary> = ENGINE_SESSIONS
        .iter()
        .map(|&(sid, engine, pin)| {
            let state = if engine == "opencode" {
                SessionState::Failed
            } else {
                SessionState::Completed
            };
            row(sid, state, engine, pin, "default")
        })
        .collect();
    let (parent, _, claude_pin) = ENGINE_SESSIONS[0];
    expected.push(SessionSummary {
        lineage: Some(Lineage {
            parent: parent.to_owned(),
            seq: 11,
            initiator: ForkInitiator::Operator,
        }),
        ..row(
            FORK,
            SessionState::Completed,
            "claude",
            claude_pin,
            "default",
        )
    });
    let keyed = row(
        KEYED,
        SessionState::Running,
        "claude",
        claude_pin,
        "limited",
    );
    expected.push(keyed.clone());
    assert_eq!(sessions(&mut host).await, expected);

    // The key authenticates and sees the session it owns, and only that.
    let res = request(&mut host, &Request::KeyList(KeyList {})).await;
    let keys: KeyListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(keys.keys.len(), 1);
    assert_eq!(keys.keys[0].id, KEY_ID);
    assert_eq!(keys.keys[0].profile.as_deref(), Some("tenant"));
    assert_eq!(keys.keys[0].revoked, None);
    let mut tenant = client(&daemon, Some(KEY_TOKEN)).await;
    assert_eq!(sessions(&mut tenant).await, vec![keyed]);

    for (engine, name, count) in [
        ("claude", "default", 10),
        ("claude", "limited", 10),
        ("codex", "default", 14),
        ("opencode", "default", 9),
        ("grok", "default", 12),
    ] {
        let profile = state_dir.join("profiles").join(engine).join(name);
        let mut planted = BTreeMap::new();
        links(&profile, &profile, &mut planted);
        assert_eq!(planted.len(), count, "{engine}/{name}: {planted:?}");
        for (link, target) in planted {
            assert_eq!(target, Path::new("/ctx/engine").join(engine).join(link));
        }
    }
}

#[tokio::test]
async fn a_fork_over_an_occupied_shadow_path_fails_naming_the_path() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let occupied = state_dir.join("profiles/claude/default/projects");
    fs::remove_file(&occupied).unwrap();
    fs::create_dir(&occupied).unwrap();

    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let before = sessions(&mut host).await;
    let (parent, _, _) = ENGINE_SESSIONS[0];
    let fork = Request::SessionFork(SessionFork {
        session: parent.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    });
    let error = request(&mut host, &fork).await.error.unwrap();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(
        error.message.contains(occupied.to_str().unwrap()),
        "{error:?}"
    );
    assert_eq!(sessions(&mut host).await, before);
    assert!(occupied.is_dir());
}

#[tokio::test]
async fn the_start_sweep_adopts_the_stored_retry_and_leaves_it_pending() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let due_ms = hold_retry(&state_dir);

    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    assert_eq!(daemon.adopted, [KEYED]);
    let store = FsStore::open(&state_dir).unwrap();
    let turns = store
        .events_after(KEYED, 0)
        .unwrap()
        .iter()
        .filter(|frame| frame.r#type == "turn.started")
        .count();
    assert_eq!(turns, 2, "the sweep started a turn");
    let meta = store.read_meta(KEYED).unwrap();
    assert_eq!(meta.agents["a1"].retry.as_ref().unwrap().due_ms, due_ms);
    assert!(daemon.driver.created.lock().unwrap().is_empty());
}

#[test]
fn materialized_files_keep_the_stored_bytes_and_modes() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let layout = layout();
    for file in layout.files.keys() {
        assert_eq!(
            fs::read(dir.path().join(file)).unwrap(),
            fs::read(fixture().join("state").join(file)).unwrap(),
            "{}",
            file.display()
        );
    }
    for (path, mode) in layout.files.iter().chain(&layout.dirs) {
        let found = fs::metadata(dir.path().join(path)).unwrap().permissions();
        assert_eq!(
            format!("{:04o}", found.mode() & 0o7777),
            *mode,
            "{}",
            path.display()
        );
    }
}

#[test]
fn every_session_log_reads_back_whole() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let store = FsStore::open(dir.path()).unwrap();
    for (sid, last_seq) in [
        ("s1", 15),
        ("s2", 12),
        ("s3", 17),
        ("s4", 15),
        (FORK, 16),
        (KEYED, 24),
    ] {
        let frames = store.events_after(sid, 0).unwrap();
        let seqs: Vec<u64> = frames.iter().map(|frame| frame.seq).collect();
        assert_eq!(seqs, (1..=last_seq).collect::<Vec<u64>>(), "{sid}");
        for frame in &frames {
            Event::decode(&frame.r#type, &frame.data).unwrap();
        }
    }
}

#[test]
fn every_anchored_transcript_matches_its_digest() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let listing = FsStore::open(dir.path()).unwrap().list_sessions().unwrap();
    assert!(listing.errors.is_empty(), "{:?}", listing.errors);
    let mut checked = Vec::new();
    for (sid, meta) in listing.sessions {
        for anchor in &meta.agents["a1"].anchors {
            let Some(path) = &anchor.path else { continue };
            let state = dir.path().join("sessions").join(&sid).join("engine");
            let transcript = fs::read(state.join(&anchor.engine).join(path)).unwrap();
            let len = usize::try_from(anchor.bytes.unwrap()).unwrap();
            let digest = ring::digest::digest(&ring::digest::SHA256, &transcript[..len]);
            let hex = digest.as_ref().iter().fold(String::new(), |mut hex, b| {
                let _ = write!(hex, "{b:02x}");
                hex
            });
            assert_eq!(
                anchor.sha256.as_ref(),
                Some(&hex),
                "{sid} seq {}",
                anchor.seq
            );
            checked.push(sid.clone());
        }
    }
    assert_eq!(checked, ["s1", "s2", FORK, FORK, KEYED]);
}
