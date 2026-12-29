//! `session.fork` over the wire: boundary resolution and create-style
//! validation, per-key visibility and keyed restrictions, the capacity
//! gate, and carry-path provisioning - the fork's opening events and
//! lineage exposure, the parent-side `session.forked` record, the
//! fork-prefix snapshot with fork-of-fork flattening, both workspace
//! modes, parent-side degradation logs, and staged-failure cleanup.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::fork;
use ctx::profiles::ShadowMap;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::store::{ForkAnchor, FsStore, RawTurn, SessionListing, SessionMeta, Store, StoreError};
use ctx::wire::{
    AccountAssign, EngineDeathPolicy, ErrorCode, Event, EventFrame, ForkWorkspace, Frame, Hello,
    KeyCreate, KeyCreateOk, Policies, ProfileCreate, ReqFrame, Request, ResFrame, SessionAttach,
    SessionFork, SessionKill, SessionList, SessionSend, SessionState, WireError,
};
use ctx::{Ctx, SessionSpec};
use futures_util::SinkExt;
use serde_json::json;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/wire.rs"]
mod common_wire;

use common_driver::FakeDriver;
use common_events::completions;
use common_fake::{
    EXIT_FAILED, EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, session_line,
    sleep_line, text_line, usage_line, wait_state, wait_until, write_kit,
};
use common_wire::{Client, connect};

const WAIT: Duration = Duration::from_secs(10);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

// Daemon scaffolding, shared with the scope tests' shape: a full core
// with the fake engine plus a second adapter, on a unix socket.

struct Daemon {
    _dir: TempDir,
    state_dir: PathBuf,
    socket: PathBuf,
    task: JoinHandle<Result<(), ServeError>>,
}

fn state() -> (TempDir, PathBuf, Config) {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    let config = Config {
        state_dir: state_dir.clone(),
        ..Config::default()
    };
    (dir, state_dir, config)
}

async fn serve(ctx: Ctx, dir: TempDir, state_dir: PathBuf, max_sessions: Option<u32>) -> Daemon {
    let socket = dir.path().join("ctx.sock");
    let server = Server::with_core(&ctx).with_max_sessions(max_sessions);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    for _ in 0..1000 {
        if socket.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(socket.exists(), "server socket never appeared");
    bind_default_account(&socket).await;
    Daemon {
        _dir: dir,
        state_dir,
        socket,
        task,
    }
}

async fn daemon(script: &str, max_sessions: Option<u32>) -> Daemon {
    let (dir, state_dir, config) = state();
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(script)))
        .engine(ScriptEngine::configured("other", &[], &[]))
        .build()
        .await
        .unwrap();
    serve(ctx, dir, state_dir, max_sessions).await
}

/// A daemon whose `fake` engine plays one queued script per turn, so
/// multi-turn flows can vary per turn.
async fn daemon_scripted(scripts: &[String]) -> Daemon {
    let (dir, state_dir, config) = state();
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(ScriptEngine::new(scripts))
        .build()
        .await
        .unwrap();
    serve(ctx, dir, state_dir, None).await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForkFault {
    Append,
    CrashBeforeProjection,
}

async fn daemon_with_fork_fault(fault: ForkFault) -> Daemon {
    let (dir, state_dir, config, store) = tokio::task::spawn_blocking(move || {
        let (dir, state_dir, config) = state();
        let store = Arc::new(ForkFailStore {
            inner: FsStore::open(&state_dir).unwrap(),
            fault,
        });
        (dir, state_dir, config, store)
    })
    .await
    .unwrap();
    let ctx = Ctx::builder()
        .config(config)
        .store(store)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(FAST_SCRIPT)))
        .build()
        .await
        .unwrap();
    serve(ctx, dir, state_dir, None).await
}

struct ForkFailStore {
    inner: FsStore,
    fault: ForkFault,
}

impl ForkFailStore {
    fn check(&self, sid: &str, point: ForkFault) -> Result<(), StoreError> {
        if sid != "s1" && self.fault == point {
            return Err(StoreError::Io {
                path: PathBuf::new(),
                source: std::io::Error::other("injected fork fault"),
            });
        }
        Ok(())
    }
}

impl Store for ForkFailStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        self.inner.create_session(sid, meta, shadow)
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_meta(sid)
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        self.check(sid, ForkFault::CrashBeforeProjection)?;
        self.inner.write_meta(sid, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: ctx::store::EventDetails,
    ) -> Result<EventFrame, StoreError> {
        self.check(sid, ForkFault::Append)?;
        self.inner.append_record(sid, event, details)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        self.inner.events_after(sid, after_seq)
    }

    fn scan_records(
        &self,
        sid: &str,
        after: Option<u64>,
        visit: &mut dyn FnMut(EventFrame, ctx::store::EventDetails) -> bool,
    ) -> Result<(), StoreError> {
        self.inner.scan_records(sid, after, visit)
    }

    fn last_seq(&self, sid: &str) -> Result<u64, StoreError> {
        self.inner.last_seq(sid)
    }

    fn list_sessions(&self) -> Result<SessionListing, StoreError> {
        self.inner.list_sessions()
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        self.check(sid, ForkFault::CrashBeforeProjection)?;
        self.inner.delete_session(sid)
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        self.inner.create_raw_turn(sid, turn)
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        self.inner.raw_turn_count(sid)
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        self.inner.run_dir(sid)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        self.inner.engine_state_dir(sid, engine)
    }
}

/// Materializes the fake engine's `default` account and binds it as
/// profile `default`'s account, so keyed creates resolve.
async fn bind_default_account(socket: &Path) {
    let mut c = host_client(socket).await;
    let res = request(
        &mut c,
        "pc",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "default".into(),
            kind: None,
        }),
    )
    .await;
    assert!(res.ok, "profile.create failed: {res:?}");
    let res = request(
        &mut c,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "fake".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    assert!(res.ok, "account.assign failed: {res:?}");
}

async fn host_client(socket: &Path) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::hello(&mut client, WAIT).await;
    client
}

async fn keyed_client(socket: &Path, token: &str) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::send_req(
        &mut client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            key: Some(token.to_owned()),
            caps: Vec::new(),
        }),
    )
    .await;
    let res = common_wire::next_res(&mut client, WAIT).await;
    assert!(res.ok, "keyed hello failed: {res:?}");
    client
}

/// Sends one request and returns its response, skipping interleaved
/// event frames from streamed sessions.
async fn request(client: &mut Client<UnixStream>, id: &str, req: &Request) -> ResFrame {
    common_wire::send_req(client, id, req).await;
    let mut events = Vec::new();
    let res = common_wire::next_res_collecting(client, &mut events, WAIT).await;
    assert_eq!(res.id, id);
    res
}

async fn mint_key(socket: &Path, scopes: &[&str], profile: Option<&str>) -> KeyCreateOk {
    let mut c = host_client(socket).await;
    let res = request(
        &mut c,
        "mint",
        &Request::KeyCreate(KeyCreate {
            name: None,
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            profile: profile.map(str::to_owned),
        }),
    )
    .await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// A host create naming the fake profile explicitly, as local callers do.
fn host_create() -> Request {
    Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        ..SessionSpec::default()
    }))
}

/// A keyed create: no profiles map, no workspace, no kit.
fn keyed_create() -> Request {
    Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        ..SessionSpec::default()
    }))
}

fn fork_spec(session: &str) -> SessionFork {
    SessionFork {
        session: session.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    }
}

fn fork_req(spec: SessionFork) -> Request {
    Request::SessionFork(spec)
}

fn error(res: &ResFrame) -> &WireError {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap()
}

/// Issues a fork and returns the ok response data.
async fn fork_ok(
    client: &mut Client<UnixStream>,
    id: &str,
    spec: SessionFork,
) -> serde_json::Value {
    let res = request(client, id, &fork_req(spec)).await;
    assert!(res.ok, "session.fork failed: {res:?}");
    res.data.unwrap()
}

async fn create_session(client: &mut Client<UnixStream>, id: &str, req: &Request) -> String {
    let res = request(client, id, req).await;
    assert!(res.ok, "session.create failed: {res:?}");
    res.data.unwrap()["session"].as_str().unwrap().to_owned()
}

async fn wait_completed(client: &mut Client<UnixStream>, sid: &str) {
    loop {
        let Frame::Event(event) = common_wire::next_frame(client, WAIT).await else {
            panic!("expected an event frame");
        };
        if event.sid == sid
            && event.r#type == "session.state"
            && event.data["state"] == json!("completed")
        {
            return;
        }
    }
}

/// A completed parent whose store the daemon holds, ready to fork.
async fn completed_parent(d: &Daemon, client: &mut Client<UnixStream>) -> String {
    let sid = create_session(client, "c1", &host_create()).await;
    wait_completed(client, &sid).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    wait_anchors(&store, &sid, 1).await;
    sid
}

/// Attaches to a session and returns the ok data with the session's
/// backfilled frames through the reported `last_seq`.
async fn attach_backfill(
    client: &mut Client<UnixStream>,
    id: &str,
    sid: &str,
) -> (serde_json::Value, Vec<EventFrame>) {
    common_wire::send_req(
        client,
        id,
        &Request::SessionAttach(SessionAttach {
            session: sid.to_owned(),
            after_seq: 0,
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = common_wire::next_res_collecting(client, &mut events, WAIT).await;
    assert!(res.ok, "session.attach failed: {res:?}");
    let data = res.data.unwrap();
    let last = data["last_seq"].as_u64().unwrap();
    let done = |events: &[EventFrame]| {
        events
            .iter()
            .filter(|e| e.sid == sid)
            .map(|e| e.seq)
            .max()
            .unwrap_or(0)
            >= last
    };
    while !done(&events) {
        match common_wire::next_frame(client, WAIT).await {
            Frame::Event(event) => events.push(event),
            other => panic!("expected an event frame, got {other:?}"),
        }
    }
    events.retain(|e| e.sid == sid);
    (data, events)
}

/// The fork's persisted render-prefix snapshot, parsed.
fn snapshot_frames(d: &Daemon, sid: &str) -> Vec<EventFrame> {
    let path = d
        .state_dir
        .join("sessions")
        .join(sid)
        .join("fork-prefix.jsonl");
    let data = std::fs::read_to_string(&path).unwrap();
    data.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn sessions_dir(d: &Daemon, sid: &str) -> PathBuf {
    d.state_dir.join("sessions").join(sid)
}

// Validation and auth over the wire.

#[tokio::test]
async fn a_fork_missing_or_misnaming_workspace_fails_decode_naming_the_field() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;

    let absent = Frame::Req(ReqFrame {
        v: 3,
        id: "w1".into(),
        r#type: "session.fork".into(),
        data: json!({"session": "s1"}),
    });
    c.send(&absent).await.unwrap();
    let res = common_wire::next_res(&mut c, WAIT).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("workspace"), "{res:?}");

    let outside = Frame::Req(ReqFrame {
        v: 3,
        id: "w2".into(),
        r#type: "session.fork".into(),
        data: json!({"session": "s1", "workspace": "shared"}),
    });
    c.send(&outside).await.unwrap();
    let res = common_wire::next_res(&mut c, WAIT).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(
        e.message.contains("`fresh` or `copy`"),
        "the refusal names the workspace vocabulary: {res:?}"
    );
}

#[tokio::test]
async fn fork_seq_violations_answer_invalid_naming_seq() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let sid = completed_parent(&d, &mut c).await;

    for (id, seq, expect) in [
        ("z", 0, "invalid seq: 0 is not an event seq"),
        ("p", 100_000, "past the log tail"),
        ("b", 1, "no conversation boundary at or before 1"),
    ] {
        let mut spec = fork_spec(&sid);
        spec.seq = Some(seq);
        let res = request(&mut c, id, &fork_req(spec)).await;
        let e = error(&res);
        assert_eq!(e.code, ErrorCode::Invalid, "{id}: {res:?}");
        assert!(e.message.contains(expect), "{id}: {res:?}");
    }
}

#[tokio::test]
async fn a_fork_engine_override_naming_no_adapter_answers_invalid() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let sid = completed_parent(&d, &mut c).await;

    let mut spec = fork_spec(&sid);
    spec.engine = Some("ghost".into());
    let res = request(&mut c, "e", &fork_req(spec)).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("invalid engine"), "{res:?}");
}

#[tokio::test]
async fn a_fork_resolving_no_profile_answers_invalid_and_a_supplied_one_provisions() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let sid = completed_parent(&d, &mut c).await;

    // The override names a registered adapter the parent never
    // profiled, and the request supplies none either.
    let mut spec = fork_spec(&sid);
    spec.engine = Some("other".into());
    let res = request(&mut c, "np", &fork_req(spec)).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("invalid profiles"), "{res:?}");
    assert!(e.message.contains("other"), "{res:?}");

    // A supplied profile entry for the override provisions the fork on
    // the override engine; the absent model inherits the boundary's.
    let mut spec = fork_spec(&sid);
    spec.engine = Some("other".into());
    spec.profiles = [("other".to_owned(), "default".to_owned())].into();
    let data = fork_ok(&mut c, "wp", spec).await;
    assert_eq!(data["mechanism"], json!("carry"));
    assert_eq!(data["engine"], json!("other"));
    assert_eq!(data["model"], json!("fake-1"));
}

#[tokio::test]
async fn unknown_and_invisible_parents_answer_not_found() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut host = host_client(&d.socket).await;
    let res = request(&mut host, "u", &fork_req(fork_spec("s999"))).await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);

    let key_a = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let key_b = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut a = keyed_client(&d.socket, &key_a.token).await;
    let sid = create_session(&mut a, "c1", &keyed_create()).await;
    wait_completed(&mut a, &sid).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    wait_anchors(&store, &sid, 1).await;

    // Another tenant's fork answers exactly as a missing session.
    let mut b = keyed_client(&d.socket, &key_b.token).await;
    let res = request(&mut b, "iv", &fork_req(fork_spec(&sid))).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::NotFound);
    assert_eq!(e.message, format!("session {sid} not found"));

    // The owner's fork provisions, recording the creating key as the
    // fork's owner.
    let data = fork_ok(&mut a, "own", fork_spec(&sid)).await;
    let fork_sid = data["session"].as_str().unwrap();
    let meta = store.read_meta(fork_sid).unwrap();
    assert_eq!(meta.owner.as_deref(), Some(key_a.key.id.as_str()));
}

#[tokio::test]
async fn a_keyed_fork_rejects_a_profiles_map_but_keeps_workspace() {
    let d = daemon(FAST_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut keyed = keyed_client(&d.socket, &minted.token).await;
    let sid = create_session(&mut keyed, "c1", &keyed_create()).await;
    wait_completed(&mut keyed, &sid).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    wait_anchors(&store, &sid, 1).await;

    let mut spec = fork_spec(&sid);
    spec.profiles = [("fake".to_owned(), "default".to_owned())].into();
    let res = request(&mut keyed, "kp", &fork_req(spec)).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("profiles"), "{res:?}");

    // `workspace` is a mode, not a host path: it stays available to
    // keyed callers.
    let mut spec = fork_spec(&sid);
    spec.workspace = ForkWorkspace::Copy;
    let data = fork_ok(&mut keyed, "kw", spec).await;
    assert_eq!(data["mechanism"], json!("carry"), "{data:?}");
}

#[tokio::test]
async fn a_broken_parent_log_answers_internal() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let sid = completed_parent(&d, &mut c).await;

    let log = d.state_dir.join("sessions").join(&sid).join("events.jsonl");
    let mut data = std::fs::read(&log).unwrap();
    data[0] = b'X';
    std::fs::write(&log, &data).unwrap();

    let res = request(&mut c, "br", &fork_req(fork_spec(&sid))).await;
    assert_eq!(error(&res).code, ErrorCode::Internal, "{res:?}");
}

#[tokio::test]
async fn the_capacity_ceiling_counts_successful_forks_and_a_failed_fork_frees_its_slot() {
    let d = daemon(FAST_SCRIPT, Some(2)).await;
    let mut host = host_client(&d.socket).await;
    // The completed parent is terminal and does not count.
    let parent = completed_parent(&d, &mut host).await;

    // An admitted fork that fails validation releases its slot: two
    // successful forks still fit under the ceiling afterwards.
    let mut early = fork_spec(&parent);
    early.seq = Some(1);
    let res = request(&mut host, "f0", &fork_req(early)).await;
    assert_eq!(error(&res).code, ErrorCode::Invalid, "{res:?}");
    let f1 = fork_ok(&mut host, "f1", fork_spec(&parent)).await;
    fork_ok(&mut host, "f2", fork_spec(&parent)).await;

    // Both forks rest non-terminal, so the ceiling is reached: forks
    // and creates answer exactly alike.
    for (id, req) in [("f3", fork_req(fork_spec(&parent))), ("c3", host_create())] {
        let res = request(&mut host, id, &req).await;
        let e = error(&res);
        assert_eq!(e.code, ErrorCode::Denied, "{id}: {res:?}");
        assert_eq!(e.reason.as_deref(), Some("at_capacity"), "{id}: {res:?}");
    }

    // Killing one fork frees its slot for the next.
    let res = request(
        &mut host,
        "kl",
        &Request::SessionKill(SessionKill {
            session: f1["session"].as_str().unwrap().to_owned(),
        }),
    )
    .await;
    assert!(res.ok, "kill failed: {res:?}");
    fork_ok(&mut host, "f4", fork_spec(&parent)).await;
}

// Carry-path provisioning.

#[tokio::test]
async fn a_fork_opens_with_the_exact_event_sequence_and_exposes_lineage() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    let boundary = wait_anchors(&store, &parent, 1).await[0].seq;

    let mut spec = fork_spec(&parent);
    spec.effort = Some("high".into());
    let data = fork_ok(&mut c, "f", spec).await;
    let fork_sid = data["session"].as_str().unwrap().to_owned();
    assert_eq!(data["seq"].as_u64().unwrap(), boundary);
    assert_eq!(data["mechanism"], json!("carry"));
    assert_eq!(data["engine"], json!("fake"));
    assert_eq!(data["model"], json!("fake-1"));

    // The fork's whole log is the opening sequence; it rests until its
    // first send and no kit was inherited.
    let (attach, events) = attach_backfill(&mut c, "at", &fork_sid).await;
    assert_eq!(
        attach["lineage"],
        json!({"parent": parent, "seq": boundary, "initiator": "operator"})
    );
    let kinds: Vec<&str> = events.iter().map(|e| e.r#type.as_str()).collect();
    assert_eq!(
        kinds,
        vec![
            "session.state",
            "session.lineage",
            "agent.started",
            "session.state"
        ]
    );
    assert_eq!(events[0].data["state"], json!("created"));
    let lineage = &events[1].data;
    assert_eq!(lineage["parent"], json!(parent));
    assert_eq!(lineage["seq"].as_u64().unwrap(), boundary);
    assert!(
        lineage.get("requested_seq").is_none(),
        "no request seq was given: {lineage:?}"
    );
    assert_eq!(lineage["initiator"], json!("operator"));
    assert_eq!(lineage["mechanism"], json!("carry"));
    assert_eq!(lineage["engine"], json!("fake"));
    assert_eq!(lineage["model"], json!("fake-1"));
    let started = &events[2].data;
    assert_eq!(started["agent_id"], json!("a1"));
    assert_eq!(started["source"], json!("ctx"));
    assert_eq!(started["engine"], json!("fake"));
    assert_eq!(started["model"], json!("fake-1"));
    assert_eq!(started["effort"], json!("high"));
    assert_eq!(events[3].data["state"], json!("waiting_input"));

    // The fork's meta rests at waiting_input with fresh counters and
    // its first anchor at the lineage seq.
    let meta = store.read_meta(&fork_sid).unwrap();
    assert_eq!(meta.state, SessionState::WaitingInput);
    let root = &meta.agents["a1"];
    assert_eq!(root.turns_used, 0);
    assert_eq!(
        root.anchors,
        vec![ForkAnchor {
            seq: events[1].seq,
            engine: "fake".to_owned(),
            model: "fake-1".to_owned(),
            native_session: None,
            path: None,
            bytes: None,
            sha256: None,
            usage_baseline: None,
        }]
    );

    // The list exposes lineage on the fork's row and not the parent's.
    let res = request(
        &mut c,
        "ls",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    assert!(res.ok, "session.list failed: {res:?}");
    let rows = res.data.unwrap()["sessions"].as_array().unwrap().clone();
    let row = |sid: &str| {
        rows.iter()
            .find(|r| r["session"] == json!(sid))
            .unwrap()
            .clone()
    };
    assert_eq!(
        row(&fork_sid)["lineage"],
        json!({"parent": parent, "seq": boundary, "initiator": "operator"})
    );
    assert!(row(&parent).get("lineage").is_none());
}

#[tokio::test]
async fn a_kitted_parent_hands_its_kit_snapshot_to_the_fork() {
    let d = daemon(FAST_SCRIPT, None).await;
    write_kit(&d.state_dir, "bare", "");
    let mut c = host_client(&d.socket).await;
    let create = Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        kit: Some("bare".into()),
        ..SessionSpec::default()
    }));
    let parent = create_session(&mut c, "c1", &create).await;
    wait_completed(&mut c, &parent).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    wait_anchors(&store, &parent, 1).await;

    let data = fork_ok(&mut c, "f", fork_spec(&parent)).await;
    let fork_sid = data["session"].as_str().unwrap();
    let events = store.events_after(fork_sid, 0).unwrap();
    let kinds: Vec<&str> = events.iter().map(|e| e.r#type.as_str()).collect();
    assert_eq!(
        kinds,
        vec![
            "session.state",
            "session.lineage",
            "session.kit",
            "agent.started",
            "session.state"
        ]
    );
    assert_eq!(events[2].data["name"], json!("bare"));
    let meta = store.read_meta(fork_sid).unwrap();
    assert_eq!(meta.kit.unwrap().name, "bare");
}

#[tokio::test]
async fn the_parent_records_the_fork_and_a_live_turn_completes_unaffected() {
    let d = daemon_scripted(&[
        lines(&[usage_line(0.01), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(2000), final_line("two"), EXIT_OK.to_owned()]),
    ])
    .await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    let boundary = wait_anchors(&store, &parent, 1).await[0].seq;

    // Forking the finished parent appends its record.
    let f1 = fork_ok(&mut c, "f1", fork_spec(&parent)).await;
    let forked = |events: &[Event]| {
        events
            .iter()
            .filter_map(|e| match e {
                Event::SessionForked(f) => Some(f.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let events = wait_until(&store, &parent, |events| forked(events).len() == 1).await;
    let record = &forked(&events)[0];
    assert_eq!(record.session, f1["session"].as_str().unwrap());
    assert_eq!(record.seq, boundary);

    // Reopen the parent into a slow second turn and fork mid-turn.
    let res = request(
        &mut c,
        "sd",
        &Request::SessionSend(SessionSend {
            session: parent.clone(),
            text: "again".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    assert!(res.ok, "send failed: {res:?}");
    wait_until(&store, &parent, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;
    let f2 = fork_ok(&mut c, "f2", fork_spec(&parent)).await;
    assert_eq!(
        f2["seq"].as_u64().unwrap(),
        boundary,
        "the running turn has not settled, so the first boundary is still the newest"
    );

    // The parent's running turn completes undisturbed, and both fork
    // records sit on its log.
    let events = wait_until(&store, &parent, |events| completions(events) == 2).await;
    assert_eq!(forked(&events).len(), 2);
}

#[tokio::test]
async fn the_fork_prefix_snapshot_filters_the_prefix_and_a_fork_of_fork_flattens() {
    let d = daemon_scripted(&[
        lines(&[text_line("one"), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[text_line("two"), final_line("two"), EXIT_OK.to_owned()]),
    ])
    .await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    let store = FsStore::open(&d.state_dir).unwrap();

    let f1 = fork_ok(&mut c, "f1", fork_spec(&parent)).await;
    let f1_sid = f1["session"].as_str().unwrap().to_owned();
    let boundary = f1["seq"].as_u64().unwrap();
    let snap1 = snapshot_frames(&d, &f1_sid);
    let kinds: Vec<&str> = snap1.iter().map(|f| f.r#type.as_str()).collect();
    assert_eq!(kinds, vec!["agent.input", "turn.started", "agent.text"]);
    assert_eq!(snap1[0].data["text"], json!("do the thing"));
    assert_eq!(snap1[2].data["text"], json!("one"));
    assert!(snap1.iter().all(|f| f.sid == parent));
    assert!(snap1.iter().all(|f| f.seq <= boundary));

    // Run one turn on the fork, then fork the fork: the new snapshot is
    // the parent fork's snapshot plus its own filtered slice, nothing
    // duplicated.
    let res = request(
        &mut c,
        "sd",
        &Request::SessionSend(SessionSend {
            session: f1_sid.clone(),
            text: "more".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    assert!(res.ok, "send failed: {res:?}");
    wait_until(&store, &f1_sid, |events| completions(events) == 1).await;
    let anchors = wait_anchors(&store, &f1_sid, 2).await;

    let mut spec = fork_spec(&f1_sid);
    spec.seq = Some(anchors[1].seq);
    let f2 = fork_ok(&mut c, "f2", spec).await;
    let f2_sid = f2["session"].as_str().unwrap().to_owned();
    assert_eq!(f2["seq"].as_u64().unwrap(), anchors[1].seq);
    let snap2 = snapshot_frames(&d, &f2_sid);
    assert_eq!(snap2[..snap1.len()], snap1[..]);
    let own: Vec<&EventFrame> = snap2[snap1.len()..].iter().collect();
    let own_kinds: Vec<&str> = own.iter().map(|f| f.r#type.as_str()).collect();
    assert_eq!(own_kinds, vec!["agent.input", "turn.started", "agent.text"]);
    assert_eq!(own[0].data["text"], json!("more"));
    assert_eq!(own[2].data["text"], json!("two"));
    assert!(own.iter().all(|f| f.sid == f1_sid));

    // The explicit request seq rides the fork's lineage event.
    let events = store.events_after(&f2_sid, 0).unwrap();
    assert_eq!(
        events[1].data["requested_seq"].as_u64().unwrap(),
        anchors[1].seq
    );
}

#[tokio::test]
async fn an_unreadable_parent_snapshot_surfaces_a_log_event_on_the_forks_opening() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;

    let f1 = fork_ok(&mut c, "f1", fork_spec(&parent)).await;
    let f1_sid = f1["session"].as_str().unwrap().to_owned();
    std::fs::remove_file(sessions_dir(&d, &f1_sid).join("fork-prefix.jsonl")).unwrap();

    // Forking the fork finds no parent snapshot to flatten in; the
    // fork still provisions and its opening carries the warning.
    let f2 = fork_ok(&mut c, "f2", fork_spec(&f1_sid)).await;
    let f2_sid = f2["session"].as_str().unwrap().to_owned();
    let (_, events) = attach_backfill(&mut c, "at", &f2_sid).await;
    let kinds: Vec<&str> = events.iter().map(|e| e.r#type.as_str()).collect();
    assert_eq!(
        kinds,
        vec![
            "session.state",
            "session.lineage",
            "log",
            "agent.started",
            "session.state"
        ]
    );
    let log = &events[2].data;
    assert_eq!(log["level"], json!("warn"));
    assert!(
        log["message"].as_str().unwrap().contains("own slice"),
        "the message names the truncation: {log:?}"
    );
}

#[tokio::test]
async fn a_fork_before_its_first_turn_forks_again_from_its_inherited_state() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    let store = FsStore::open(&d.state_dir).unwrap();

    let f1 = fork_ok(&mut c, "f1", fork_spec(&parent)).await;
    let f1_sid = f1["session"].as_str().unwrap().to_owned();
    let lineage_seq = store.events_after(&f1_sid, 0).unwrap()[1].seq;
    let anchors = store.read_meta(&f1_sid).unwrap().agents["a1"]
        .anchors
        .clone();
    assert_eq!(anchors.len(), 1);
    assert_eq!(anchors[0].seq, lineage_seq);

    let f2 = fork_ok(&mut c, "f2", fork_spec(&f1_sid)).await;
    assert_eq!(f2["seq"].as_u64().unwrap(), lineage_seq);
    assert_eq!(f2["engine"], json!("fake"));
    assert_eq!(f2["model"], json!("fake-1"));
    let f2_sid = f2["session"].as_str().unwrap();
    let meta = store.read_meta(f2_sid).unwrap();
    assert_eq!(meta.lineage.as_ref().unwrap().parent, f1_sid);
}

#[tokio::test]
async fn workspace_fresh_starts_empty_and_copy_clones_modes_and_symlinks() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;

    let src = sessions_dir(&d, &parent).join("workspace");
    std::fs::write(src.join("a.txt"), "alpha").unwrap();
    std::fs::set_permissions(src.join("a.txt"), std::fs::Permissions::from_mode(0o754)).unwrap();
    std::fs::create_dir(src.join("sub")).unwrap();
    std::fs::write(src.join("sub").join("inner.txt"), "beta").unwrap();
    std::os::unix::fs::symlink("a.txt", src.join("ln")).unwrap();
    std::fs::create_dir(src.join("locked")).unwrap();
    std::fs::write(src.join("locked").join("gated.txt"), "gamma").unwrap();
    std::fs::set_permissions(src.join("locked"), std::fs::Permissions::from_mode(0o555)).unwrap();

    let fresh = fork_ok(&mut c, "ff", fork_spec(&parent)).await;
    let fresh_ws = sessions_dir(&d, fresh["session"].as_str().unwrap()).join("workspace");
    assert!(fresh_ws.is_dir());
    assert_eq!(std::fs::read_dir(&fresh_ws).unwrap().count(), 0);

    let mut spec = fork_spec(&parent);
    spec.workspace = ForkWorkspace::Copy;
    let copied = fork_ok(&mut c, "fc", spec).await;
    let ws = sessions_dir(&d, copied["session"].as_str().unwrap()).join("workspace");
    assert_eq!(std::fs::read_to_string(ws.join("a.txt")).unwrap(), "alpha");
    let mode = std::fs::metadata(ws.join("a.txt"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o754);
    assert_eq!(
        std::fs::read_to_string(ws.join("sub").join("inner.txt")).unwrap(),
        "beta"
    );
    let ln = ws.join("ln");
    assert!(
        std::fs::symlink_metadata(&ln)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(std::fs::read_link(&ln).unwrap(), PathBuf::from("a.txt"));

    // The read-only directory clones with its children and its mode.
    assert_eq!(
        std::fs::read_to_string(ws.join("locked").join("gated.txt")).unwrap(),
        "gamma"
    );
    let locked_mode = std::fs::metadata(ws.join("locked"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(locked_mode, 0o555);

    // Reopen both read-only directories so the temp dirs clean up.
    for dir in [src.join("locked"), ws.join("locked")] {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

#[tokio::test]
async fn a_copy_fork_skips_fifos_and_sockets() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;

    let src = sessions_dir(&d, &parent).join("workspace");
    std::fs::write(src.join("kept.txt"), "kept").unwrap();
    nix::unistd::mkfifo(
        &src.join("pipe"),
        nix::sys::stat::Mode::from_bits_truncate(0o644),
    )
    .unwrap();
    let _sock = std::os::unix::net::UnixListener::bind(src.join("sock")).unwrap();

    // A blocking fifo open would wedge the fork past the harness
    // timeout; the clone must land promptly with only the file.
    let mut spec = fork_spec(&parent);
    spec.workspace = ForkWorkspace::Copy;
    let data = fork_ok(&mut c, "fs", spec).await;
    let ws = sessions_dir(&d, data["session"].as_str().unwrap()).join("workspace");
    assert_eq!(
        std::fs::read_to_string(ws.join("kept.txt")).unwrap(),
        "kept"
    );
    assert!(!ws.join("pipe").exists(), "the fifo is not cloned");
    assert!(!ws.join("sock").exists(), "the socket is not cloned");
}

#[tokio::test]
async fn an_external_workspace_parent_clones_into_the_forks_own_dir() {
    let d = daemon(FAST_SCRIPT, None).await;
    let external = TempDir::new().unwrap();
    std::fs::write(external.path().join("kept.txt"), "external").unwrap();
    let mut c = host_client(&d.socket).await;
    let create = Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        workspace: Some(external.path().to_string_lossy().into_owned()),
        ..SessionSpec::default()
    }));
    let parent = create_session(&mut c, "c1", &create).await;
    wait_completed(&mut c, &parent).await;
    let store = FsStore::open(&d.state_dir).unwrap();
    wait_anchors(&store, &parent, 1).await;

    let mut spec = fork_spec(&parent);
    spec.workspace = ForkWorkspace::Copy;
    let data = fork_ok(&mut c, "fx", spec).await;
    let fork_sid = data["session"].as_str().unwrap();

    // The clone lands in the fork's session-owned directory, and the
    // fork's config mounts no external path.
    let ws = sessions_dir(&d, fork_sid).join("workspace");
    assert_eq!(
        std::fs::read_to_string(ws.join("kept.txt")).unwrap(),
        "external"
    );
    assert_eq!(store.read_meta(fork_sid).unwrap().config.workspace, None);
}

#[tokio::test]
async fn recovery_after_fork_opening_waits_for_input_without_repeating_the_parent_prompt() {
    let d = daemon_with_fork_fault(ForkFault::CrashBeforeProjection).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    let res = request(&mut c, "f", &fork_req(fork_spec(&parent))).await;
    assert_eq!(error(&res).code, ErrorCode::Internal);
    drop(c);
    d.task.abort();
    assert!(d.task.await.unwrap_err().is_cancelled());
    let dir = d.state_dir.clone();
    let store = tokio::task::spawn_blocking(move || {
        let store = FsStore::open(&dir).unwrap();
        let meta = store.read_meta("s2").unwrap();
        assert!(meta.agents.is_empty());
        assert!(!meta.config.prompt.is_empty());
        assert_eq!(store.last_seq("s2").unwrap(), 4);
        store
    })
    .await
    .unwrap();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: d.state_dir,
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()))
        .engine(Arc::new(FakeEngine::new(FAST_SCRIPT)))
        .build()
        .await
        .unwrap();
    ctx.manager().adopt_session("s2").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta("s2").unwrap();
        assert_eq!(meta.state, SessionState::WaitingInput);
        assert!(meta.agents["a1"].queue.is_empty());
        assert_eq!(store.last_seq("s2").unwrap(), 4);
    })
    .await
    .unwrap();
    let next = ctx.fork_session(fork_spec("s2")).await.unwrap();
    assert_eq!(next.seq, 2);
}

#[tokio::test]
async fn a_staging_failure_answers_internal_and_leaves_no_session_behind() {
    let d = daemon_with_fork_fault(ForkFault::Append).await;
    let mut c = host_client(&d.socket).await;
    let parent = completed_parent(&d, &mut c).await;
    assert_eq!(parent, "s1");

    let res = request(&mut c, "f", &fork_req(fork_spec(&parent))).await;
    assert_eq!(error(&res).code, ErrorCode::Internal, "{res:?}");

    // No directory, no meta row, no list entry survives the failure.
    let store = FsStore::open(&d.state_dir).unwrap();
    let listing = store.list_sessions().unwrap();
    let names: Vec<&str> = listing
        .sessions
        .iter()
        .map(|(sid, _)| sid.as_str())
        .collect();
    assert_eq!(names, vec!["s1"]);
    assert!(listing.errors.is_empty(), "{:?}", listing.errors);
    assert!(!sessions_dir(&d, "s2").exists());
    assert!(matches!(
        store.read_meta("s2"),
        Err(StoreError::NotFound { .. })
    ));
}

// Resolution over real sessions, driven through the manager rig.

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn death_policy(resume_attempts: u32) -> Option<Policies> {
    Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    })
}

/// Polls the meta projection until the root agent holds `n` anchors.
async fn wait_anchors(store: &FsStore, sid: &str, n: usize) -> Vec<ForkAnchor> {
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        let anchors = store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
        if anchors.len() >= n {
            return anchors;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {n} anchors; got {anchors:#?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn input_seq(frames: &[EventFrame], text: &str) -> u64 {
    frames
        .iter()
        .find(|f| f.r#type == "agent.input" && f.data["text"] == json!(text))
        .unwrap()
        .seq
}

#[tokio::test]
async fn a_fork_at_a_mid_turn_inputs_seq_inherits_the_running_turns_exchange() {
    let rig = rig(&[
        lines(&[usage_line(0.01), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[
            sleep_line(1500),
            usage_line(0.01),
            final_line("two"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[usage_line(0.01), final_line("three"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("start"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;

    rig.manager
        .send(&sid, None, "keep going", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, ctx::wire::Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;
    // The second turn is sleeping; this input is accepted mid-turn and
    // consumed by the third.
    rig.manager
        .send(&sid, None, "edited", None, None, None, true, false)
        .await
        .unwrap();
    // The queued edit keeps the session running across the second
    // settle, so the third turn's end is the second completion.
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let anchors = wait_anchors(&rig.store, &sid, 3).await;

    let frames = rig.store.events_after(&sid, 0).unwrap();
    let edited = input_seq(&frames, "edited");
    assert!(
        anchors[0].seq < edited && edited < anchors[1].seq,
        "the input must sit inside the second turn's span: {edited} vs {anchors:#?}"
    );

    let meta = rig.store.read_meta(&sid).unwrap();
    let resolved = fork::resolve(&meta, &frames, Some(edited)).unwrap();
    assert_eq!(
        resolved.seq, anchors[1].seq,
        "the inherited history ends after the turn that was running at accept, \
         just before the consuming turn"
    );
}

/// The renderer-visible prefix up to a boundary: what a fork at that
/// boundary inherits.
fn inherited_prefix(frames: &[EventFrame], boundary: u64) -> Vec<u64> {
    frames
        .iter()
        .filter(|f| f.seq <= boundary)
        .filter(|f| match f.r#type.as_str() {
            "agent.input" | "turn.started" | "tool.started" | "tool.finished" => true,
            "agent.text" => f.data["final"] == json!(true),
            _ => false,
        })
        .map(|f| f.seq)
        .collect()
}

#[tokio::test]
async fn anchor_and_usage_rules_resolve_identical_inherited_history() {
    // Three usage-bearing settles: two clean, one an engine-reported
    // failure. Both rules see all three boundaries.
    let rig = rig(&[
        lines(&[usage_line(0.01), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[
            session_line("es-1"),
            usage_line(0.01),
            EXIT_FAILED.to_owned(),
        ]),
        lines(&[usage_line(0.01), final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("start");
    spec.policies = death_policy(0);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    rig.manager
        .send(&sid, None, "fail", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;
    rig.manager
        .send(&sid, None, "recover", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    wait_anchors(&rig.store, &sid, 3).await;

    let meta = rig.store.read_meta(&sid).unwrap();
    let mut usage_meta = meta.clone();
    usage_meta.agents.get_mut("a1").unwrap().anchors.clear();
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let tail = frames.last().unwrap().seq;
    for seq in 1..=tail {
        let by_anchor = fork::resolve(&meta, &frames, Some(seq));
        let by_usage = fork::resolve(&usage_meta, &frames, Some(seq));
        match (by_anchor, by_usage) {
            (Ok(a), Ok(u)) => assert_eq!(
                inherited_prefix(&frames, a.seq),
                inherited_prefix(&frames, u.seq),
                "seq {seq}: anchor rule gave {}, usage rule gave {}",
                a.seq,
                u.seq
            ),
            (Err(_), Err(_)) => {}
            (a, u) => panic!("rules disagree at seq {seq}: {a:?} vs {u:?}"),
        }
    }
}

#[tokio::test]
async fn lost_newest_anchors_degrade_to_usage_scanned_boundaries() {
    let turn = |text: &str| lines(&[usage_line(0.01), final_line(text), EXIT_OK.to_owned()]);
    let rig = rig(&[turn("one"), turn("two"), turn("three")]);
    let sid = rig
        .manager
        .create_session(create_spec("start"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    for (n, text) in [(2, "again"), (3, "once more")] {
        rig.manager
            .send(&sid, None, text, None, None, None, true, false)
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| completions(events) == n).await;
    }
    let anchors = wait_anchors(&rig.store, &sid, 3).await;

    // Drop the two newest anchors, as a failed meta write and a crash
    // would.
    let mut meta = rig.store.read_meta(&sid).unwrap();
    meta.agents.get_mut("a1").unwrap().anchors.truncate(1);
    rig.store.write_meta(&sid, &meta).unwrap();

    let meta = rig.store.read_meta(&sid).unwrap();
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let newest = fork::resolve(&meta, &frames, None).unwrap();
    assert_eq!(
        newest.seq, anchors[2].seq,
        "the settled tail stays reachable through its usage event"
    );
    assert_eq!(
        newest.native_session, None,
        "scanned boundaries are carry-only"
    );
    let mid = fork::resolve(&meta, &frames, Some(anchors[2].seq - 1)).unwrap();
    assert_eq!(mid.seq, anchors[1].seq);
    let kept = fork::resolve(&meta, &frames, Some(anchors[0].seq)).unwrap();
    assert_eq!(kept, anchors[0], "the surviving anchor resolves verbatim");
}

#[tokio::test]
async fn boundary_native_opening_recovers_the_planted_transcript_and_totals() {
    let (_dir, state_dir, config) = tokio::task::spawn_blocking(state).await.unwrap();
    let turn = |cost| {
        lines(&[
            session_line("es1"),
            usage_line(cost),
            final_line("answer"),
            EXIT_OK.to_owned(),
        ])
    };
    let engine = ScriptEngine::new(&[turn(0.01), turn(0.03)]).with_reported_totals();
    let path = state_dir.clone();
    let store = tokio::task::spawn_blocking(move || {
        Arc::new(ForkFailStore {
            inner: FsStore::open(&path).unwrap(),
            fault: ForkFault::CrashBeforeProjection,
        })
    })
    .await
    .unwrap();
    let ctx = Ctx::builder()
        .config(config)
        .store(store.clone())
        .driver(Arc::new(FakeDriver::new()))
        .engine(engine.clone())
        .build()
        .await
        .unwrap();
    let parent = ctx.create_session(create_spec("start")).await.unwrap();
    wait_anchors(&store.inner, parent.id(), 1).await;
    let files = store.clone();
    let id = parent.id().to_owned();
    tokio::task::spawn_blocking(move || {
        let dir = files
            .engine_state_dir(&id, "fake")
            .unwrap()
            .join("transcripts");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("es1.jsonl"), b"{}\n").unwrap();
    })
    .await
    .unwrap();
    parent.send("more").await.unwrap();
    let anchors = wait_anchors(&store.inner, parent.id(), 2).await;
    let totals = common_fake::usage_totals(0.03);
    assert_eq!(anchors[1].usage_baseline.as_ref(), Some(&totals));
    assert!(ctx.fork_session(fork_spec(parent.id())).await.is_err());
    let before = store.clone();
    tokio::task::spawn_blocking(move || {
        assert_eq!(before.last_seq("s2").unwrap(), 4);
        assert!(before.read_meta("s2").unwrap().agents.is_empty());
    })
    .await
    .unwrap();
    ctx.shutdown().await;

    let ctx = Ctx::builder()
        .config(Config {
            state_dir,
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()))
        .engine(engine)
        .build()
        .await
        .unwrap();
    ctx.manager().adopt_session("s2").await.unwrap();
    let meta = tokio::task::spawn_blocking(move || store.read_meta("s2").unwrap())
        .await
        .unwrap();
    let root = &meta.agents["a1"];
    assert_eq!(
        root.engine_sessions.get("fake").map(String::as_str),
        Some("es1")
    );
    assert_eq!(root.engine_marks["fake"], 2);
    assert_eq!(root.usage_baselines["fake"].session, "es1");
    assert_eq!(root.usage_baselines["fake"].totals, totals);
    let mut inherited = anchors[1].clone();
    inherited.seq = 2;
    assert_eq!(root.anchors, [inherited]);
    let next = ctx.fork_session(fork_spec("s2")).await.unwrap();
    assert_eq!(next.mechanism, ctx::wire::ForkMechanism::Native);
    ctx.shutdown().await;
}
