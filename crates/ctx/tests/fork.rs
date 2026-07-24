//! `session.fork` resolution, validation, and auth: boundary
//! resolution over anchors and the usage-scan fallback, create-style
//! field-naming validation, per-key visibility and keyed restrictions,
//! and the capacity gate - with provisioning still answering
//! unsupported after every check passes.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::fork;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::store::{ForkAnchor, FsStore, Store};
use ctx::wire::{
    AccountAssign, EngineDeathPolicy, ErrorCode, EventFrame, ForkWorkspace, Frame, Hello,
    KeyCreate, KeyCreateOk, Policies, ProfileCreate, ReqFrame, Request, ResFrame, SessionFork,
    SessionKill, SessionState, WireError,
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
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/wire.rs"]
mod common_wire;

use common_driver::FakeDriver;
use common_events::completions;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, sleep_line, usage_line, wait_state,
    wait_until,
};
use common_wire::{Client, connect};

const WAIT: Duration = Duration::from_secs(10);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// One fake turn that holds its session running well past the test.
const SLOW_SCRIPT: &str = "#sleep 30000\n{\"exit\":\"completed\"}\n";

const EXIT_FAILED: &str = r#"{"exit":"failed"}"#;

// Daemon scaffolding, shared with the scope tests' shape: a full core
// with the fake engine plus a second adapter, on a unix socket.

struct Daemon {
    _dir: TempDir,
    state_dir: PathBuf,
    socket: PathBuf,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn daemon(script: &str, max_sessions: Option<u32>) -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let state_dir = dir.path().join("state");
    let config = Config {
        state_dir: state_dir.clone(),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(script)))
        .engine(ScriptEngine::configured("other", &[], &[]))
        .build()
        .await
        .unwrap();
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
        _task: task,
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
async fn a_fork_resolving_no_profile_answers_invalid_and_a_supplied_one_passes() {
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

    // A supplied profile entry for the override passes validation; the
    // request then reaches the unimplemented provisioning step.
    let mut spec = fork_spec(&sid);
    spec.engine = Some("other".into());
    spec.profiles = [("other".to_owned(), "default".to_owned())].into();
    let res = request(&mut c, "wp", &fork_req(spec)).await;
    assert_eq!(error(&res).code, ErrorCode::Unsupported, "{res:?}");
}

#[tokio::test]
async fn a_fully_valid_fork_reaches_the_unimplemented_provisioning_step() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut c = host_client(&d.socket).await;
    let sid = completed_parent(&d, &mut c).await;

    let res = request(&mut c, "f", &fork_req(fork_spec(&sid))).await;
    assert_eq!(error(&res).code, ErrorCode::Unsupported, "{res:?}");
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

    // The owner's fork passes visibility and every validation, landing
    // on the unimplemented provisioning step.
    let res = request(&mut a, "own", &fork_req(fork_spec(&sid))).await;
    assert_eq!(error(&res).code, ErrorCode::Unsupported, "{res:?}");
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
    // keyed callers, so the request passes the gate and validation.
    let mut spec = fork_spec(&sid);
    spec.workspace = ForkWorkspace::Copy;
    let res = request(&mut keyed, "kw", &fork_req(spec)).await;
    assert_eq!(error(&res).code, ErrorCode::Unsupported, "{res:?}");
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
async fn the_capacity_ceiling_gates_forks_like_creates_and_a_failed_fork_frees_its_slot() {
    let d = daemon(SLOW_SCRIPT, Some(2)).await;
    let mut host = host_client(&d.socket).await;
    let s1 = create_session(&mut host, "c1", &host_create()).await;

    // Below the ceiling the fork is admitted, fails validation (the
    // running parent has no boundary yet), and releases its slot: the
    // next create still fits.
    let res = request(&mut host, "f1", &fork_req(fork_spec(&s1))).await;
    assert_eq!(error(&res).code, ErrorCode::Invalid, "{res:?}");
    let s2 = create_session(&mut host, "c2", &host_create()).await;

    // At capacity the fork answers exactly as a create does.
    for (id, req) in [("f2", fork_req(fork_spec(&s1))), ("c3", host_create())] {
        let res = request(&mut host, id, &req).await;
        let e = error(&res);
        assert_eq!(e.code, ErrorCode::Denied, "{id}: {res:?}");
        assert_eq!(e.reason.as_deref(), Some("at_capacity"), "{id}: {res:?}");
    }

    // A terminal session frees the slot for a fork.
    let res = request(
        &mut host,
        "kl",
        &Request::SessionKill(SessionKill { session: s2 }),
    )
    .await;
    assert!(res.ok, "kill failed: {res:?}");
    let res = request(&mut host, "f3", &fork_req(fork_spec(&s1))).await;
    assert_eq!(
        error(&res).code,
        ErrorCode::Invalid,
        "past the ceiling the fork reaches validation again: {res:?}"
    );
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

/// Polls the rig's meta projection until the root agent holds `n`
/// anchors.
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
        .send(&sid, None, "keep going", None, None, None, true)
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
        .send(&sid, None, "edited", None, None, None, true)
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
        lines(&[usage_line(0.01), EXIT_FAILED.to_owned()]),
        lines(&[usage_line(0.01), final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("start");
    spec.policies = death_policy(0);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    rig.manager
        .send(&sid, None, "fail", None, None, None, true)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;
    rig.manager
        .send(&sid, None, "recover", None, None, None, true)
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
            .send(&sid, None, text, None, None, None, true)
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
