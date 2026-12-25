//! Carry delivery for the fork root: a carry fork's first turn replays
//! the prefix snapshot, later full replays (a lost-session fresh
//! restart, a first turn on a switched engine) render the snapshot
//! followed by the fork's own history, a same-engine resume with
//! interim history bridges own-log-only, and non-fork sessions are
//! untouched - the no-foreign-marks gate still short-circuits them and
//! a stray snapshot file changes nothing.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ctx::carry::CarryFraming;
use ctx::config::Config;
use ctx::engine::{Engine, SteerAdvert, SteerClass};
use ctx::fork::{FORK_PREFIX_FILE, read_prefix_snapshot};
use ctx::history::{HistoryScope, PageQuery, read_prefix};
use ctx::sandbox::SandboxDriver;
use ctx::session::{SessionError, SpawnSpec};
use ctx::store::{ForkAnchor, FsStore, Store};
use ctx::wire::{
    AgentCarry, AgentText, Delivery, Event, EventFrame, ForkMechanism, ForkWorkspace, Log,
    SessionState,
};
use ctx::{Ctx, ForkSpec};
use tempfile::TempDir;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_driver::FakeDriver;
use common_events::{assert_carry_follows_turn_started, completions};
use common_fake::{
    ALPHA_WINDOW, BETA_WINDOW, CountingStore, EXIT_OK, ScriptEngine, final_line, lines,
    session_line, sleep_line, text_line, two_engine_spec, wait_state, wait_until,
};

const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const REPLAY_END: &str = "=== end inherited context ===";
const BRIDGE_BEGIN: &str = "=== begin interim context ===";
const BRIDGE_END: &str = "=== end interim context ===";

struct ForkRig {
    ctx: Ctx,
    store: FsStore,
    state_dir: PathBuf,
    counting: Option<Arc<CountingStore>>,
    _dir: TempDir,
}

async fn rig(engines: &[&Arc<ScriptEngine>], counted: bool) -> ForkRig {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().to_owned();
    let mut builder = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>);
    let counting =
        counted.then(|| CountingStore::new(Arc::new(FsStore::open(&state_dir).unwrap())));
    if let Some(counting) = &counting {
        builder = builder.store(Arc::clone(counting) as Arc<dyn Store>);
    }
    for engine in engines {
        builder = builder.engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    let ctx = builder.build().await.unwrap();
    let store = FsStore::open(&state_dir).unwrap();
    ForkRig {
        ctx,
        store,
        state_dir,
        counting,
        _dir: dir,
    }
}

fn fork_spec(session: &str) -> ForkSpec {
    ForkSpec {
        session: session.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    }
}

/// Polls the meta projection until the root agent holds `n` anchors.
async fn wait_anchors(store: &FsStore, sid: &str, n: usize) -> Vec<ForkAnchor> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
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

/// Creates a parent session on alpha, waits it to completion, and
/// returns its sid once its first anchor is stamped.
async fn completed_parent(r: &ForkRig, other: &str) -> String {
    let parent = r
        .ctx
        .create_session(two_engine_spec("start the task", other))
        .await
        .unwrap();
    let sid = parent.id().to_owned();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    wait_anchors(&r.store, &sid, 1).await;
    sid
}

fn carries(events: &[Event]) -> Vec<AgentCarry> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentCarry(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

fn inputs(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) => Some(i.text.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_carry_forks_first_turn_replays_the_snapshot() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                r#"{"emit":{"type":"tool.started","data":{"agent_id":"x","call_id":"c1","tool":"bash","args":{"command":"cargo test"}}}}"#.to_owned(),
                r#"{"emit":{"type":"tool.output","data":{"call_id":"c1","chunk":"test result: FAILED"}}}"#.to_owned(),
                r#"{"emit":{"type":"tool.finished","data":{"call_id":"c1","ok":false,"result":{"exit_code":101}}}}"#.to_owned(),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("fork answered"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let parent = completed_parent(&r, "alpha").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Carry);
    fork.session.send("what did we do").await.unwrap();
    let sid = fork.session.id().to_owned();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 1).await;

    // The fork's first turn starts a fresh native session; the prompt
    // opens with the inherited history and the send's text rides after
    // the markers, never inside them.
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(a[1].engine_session, None);
    let (replay, rest) = a[1].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN));
    assert!(replay.contains("start the task"), "got {replay}");
    assert!(replay.contains("parent groundwork"), "got {replay}");
    assert!(!replay.contains("what did we do"), "got {replay}");
    assert!(rest.ends_with("what did we do"), "got {rest}");

    let carried = carries(&events);
    assert_eq!(carried.len(), 1, "one record for the delivered replay");
    assert_eq!(carried[0].agent_id, "a1");
    assert_eq!(carried[0].engine, "alpha");
    assert!(carried[0].tokens > 0 && carried[0].tokens <= carried[0].budget);
    assert_eq!(carried[0].framing, Some(CarryFraming::Replay));
    assert_eq!(carried[0].after, Some(0));
    assert!(
        carried[0].fork_prefix,
        "the replay opened with the snapshot"
    );
    assert_carry_follows_turn_started(&events);
    // The snapshot keeps the parent's command output beside the call.
    let snapshot = read_prefix_snapshot(
        &r.state_dir
            .join("sessions")
            .join(&sid)
            .join(FORK_PREFIX_FILE),
    )
    .unwrap();
    assert!(
        snapshot.iter().any(|f| f.r#type == "tool.output"),
        "got {snapshot:#?}"
    );
    // The replay is recorded on no event: the fork's inputs stay its
    // own sends alone.
    assert_eq!(inputs(&events), vec!["what did we do"]);
}

#[tokio::test]
async fn a_corrupt_snapshot_degrades_to_own_history_with_a_warn_event() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("fork answered"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let parent = completed_parent(&r, "alpha").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();

    // Corrupt the fork's staged prefix snapshot before its first send:
    // the reader rejects the unparseable line, so the inherited history
    // is unreadable at delivery time.
    std::fs::write(
        r.state_dir
            .join("sessions")
            .join(&sid)
            .join("fork-prefix.jsonl"),
        "not json\n",
    )
    .unwrap();

    fork.session.send("what did we do").await.unwrap();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 1).await;

    // The turn still completes on a fresh native session, and the replay
    // carries only the fork's own history: nothing from the parent, and
    // the send rides after whatever the empty replay renders.
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(a[1].engine_session, None);
    assert!(
        !a[1].prompt.contains("parent groundwork"),
        "got {}",
        a[1].prompt
    );
    assert!(
        !a[1].prompt.contains("start the task"),
        "got {}",
        a[1].prompt
    );
    assert!(
        a[1].prompt.ends_with("what did we do"),
        "got {}",
        a[1].prompt
    );

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].framing, Some(CarryFraming::Replay));
    assert!(
        !carried[0].fork_prefix,
        "an unreadable snapshot replays without the flag"
    );

    // The degrade is announced on the fork's log at warn level.
    let warned = events.iter().any(|e| {
        matches!(e, Event::Log(Log { level, message })
            if level == "warn"
                && message.contains(
                    "fork-prefix snapshot unreadable; the replay covers this session's own history only",
                ))
    });
    assert!(warned, "expected the degrade warn log; got {events:#?}");
}

#[tokio::test]
async fn a_fork_of_forks_first_turn_replays_the_flattened_snapshot_in_order() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                text_line("grandparent work"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                text_line("parent own work"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("phase three"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let grandparent = completed_parent(&r, "alpha").await;

    let f1 = r.ctx.fork_session(fork_spec(&grandparent)).await.unwrap();
    let f1_sid = f1.session.id().to_owned();
    f1.session.send("continue the task").await.unwrap();
    wait_until(&r.store, &f1_sid, |events| completions(events) == 1).await;
    wait_anchors(&r.store, &f1_sid, 2).await;

    let f2 = r.ctx.fork_session(fork_spec(&f1_sid)).await.unwrap();
    f2.session.send("sum it up").await.unwrap();
    let f2_sid = f2.session.id().to_owned();
    wait_until(&r.store, &f2_sid, |events| completions(events) == 1).await;

    // The flattened snapshot renders in file order: the grandparent's
    // exchange, then the intermediate fork's, then the send.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert_eq!(a[2].engine_session, None);
    let (replay, rest) = a[2].prompt.split_once(REPLAY_END).unwrap();
    let position = |needle: &str| {
        replay
            .find(needle)
            .unwrap_or_else(|| panic!("{needle} missing from {replay}"))
    };
    assert!(position("start the task") < position("grandparent work"));
    assert!(position("grandparent work") < position("continue the task"));
    assert!(position("continue the task") < position("parent own work"));
    assert!(rest.ends_with("sum it up"), "got {rest}");
}

#[tokio::test]
async fn a_lost_session_restart_on_a_fork_replays_snapshot_plus_own_history() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                session_line("alpha-f1"),
                text_line("fork own work"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
            // The resume: the engine says the session is gone, and the
            // process fails.
            lines(&[r#"{"lost_session":true}"#.to_owned(), "#exit 1".to_owned()]),
            // The retry, fresh.
            lines(&[
                session_line("alpha-f2"),
                final_line("recovered"),
                EXIT_OK.to_owned(),
            ]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let parent = completed_parent(&r, "alpha").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    fork.session.send("go").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    fork.session.send("keep going").await.unwrap();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 2).await;

    let a = alpha.specs();
    assert_eq!(a.len(), 4);
    // The second fork turn is an ordinary same-engine resume with no
    // interim history: no markers, no carry.
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-f1"));
    assert_eq!(a[2].prompt, "keep going");
    // The retry after the lost signal starts fresh and replays the
    // inherited history followed by the fork's own, the consumed send
    // included.
    assert_eq!(a[3].engine_session, None, "the retry starts fresh");
    let replay = &a[3].prompt;
    assert!(replay.contains(REPLAY_BEGIN), "got {replay}");
    assert!(replay.contains("parent groundwork"), "got {replay}");
    assert!(replay.contains("fork own work"), "got {replay}");
    assert!(replay.contains("keep going"), "got {replay}");

    // One record per delivered replay: the fork's first turn and the
    // lost-retry.
    let carried = carries(&events);
    assert_eq!(carried.len(), 2);
    assert_eq!(carried[0].engine, "alpha");
    assert_eq!(carried[1].engine, "alpha");
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn a_first_engine_switch_on_a_fork_replays_snapshot_plus_own_history() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                session_line("alpha-f1"),
                text_line("fork own work"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
        ],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let r = rig(&[&alpha, &beta], false).await;
    let parent = completed_parent(&r, "beta").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    fork.session.send("go").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    fork.session
        .send_with_engine("rewrite it", "beta", Some("fake-2"), None)
        .await
        .unwrap();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 2).await;

    // The first turn on the switched engine starts fresh and replays
    // the inherited history followed by the fork's own.
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None);
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN));
    assert!(replay.contains("parent groundwork"), "got {replay}");
    assert!(replay.contains("fork own work"), "got {replay}");
    assert!(rest.ends_with("rewrite it"), "got {rest}");

    let carried = carries(&events);
    assert_eq!(carried.len(), 2, "the first fork turn and the switch");
    assert_eq!(carried[1].engine, "beta");
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn a_same_engine_resume_with_interim_history_bridges_own_log_only() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                session_line("alpha-f1"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("phase three"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-f1"),
            text_line("beta interim work"),
            EXIT_OK.to_owned(),
        ])],
    );
    let r = rig(&[&alpha, &beta], false).await;
    let parent = completed_parent(&r, "beta").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    fork.session.send("go").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    fork.session
        .send_with_engine("over to beta", "beta", Some("fake-2"), None)
        .await
        .unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 2).await;
    fork.session
        .send_with_engine("back to alpha", "alpha", Some("fake-1"), None)
        .await
        .unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 3).await;

    // The switch back resumes the fork's stored session with a bridge
    // over only the interim events: no snapshot content re-sent.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-f1"));
    let (bridge, rest) = a[2].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains(BRIDGE_BEGIN));
    assert!(bridge.contains("beta interim work"), "got {bridge}");
    assert!(bridge.contains("over to beta"), "got {bridge}");
    assert!(!bridge.contains("parent groundwork"), "got {bridge}");
    assert!(!bridge.contains("inherited context"), "got {bridge}");
    assert!(rest.ends_with("back to alpha"), "got {rest}");
}

#[tokio::test]
async fn the_marks_gate_still_short_circuits_non_forks_and_bypasses_the_fork_root() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("phase two"), EXIT_OK.to_owned()]),
            lines(&[final_line("fork answered"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], true).await;
    let counting = r.counting.as_ref().unwrap();
    let parent = completed_parent(&r, "alpha").await;

    // A steady non-fork turn decides no-carry from the marks alone.
    let before = counting.events_after_reads();
    r.ctx
        .session(&parent)
        .await
        .unwrap()
        .send("again")
        .await
        .unwrap();
    wait_until(&r.store, &parent, |events| completions(events) == 2).await;
    assert_eq!(
        counting.events_after_reads(),
        before,
        "a non-fork turn with no foreign mark never reads the log"
    );
    wait_anchors(&r.store, &parent, 2).await;

    // The fork root has no foreign mark either, yet its first turn
    // reads the log once and delivers the replay.
    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    let before = counting.events_after_reads();
    fork.session.send("what did we do").await.unwrap();
    let events = wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    assert_eq!(
        counting.events_after_reads(),
        before + 1,
        "the fork root's first turn reads once for its replay"
    );
    assert_eq!(carries(&events).len(), 1);
    let a = alpha.specs();
    assert!(
        a[2].prompt.contains("parent groundwork"),
        "got {}",
        a[2].prompt
    );
}

#[tokio::test]
async fn an_injected_steer_at_the_boundary_renders_in_the_fork_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                sleep_line(3000),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("fork answered"), EXIT_OK.to_owned()]),
        ],
    )
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let r = rig(&[&alpha], false).await;
    let parent = r
        .ctx
        .create_session(two_engine_spec("start the task", "alpha"))
        .await
        .unwrap();
    let parent_sid = parent.id().to_owned();
    wait_state(&r.store, &parent_sid, SessionState::Running).await;
    let delivery = r
        .ctx
        .manager()
        .steer(&parent_sid, None, "steer toward tests", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);
    wait_until(&r.store, &parent_sid, |events| completions(events) == 1).await;
    wait_anchors(&r.store, &parent_sid, 1).await;

    let fork = r.ctx.fork_session(fork_spec(&parent_sid)).await.unwrap();
    assert_eq!(fork.mechanism, ForkMechanism::Carry);
    fork.session.send("what did we do").await.unwrap();
    let sid = fork.session.id().to_owned();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;

    // The boundary turn consumed the injection mid-flight, so the text
    // is inherited conversation and renders inside the replay.
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    let (replay, rest) = a[1].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("start the task"), "got {replay}");
    assert!(replay.contains("steer toward tests"), "got {replay}");
    assert!(!replay.contains("what did we do"), "got {replay}");
    assert!(rest.ends_with("what did we do"), "got {rest}");
}

#[tokio::test]
async fn a_queued_input_before_the_boundary_stays_out_of_the_fork_replay() {
    // No injected advertisement: a mid-turn steer degrades to the send
    // queue, so its input sits before the boundary yet awaits the next
    // turn - the parent's model never saw it.
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                sleep_line(3000),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                text_line("second phase work"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("fork answered"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let parent = r
        .ctx
        .create_session(two_engine_spec("start the task", "alpha"))
        .await
        .unwrap();
    let parent_sid = parent.id().to_owned();
    wait_state(&r.store, &parent_sid, SessionState::Running).await;
    let delivery = r
        .ctx
        .manager()
        .steer(&parent_sid, None, "queued midway", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Queued);
    // The queued text drains straight into the second turn, so the
    // session completes once, after both turns.
    wait_until(&r.store, &parent_sid, |events| completions(events) == 1).await;
    let anchors = wait_anchors(&r.store, &parent_sid, 2).await;

    let fork = r
        .ctx
        .fork_session(ForkSpec {
            seq: Some(anchors[0].seq),
            ..fork_spec(&parent_sid)
        })
        .await
        .unwrap();
    fork.session.send("what happened").await.unwrap();
    let sid = fork.session.id().to_owned();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;

    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    let (replay, rest) = a[2].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("start the task"), "got {replay}");
    assert!(replay.contains("parent groundwork"), "got {replay}");
    assert!(!replay.contains("queued midway"), "got {replay}");
    assert!(!replay.contains("second phase work"), "got {replay}");
    assert!(rest.ends_with("what happened"), "got {rest}");
}

#[tokio::test]
async fn the_forks_own_unconsumed_send_stays_out_of_its_full_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-p1"),
                text_line("parent groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[
                session_line("alpha-f1"),
                final_line("phase two"),
                EXIT_OK.to_owned(),
            ]),
            // The resume consuming the second send: a steer queues
            // during its sleep, then the engine loses the session.
            lines(&[
                sleep_line(3000),
                r#"{"lost_session":true}"#.to_owned(),
                "#exit 1".to_owned(),
            ]),
            // The retry, fresh, replaying snapshot plus own history.
            lines(&[
                session_line("alpha-f2"),
                final_line("recovered"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("drained"), EXIT_OK.to_owned()]),
        ],
    );
    let r = rig(&[&alpha], false).await;
    let parent = completed_parent(&r, "alpha").await;

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    fork.session.send("go").await.unwrap();
    wait_until(&r.store, &sid, |events| completions(events) == 1).await;
    fork.session.send("keep going").await.unwrap();
    wait_until(&r.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;
    let delivery = r
        .ctx
        .manager()
        .steer(&sid, None, "parting note", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Queued);
    wait_until(&r.store, &sid, |events| completions(events) == 2).await;

    // The retry sends the lost send after the replay, and leaves out the
    // note still awaiting a turn: the drop covers the fork's own slice.
    let a = alpha.specs();
    let retry = &a[3];
    assert_eq!(retry.engine_session, None, "the retry starts fresh");
    let (replay, rest) = retry.prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("parent groundwork"), "got {replay}");
    assert!(!replay.contains("keep going"), "got {replay}");
    assert!(rest.ends_with("\n\nkeep going"), "got {rest}");
    assert!(!retry.prompt.contains("parting note"), "got {rest}");
}

#[tokio::test]
async fn a_stray_snapshot_on_a_non_fork_session_changes_nothing() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-p1"),
            text_line("alpha history text"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let r = rig(&[&alpha, &beta], false).await;
    let parent = completed_parent(&r, "beta").await;

    // A snapshot file with recognizable content, planted where a fork
    // would hold one; the session has no lineage, so it is dead weight.
    let frame = EventFrame::new(
        "zz",
        1,
        &Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "planted contraband".to_owned(),
            r#final: Some(true),
        }),
    )
    .unwrap();
    std::fs::write(
        r.state_dir
            .join("sessions")
            .join(&parent)
            .join("fork-prefix.jsonl"),
        format!("{}\n", serde_json::to_string(&frame).unwrap()),
    )
    .unwrap();

    r.ctx
        .session(&parent)
        .await
        .unwrap()
        .send_with_engine("rewrite in rust", "beta", Some("fake-2"), None)
        .await
        .unwrap();
    let events = wait_until(&r.store, &parent, |events| completions(events) == 2).await;

    // The switch replay is exactly the non-fork delivery: own history,
    // the adapter-sized budget, and nothing from the stray file.
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None);
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN));
    assert!(replay.contains("alpha history text"), "got {replay}");
    assert!(!replay.contains("planted contraband"), "got {replay}");
    assert!(rest.ends_with("rewrite in rust"), "got {rest}");
    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[0].window, BETA_WINDOW);
    assert_eq!(carried[0].budget, BETA_WINDOW / 4);
    assert!(!carried[0].fallback);
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn every_agent_of_a_fork_pages_the_snapshot_by_position() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-p1"),
            r#"{"emit":{"type":"tool.started","data":{"agent_id":"x","call_id":"c1","tool":"bash","args":{"command":"cargo test"}}}}"#.to_owned(),
            r#"{"emit":{"type":"tool.output","data":{"call_id":"c1","chunk":"test result: FAILED"}}}"#.to_owned(),
            r#"{"emit":{"type":"tool.finished","data":{"call_id":"c1","ok":false,"result":{"exit_code":101}}}}"#.to_owned(),
            text_line("parent groundwork"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let r = rig(&[&alpha], false).await;
    let parent = completed_parent(&r, "alpha").await;
    let manager = r.ctx.manager();

    // A session that is not a fork has no prefix.
    let err = manager
        .history_scope(&parent, "a1", None, true)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::NoForkPrefix), "got {err:?}");

    let fork = r.ctx.fork_session(fork_spec(&parent)).await.unwrap();
    let sid = fork.session.id().to_owned();
    let scope = manager.history_scope(&sid, "a1", None, true).await.unwrap();
    let HistoryScope::Prefix(path) = scope else {
        panic!("expected the prefix, got {scope:?}");
    };
    assert_eq!(
        path,
        r.state_dir
            .join("sessions")
            .join(&sid)
            .join(FORK_PREFIX_FILE)
    );

    // A child spawned in the fork resolves the same snapshot.
    let child = manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("alpha".to_owned()),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "look back".to_owned(),
                agent: None,
            },
        )
        .await
        .unwrap();
    assert_ne!(child, "a1");
    assert_eq!(
        manager
            .history_scope(&sid, &child, None, true)
            .await
            .unwrap(),
        HistoryScope::Prefix(path.clone())
    );
    let snapshot = read_prefix_snapshot(&path).unwrap();
    let expected: Vec<(u64, String)> = (1..)
        .zip(&snapshot)
        .filter(|(_, f)| f.r#type != "tool.output")
        .map(|(pos, f)| (pos, f.r#type.clone()))
        .collect();
    assert!(expected.len() > 2, "got {snapshot:#?}");

    // One line per page, chained through `next`, in snapshot order.
    let mut query = PageQuery {
        limit: 1,
        ..PageQuery::default()
    };
    let mut paged = Vec::new();
    for _ in 0..=snapshot.len() {
        let page = read_prefix(&path, &query).unwrap();
        assert_eq!(page.lines.len(), 1);
        let line: serde_json::Value = serde_json::from_str(&page.lines[0]).unwrap();
        assert!(line.get("seq").is_none(), "got {line}");
        paged.push((
            line["pos"].as_u64().unwrap(),
            line["type"].as_str().unwrap().to_owned(),
        ));
        let Some(next) = page.next else { break };
        query.after = next.after;
        query.through = Some(next.through);
    }
    assert_eq!(paged, expected);

    // Streamed output, kept beside its call, is read when named.
    let output = PageQuery {
        kinds: vec!["tool.output".to_owned()],
        ..PageQuery::default()
    };
    let page = read_prefix(&path, &output).unwrap();
    assert_eq!(page.lines.len(), 1);
    assert!(page.lines[0].contains("test result: FAILED"));
}
