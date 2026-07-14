//! The engine-switch carry on the delivery path: the first turn on a
//! switched engine gets the inherited history as a prompt prefix - a
//! bridge over the interim events when the target's stored native
//! session resumes, a full replay when it starts fresh (the lost-session
//! retry included) - the `agent.carry` record rides immediately before
//! that turn's `turn.started`, the budget chain keys off the adapter's
//! usable-window answer and clamps under its input-channel cap, and the
//! machinery is completely inert off the switch path.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::sync::Arc;

use ctx::engine::Engine;
use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{AgentCarry, CarryElision, Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, rig_with, session_line, wait_state,
    wait_until,
};

const ALPHA_WINDOW: u64 = 1000;
const BETA_WINDOW: u64 = 2000;

/// A rig serving both engines, alpha as the primary.
fn two_engine_rig(alpha: &Arc<ScriptEngine>, beta: &Arc<ScriptEngine>) -> Rig {
    let rig = rig_with(
        Arc::clone(alpha),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.manager
        .register_engine(Arc::clone(beta) as Arc<dyn Engine>);
    rig
}

/// A create spec whose root runs on alpha with both engines profiled.
fn two_engine_spec(prompt: &str, other: &str) -> ctx::wire::SessionCreate {
    let mut spec = create_spec(prompt);
    "alpha".clone_into(&mut spec.engine);
    spec.profiles = BTreeMap::from([
        ("alpha".to_owned(), "default".to_owned()),
        (other.to_owned(), "default".to_owned()),
    ]);
    spec
}

/// A script line emitting a final `agent.text` event; the session task
/// re-stamps the agent id.
fn text_line(text: &str) -> String {
    format!(
        r#"{{"emit":{{"type":"agent.text","data":{{"agent_id":"x","text":"{text}","final":true}}}}}}"#
    )
}

fn completions(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
        .count()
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

/// Every `agent.carry` must be the event immediately before its turn's
/// `turn.started`.
fn assert_carry_precedes_turn_started(events: &[Event]) {
    for (i, event) in events.iter().enumerate() {
        if matches!(event, Event::AgentCarry(_)) {
            assert!(
                matches!(events.get(i + 1), Some(Event::TurnStarted(_))),
                "agent.carry must immediately precede turn.started, got {:?}",
                events.get(i + 1)
            );
        }
    }
}

const BRIDGE_BEGIN: &str = "=== begin interim context ===";
const BRIDGE_END: &str = "=== end interim context ===";
const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const REPLAY_END: &str = "=== end inherited context ===";

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the bridge, replay, and inertness assertions"
)]
async fn a_switch_back_bridges_the_interim_events_onto_the_stored_session() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                text_line("alpha groundwork"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("phase two"), EXIT_OK.to_owned()]),
            lines(&[final_line("phase three"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-s1"),
            text_line("beta interim work"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = two_engine_rig(&alpha, &beta);
    let sid = rig
        .manager
        .create_session(two_engine_spec("start the task", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "over to beta",
            Some("fake-2"),
            Some("beta"),
            true,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    rig.manager
        .send(
            &sid,
            None,
            "back to alpha",
            Some("fake-1"),
            Some("alpha"),
            true,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 3).await;
    rig.manager
        .send(&sid, None, "one more thing", None, None, true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 4).await;

    // The first switch starts beta fresh with a full replay of alpha's
    // history; the drained send text rides after the markers, not inside.
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None);
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN));
    assert!(replay.contains("start the task"), "got {replay}");
    assert!(replay.contains("alpha groundwork"), "got {replay}");
    assert!(!replay.contains("over to beta"), "got {replay}");
    assert!(rest.ends_with("over to beta"), "got {rest}");

    // The switch back resumes alpha's stored session with a bridge over
    // only the interim events: beta's turn, never alpha's own history.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert_eq!(a[1].engine_session.as_deref(), Some("alpha-s1"));
    let (bridge, rest) = a[1].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains(BRIDGE_BEGIN));
    assert!(bridge.contains("over to beta"), "got {bridge}");
    assert!(bridge.contains("beta interim work"), "got {bridge}");
    assert!(!bridge.contains("alpha groundwork"), "got {bridge}");
    assert!(!bridge.contains("inherited context"), "got {bridge}");
    assert!(rest.ends_with("back to alpha"), "got {rest}");

    // A later same-engine turn is an untouched resume: no markers, no
    // third record - the machinery is inert off the switch path.
    assert_eq!(a[2].prompt, "one more thing");
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-s1"));

    let carried = carries(&events);
    assert_eq!(carried.len(), 2, "one record per delivered replay");
    assert_eq!(carried[0].agent_id, "a1");
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[0].budget, BETA_WINDOW / 4);
    assert_eq!(carried[0].window, BETA_WINDOW);
    assert!(!carried[0].fallback);
    assert_eq!(carried[1].engine, "alpha");
    assert_eq!(carried[1].budget, ALPHA_WINDOW / 4);
    assert_eq!(carried[1].window, ALPHA_WINDOW);
    assert!(!carried[1].fallback);
    for carry in &carried {
        assert!(carry.tokens > 0 && carry.tokens <= carry.budget);
        assert_eq!(
            carry.elision,
            CarryElision::default(),
            "the record fires with an empty elision when everything fit"
        );
    }
    assert_carry_precedes_turn_started(&events);

    // The replay is recorded on no event: agent.input stays the sends'
    // texts alone.
    assert_eq!(
        inputs(&events),
        vec![
            "start the task",
            "over to beta",
            "back to alpha",
            "one more thing"
        ]
    );
}

#[tokio::test]
async fn a_switch_back_with_no_interim_turns_resumes_untouched() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("phase two"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(&alpha, &beta);
    let sid = rig
        .manager
        .create_session(two_engine_spec("start here", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // Two empty-batch rebinds: over to beta and straight back, no turn
    // ever running on beta.
    rig.manager
        .run(&sid, None, Vec::new(), Some("fake-2"), Some("beta"), true)
        .await
        .unwrap();
    rig.manager
        .run(&sid, None, Vec::new(), Some("fake-1"), Some("alpha"), true)
        .await
        .unwrap();
    rig.manager
        .send(&sid, None, "carry on", None, None, true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(
        a[1].engine_session.as_deref(),
        Some("alpha-s1"),
        "the switch back resumes the same stored session"
    );
    assert_eq!(a[1].prompt, "carry on", "no carry markers on the prompt");
    assert!(beta.specs().is_empty());
    assert!(
        carries(&events).is_empty(),
        "an untouched resume emits no agent.carry"
    );
}

#[tokio::test]
async fn a_first_switch_to_a_new_engine_starts_fresh_with_a_full_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            text_line("alpha history text"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    // Beta reports no window, so the budget falls back to the assumed
    // conservative figure.
    let beta = ScriptEngine::configured("beta", &[], &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(&alpha, &beta);
    let sid = rig
        .manager
        .create_session(two_engine_spec("map the codebase", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "rewrite in rust",
            Some("fake-2"),
            Some("beta"),
            true,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None, "a fresh native session starts");
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN));
    assert!(replay.contains("map the codebase"), "got {replay}");
    assert!(replay.contains("alpha history text"), "got {replay}");
    assert!(!replay.contains("rewrite in rust"), "got {replay}");
    assert!(rest.ends_with("rewrite in rust"), "got {rest}");

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].agent_id, "a1");
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[0].window, 128_000, "the assumed fallback window");
    assert!(carried[0].fallback);
    assert_eq!(carried[0].budget, 32_000);
    assert!(carried[0].tokens > 0 && carried[0].tokens <= carried[0].budget);
    assert_eq!(carried[0].elision, CarryElision::default());
    assert_carry_precedes_turn_started(&events);
}

#[tokio::test]
async fn a_lost_stored_session_at_switch_back_retries_with_a_full_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                text_line("alpha early work"),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            // The switch-back resume: the engine says the session is
            // gone, and the process fails.
            lines(&[r#"{"lost_session":true}"#.to_owned(), "#exit 1".to_owned()]),
            // The retry, fresh.
            lines(&[
                session_line("alpha-s2"),
                final_line("recovered"),
                EXIT_OK.to_owned(),
            ]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-s1"),
            text_line("beta interim"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = two_engine_rig(&alpha, &beta);
    let sid = rig
        .manager
        .create_session(two_engine_spec("kick off", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "over to beta",
            Some("fake-2"),
            Some("beta"),
            true,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    rig.manager
        .send(
            &sid,
            None,
            "back to alpha",
            Some("fake-1"),
            Some("alpha"),
            true,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    // The switch-back tried the stored session with a bridge; the retry
    // after the lost signal started fresh with the full replay.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert_eq!(a[1].engine_session.as_deref(), Some("alpha-s1"));
    assert!(a[1].prompt.contains(BRIDGE_BEGIN), "got {}", a[1].prompt);
    assert_eq!(a[2].engine_session, None, "the retry starts fresh");
    let replay = &a[2].prompt;
    assert!(replay.contains(REPLAY_BEGIN), "got {replay}");
    assert!(replay.contains("alpha early work"), "got {replay}");
    assert!(replay.contains("beta interim"), "got {replay}");
    assert!(replay.contains("back to alpha"), "got {replay}");
    assert!(
        replay.contains("Continue the task from where it stopped."),
        "the continuation nudge follows the replay: {replay}"
    );

    // One record per delivered replay: beta's first-switch replay, the
    // bridge, the lost-retry replay.
    let carried = carries(&events);
    assert_eq!(carried.len(), 3);
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[1].engine, "alpha");
    assert_eq!(carried[2].engine, "alpha");
    assert_carry_precedes_turn_started(&events);

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"].engine_sessions.get("alpha").cloned(),
        Some("alpha-s2".to_owned())
    );
}

#[tokio::test]
async fn the_carry_budget_clamps_under_the_engines_input_char_cap() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            text_line("alpha history"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    // A huge window whose fraction dwarfs the input-channel cap: the
    // cap, not the window, must size the render.
    let gamma = ScriptEngine::capped("gamma", 400_000, 1_200, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(&alpha, &gamma);
    let sid = rig
        .manager
        .create_session(two_engine_spec("start small", "gamma"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "go", Some("fake-2"), Some("gamma"), true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].engine, "gamma");
    assert_eq!(carried[0].window, 400_000, "the window is the adapter's");
    assert!(!carried[0].fallback);
    assert_eq!(
        carried[0].budget, 400,
        "the budget clamps to floor(cap / 3), far under window / 4"
    );
    assert!(carried[0].tokens <= carried[0].budget);
    assert_eq!(carried[0].elision, CarryElision::default());
}
