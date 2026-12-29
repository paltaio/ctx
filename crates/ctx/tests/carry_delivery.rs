//! The engine-switch carry on the delivery path: the first turn on a
//! switched engine gets the inherited history as a prompt prefix - a
//! bridge over the interim events when the target's stored native
//! session resumes, a full replay when it starts fresh (the lost-session
//! retry included). A watched codex turn takes it instead as one
//! injected item ahead of the send, falling back to the prompt when
//! codex refuses it. The `agent.carry` record lands at delivery, after
//! that turn's `turn.started` and before its content, carrying the
//! framing, the log range it rendered, and the delivery channel; the
//! budget chain keys off the adapter's usable-window answer and clamps
//! under its input-channel cap, and the machinery is completely inert
//! off the switch path. The degradation
//! tiers and the structural floor are reachable through this real
//! delivery path, adoption restores the per-engine marks a switch-back
//! bridge slices from, and a turn that never delivered its carry - a
//! spawn failure, a cancel during provisioning, a codex `turn/start`
//! rejection - records nothing and stamps no mark, so the retry
//! re-renders from the same lower bound, while a delivered carry moves
//! the mark at once and is never carried again. The engine session a
//! replay's turn opens reaches the projection only with that mark.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::sync::Arc;

use ctx::carry::{CarryFraming, CarryOutput};
use ctx::engine::{Engine, InputCap, SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::server::EventHub;
use ctx::session::{ManagerConfig, SessionManager};
use ctx::store::{AgentMeta, SessionMeta, Store};
use ctx::wire::{
    AgentCarry, AgentEngine, AgentInput, AgentSource, AgentStarted, AgentText, CarryDelivery,
    CarryElision, Delivery, Event, EventFrame, Log, Policies, SessionCreate, SessionState,
    ToolFinished, ToolStarted, TurnStarted,
};
use serde_json::json;

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_antigravity;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_antigravity as agy;
use common_events::{assert_carry_follows_turn_started, completions};
use common_fake::{
    ALPHA_WINDOW, BETA_WINDOW, EXIT_OK, NUDGE, RecordingRunner, Rig, ScriptEngine,
    counting_two_engine_rig, decode, final_line, gate_line, lines, session_line, sleep_line,
    text_line, two_engine_rig, two_engine_spec, wait_root_row, wait_state, wait_text, wait_until,
};

/// Script lines emitting a bash `tool.started` and its `tool.finished`;
/// the session task re-stamps the agent id.
fn tool_lines(call: &str, command: &str) -> [String; 2] {
    [
        format!(
            r#"{{"emit":{{"type":"tool.started","data":{{"agent_id":"x","call_id":"{call}","tool":"bash","args":{{"command":"{command}"}}}}}}}}"#
        ),
        format!(
            r#"{{"emit":{{"type":"tool.finished","data":{{"call_id":"{call}","ok":true,"result":{{"exit_code":0}}}}}}}}"#
        ),
    ]
}

/// A script for one history turn: a bash tool call with a padded command
/// and a final text padded to `final_pad` bytes past its label.
fn history_turn(t: usize, final_pad: usize) -> String {
    let [started, finished] = tool_lines(&format!("c{t}"), &format!("cmd-{t} {}", "x".repeat(140)));
    lines(&[
        started,
        finished,
        text_line(&format!("final-{t} {}", "z".repeat(final_pad))),
        EXIT_OK.to_owned(),
    ])
}

/// Runs `turns - 1` follow-up turns on alpha after the create turn, then
/// switches to beta, returning the decoded events once beta's turn ends.
async fn run_history_then_switch(rig: &Rig, sid: &str, turns: usize) -> Vec<Event> {
    for t in 1..turns {
        rig.manager
            .send(
                sid,
                None,
                &format!("input-{t} step"),
                None,
                None,
                None,
                true,
                false,
            )
            .await
            .unwrap();
        wait_until(&rig.store, sid, |events| completions(events) == t + 1).await;
    }
    rig.manager
        .send(
            sid,
            None,
            "over to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, sid, |events| completions(events) == turns + 1).await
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

/// The seq and decoded record of each `agent.carry` frame.
fn carry_frames(frames: &[EventFrame]) -> Vec<(u64, AgentCarry)> {
    decode(frames)
        .into_iter()
        .zip(frames)
        .filter_map(|(event, frame)| match event {
            Event::AgentCarry(c) => Some((frame.seq, c)),
            _ => None,
        })
        .collect()
}

/// The seqs of every `turn.started` frame.
fn turn_seqs(frames: &[EventFrame]) -> Vec<u64> {
    decode(frames)
        .into_iter()
        .zip(frames)
        .filter_map(|(event, frame)| matches!(event, Event::TurnStarted(_)).then_some(frame.seq))
        .collect()
}

/// The seq of the `agent.input` frame with the given text.
fn input_seq(frames: &[EventFrame], text: &str) -> u64 {
    decode(frames)
        .into_iter()
        .zip(frames)
        .find_map(|(event, frame)| {
            matches!(event, Event::AgentInput(ref i) if i.text == text).then_some(frame.seq)
        })
        .unwrap()
}

/// The row a switch of the root to `engine` leaves ahead of its turn.
fn switched_to(engine: &str) -> Event {
    Event::AgentEngine(AgentEngine {
        agent_id: "a1".to_owned(),
        engine: engine.to_owned(),
        model: "fake-1".to_owned(),
        effort: None,
    })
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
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
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 3).await;
    rig.manager
        .send(&sid, None, "one more thing", None, None, None, true, false)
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
        assert_eq!(carry.delivery, Some(CarryDelivery::Prompt));
        assert!(!carry.fork_prefix);
    }
    assert_carry_follows_turn_started(&events);

    // The replay covers the whole log up to the read; the bridge covers
    // the slice past alpha's mark, which sits before the switch. Each
    // range ends at a frame read before its turn started, past the
    // send its turn drains.
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let recorded = carry_frames(&frames);
    let turns = turn_seqs(&frames);
    let (replay, bridge) = (&carried[0], &carried[1]);
    assert_eq!(replay.framing, Some(CarryFraming::Replay));
    assert_eq!(replay.after, Some(0));
    let through = replay.through.unwrap();
    assert!(through >= input_seq(&frames, "over to beta") && through < turns[1]);
    assert!(recorded[0].0 > turns[1] && recorded[0].0 < turns[2]);
    assert_eq!(bridge.framing, Some(CarryFraming::Bridge));
    let after = bridge.after.unwrap();
    assert!(after > input_seq(&frames, "start the task"));
    assert!(after < input_seq(&frames, "over to beta"));
    let through = bridge.through.unwrap();
    assert!(through >= input_seq(&frames, "back to alpha") && through < turns[2]);
    assert!(recorded[1].0 > turns[2] && recorded[1].0 < turns[3]);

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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("start here", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // Two empty-batch rebinds: over to beta and straight back, no turn
    // ever running on beta.
    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-1"),
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    rig.manager
        .send(&sid, None, "carry on", None, None, None, true, false)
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
#[expect(
    clippy::too_many_lines,
    reason = "one choreography walks the read count through switch, steady, and switch-back phases"
)]
async fn a_steady_no_carry_turn_start_never_reads_the_event_log() {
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
            lines(&[final_line("phase three"), EXIT_OK.to_owned()]),
            lines(&[final_line("phase four"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[
            lines(&[
                session_line("beta-s1"),
                text_line("beta interim work"),
                EXIT_OK.to_owned(),
            ]),
            lines(&[final_line("beta steady"), EXIT_OK.to_owned()]),
        ],
    );
    let rig = counting_two_engine_rig(&alpha, &beta);
    let sid = rig
        .manager
        .create_session(two_engine_spec("kick off", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.manager
        .send(&sid, None, "still on alpha", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert_eq!(
        rig.counting.events_after_reads(),
        0,
        "before any switch the marks gate alone decides"
    );

    rig.manager
        .send(
            &sid,
            None,
            "over to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 3).await;
    assert_eq!(
        rig.counting.events_after_reads(),
        1,
        "the first switch reads once for its replay"
    );

    rig.manager
        .send(&sid, None, "steady on beta", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 4).await;
    assert_eq!(
        rig.counting.events_after_reads(),
        1,
        "a steady post-switch turn decides no-carry without touching the log"
    );

    rig.manager
        .send(
            &sid,
            None,
            "back to alpha",
            Some("fake-1"),
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 5).await;
    assert_eq!(
        rig.counting.events_after_reads(),
        2,
        "the switch back reads once for its bridge"
    );
    // The steady beta turn did not blind the switch back: its bridge
    // still carries the interim work.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-s1"));
    let (bridge, rest) = a[2].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains(BRIDGE_BEGIN));
    assert!(bridge.contains("beta interim work"), "got {bridge}");
    assert!(rest.ends_with("back to alpha"), "got {rest}");

    rig.manager
        .send(&sid, None, "steady on alpha", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 6).await;
    assert_eq!(
        rig.counting.events_after_reads(),
        2,
        "steady turns after the bridge stay off the log"
    );
    let a = alpha.specs();
    assert_eq!(a[3].prompt, "steady on alpha", "no carry markers");
    assert_eq!(a[3].engine_session.as_deref(), Some("alpha-s1"));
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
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
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn an_injected_steer_renders_in_the_switch_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            sleep_line(3000),
            text_line("alpha history text"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    )
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("map the codebase", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let delivery = rig
        .manager
        .steer(&sid, None, "focus the map on auth", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;

    rig.manager
        .send(
            &sid,
            None,
            "rewrite in rust",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    // The injected input sits past its consuming turn's start in the
    // log, yet the running turn saw it: the replay renders it while the
    // switch's own send still rides after the markers.
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None);
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("map the codebase"), "got {replay}");
    assert!(replay.contains("focus the map on auth"), "got {replay}");
    assert!(!replay.contains("rewrite in rust"), "got {replay}");
    assert!(rest.ends_with("rewrite in rust"), "got {rest}");
}

#[tokio::test]
async fn a_steered_async_answer_renders_in_the_switch_replay() {
    let ask = json!({"ask": {
        "id": "nq-carry",
        "prompt": "Pick a color",
        "options": ["Blue"],
        "async": true,
    }});
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            ask.to_string(),
            sleep_line(3000),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    )
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("map the codebase", "beta"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    rig.harness
        .answer_question("nq-carry", json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    assert_eq!(alpha.steered_texts().len(), 1, "the answer joined the turn");

    rig.manager
        .send(
            &sid,
            None,
            "rewrite in rust",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let b = beta.specs();
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(
        replay.contains(r#"Answer to question nq-carry ("Pick a color"): Blue"#),
        "got {replay}"
    );
    assert!(rest.ends_with("rewrite in rust"), "got {rest}");
}

#[tokio::test]
async fn a_requeued_injected_answer_rides_the_switch_turn_input_not_its_replay() {
    let ask = json!({"ask": {
        "id": "nq-requeue",
        "prompt": "Pick a color",
        "options": ["Blue"],
        "async": true,
    }});
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            ask.to_string(),
            sleep_line(1500),
            text_line("alpha history text"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    )
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
    .refusing_steer();
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("map the codebase", "beta"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    // The running turn refuses the answer, which requeues still flagged
    // injected; the switch send queues behind it, so one beta turn
    // drains both.
    rig.harness
        .answer_question(
            "nq-requeue",
            json!({"Pick a color": {"selected": ["Blue"]}}),
        )
        .await
        .unwrap();
    rig.manager
        .send(
            &sid,
            None,
            "rewrite in rust",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1);
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("alpha history text"), "got {replay}");
    assert!(
        !replay.contains("Answer to question nq-requeue"),
        "got {replay}"
    );
    assert!(
        rest.contains(r#"[ctx] Answer to question nq-requeue ("Pick a color"): Blue"#),
        "got {rest}"
    );
    assert!(rest.ends_with("rewrite in rust"), "got {rest}");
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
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
            None,
            Some("alpha"),
            true,
            false,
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
    assert_eq!(replay.matches("back to alpha").count(), 1, "got {replay}");
    assert!(
        replay.ends_with("\n\nback to alpha"),
        "the send that never arrived follows the replay: {replay}"
    );

    // One record per delivered replay: beta's first-switch replay, the
    // bridge, the lost-retry replay.
    let carried = carries(&events);
    assert_eq!(carried.len(), 3);
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[1].engine, "alpha");
    assert_eq!(carried[2].engine, "alpha");
    assert_carry_follows_turn_started(&events);

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"].engine_sessions.get("alpha").cloned(),
        Some("alpha-s2".to_owned())
    );
}

#[tokio::test]
async fn the_carry_budget_clamps_to_what_the_send_leaves_of_the_input_cap() {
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
    let gamma = ScriptEngine::configured_windowed("gamma", 400_000, &[lines(&[EXIT_OK])])
        .with_input_cap(InputCap::Chars(1_200));
    let rig = two_engine_rig(
        &alpha,
        &gamma,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("start small", "gamma"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "go",
            Some("fake-2"),
            None,
            Some("gamma"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].engine, "gamma");
    assert_eq!(carried[0].window, 400_000, "the window is the adapter's");
    assert!(!carried[0].fallback);
    assert_eq!(
        carried[0].budget, 398,
        "a third of the cap less the send and its separator, far under window / 4"
    );
    assert!(carried[0].tokens <= carried[0].budget);
    assert_eq!(carried[0].elision, CarryElision::default());
}

#[tokio::test]
async fn an_oversized_message_delivers_trimmed_with_the_elision_on_the_record() {
    let big = format!("HEAD{}TAIL", "y".repeat(3000));
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            text_line(&big),
            EXIT_OK.to_owned(),
        ])],
    );
    // Window 1600 puts the budget at 400 tokens: the big message alone
    // overruns it, and the per-message cap of budget / 8 trims it.
    let beta = ScriptEngine::configured_windowed("beta", 1600, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            "go",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].budget, 400);
    assert!(carried[0].tokens <= carried[0].budget);
    let elision = &carried[0].elision;
    assert_eq!(elision.messages_trimmed, 1, "got {elision:?}");
    assert!(elision.trimmed_bytes > 0);
    assert_eq!(elision.old_tool_lines_dropped, 0);
    assert_eq!(elision.turns_collapsed, 0);
    assert_eq!(elision.inputs_dropped, 0);
    assert!(!elision.floor_overrun);

    let b = beta.specs();
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains("HEAD"), "the head survives the trim");
    assert!(replay.contains("TAIL"), "the tail survives the trim");
    assert!(
        replay.contains("[... ") && replay.contains("bytes trimmed"),
        "an explicit elision marker states the cut: {replay}"
    );
    assert!(!replay.contains(&"y".repeat(200)), "the body is cut");
    assert!(rest.ends_with("go"));
}

#[tokio::test]
async fn tool_lines_deliver_only_in_the_recent_tail_when_the_budget_bites() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &(0..8).map(|t| history_turn(t, 0)).collect::<Vec<_>>(),
    );
    // Window 2400 puts the budget at 600 tokens: under the full render
    // of eight tool-bearing turns, over the render with the three
    // pre-tail tool lines dropped.
    let beta = ScriptEngine::configured_windowed("beta", 2400, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("input-0 start", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let events = run_history_then_switch(&rig, &sid, 8).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].budget, 600);
    assert!(carried[0].tokens <= carried[0].budget);
    let elision = &carried[0].elision;
    assert_eq!(elision.old_tool_lines_dropped, 3, "got {elision:?}");
    assert_eq!(elision.turns_collapsed, 0);
    assert_eq!(elision.messages_trimmed, 0);
    assert_eq!(elision.inputs_dropped, 0);

    let prompt = &beta.specs()[0].prompt;
    for t in 0..3 {
        assert!(!prompt.contains(&format!("cmd-{t}")), "got {prompt}");
        assert!(prompt.contains(&format!("final-{t}")), "got {prompt}");
    }
    for t in 3..8 {
        assert!(prompt.contains(&format!("cmd-{t}")), "got {prompt}");
    }
    assert!(prompt.contains("input-0 start"));
}

#[tokio::test]
async fn old_turns_deliver_collapsed_to_their_input_lines_when_the_budget_bites() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &(0..8).map(|t| history_turn(t, 180)).collect::<Vec<_>>(),
    );
    // Window 3600 puts the budget at 900 tokens: dropping the pre-tail
    // tool lines is not enough, collapsing the pre-tail turns is.
    let beta = ScriptEngine::configured_windowed("beta", 3600, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("input-0 start", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let events = run_history_then_switch(&rig, &sid, 8).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].budget, 900);
    assert!(carried[0].tokens <= carried[0].budget);
    let elision = &carried[0].elision;
    assert_eq!(elision.turns_collapsed, 3, "got {elision:?}");
    assert_eq!(elision.old_tool_lines_dropped, 3);
    assert_eq!(elision.messages_trimmed, 0);
    assert_eq!(elision.inputs_dropped, 0);
    assert!(!elision.floor_overrun);

    let prompt = &beta.specs()[0].prompt;
    for t in 0..3 {
        assert!(
            prompt.contains(&format!("input-{t}")),
            "a collapsed turn keeps its input line: {prompt}"
        );
        assert!(!prompt.contains(&format!("final-{t}")), "got {prompt}");
    }
    for t in 3..8 {
        assert!(prompt.contains(&format!("input-{t}")), "got {prompt}");
        assert!(prompt.contains(&format!("final-{t}")), "got {prompt}");
        assert!(prompt.contains(&format!("cmd-{t}")), "got {prompt}");
    }
}

#[tokio::test]
async fn a_pathological_carry_budget_delivers_the_structural_floor() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            text_line("groundwork laid"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    // A fraction that puts the budget beneath the structural floor.
    let mut spec = two_engine_spec("kick off", "beta");
    spec.policies = Some(Policies {
        carry_budget: 0.001,
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "go",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].budget, 2, "floor(2000 x 0.001)");
    assert!(
        carried[0].elision.floor_overrun,
        "the elision names the overrun: {:?}",
        carried[0].elision
    );
    assert!(
        carried[0].tokens > carried[0].budget,
        "the floor delivers over the budget"
    );
    let b = beta.specs();
    let (replay, rest) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(replay.contains(REPLAY_BEGIN), "the framing still delivers");
    assert!(
        replay.contains("bytes trimmed"),
        "protected messages survive as marked remnants: {replay}"
    );
    assert!(rest.ends_with("go"), "the send's text still delivers");
    assert_carry_follows_turn_started(&events);
}

/// A running session's stored meta with one agent `a1` on `alpha` that
/// holds the given native session per engine.
fn stored_meta(config: SessionCreate, engine_sessions: &[(&str, &str)]) -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config,
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "alpha".to_owned(),
                model: "fake-1".to_owned(),
                effort: None,
                definition: None,
                tools: None,
                max_turns: None,
                system_prompt_extra: None,
                depth: 0,
                status: None,
                handoff_triggered: false,
                stop_cause: None,
                engine_sessions: engine_sessions
                    .iter()
                    .map(|&(engine, session)| (engine.to_owned(), session.to_owned()))
                    .collect(),
                engine_marks: BTreeMap::new(),
                turns_used: 0,
                spent_usd: 0.0,
                native: None,
                anchors: Vec::new(),
                usage_baselines: BTreeMap::new(),
                queue: Vec::new(),
                retry: None,
                rate_waited_s: 0,
                rate_backoff: 0,
                overload_waited_s: 0,
                overload_backoff: 0,
                input_turn: None,
                held: 0,
                unanchored: Vec::new(),
                ..AgentMeta::default()
            },
        )]),
        pins: BTreeMap::new(),
        kit: None,
    }
}

/// A row can hold an engine session without its mark, as earlier releases
/// stored a native fork. The session resumes without a bridge, and the log
/// says so.
#[tokio::test]
async fn a_resumed_session_without_a_mark_warns_that_it_gets_no_bridge() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("picked up"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut meta = stored_meta(
        two_engine_spec("adopt me", "beta"),
        &[("alpha", "alpha-s1"), ("beta", "beta-s1")],
    );
    let root = meta.agents.get_mut("a1").unwrap();
    root.engine_marks = BTreeMap::from([("alpha".to_owned(), 1)]);
    rig.store
        .create_session("s-unmarked", &meta, &BTreeMap::new())
        .unwrap();

    rig.manager.adopt_session("s-unmarked").await.unwrap();
    rig.manager
        .send(
            "s-unmarked",
            None,
            "switch back to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_state(&rig.store, "s-unmarked", SessionState::Completed).await;

    let specs = beta.specs();
    assert_eq!(specs[0].engine_session.as_deref(), Some("beta-s1"));
    assert_eq!(specs[0].prompt, "switch back to beta");
    let warnings = events.iter().filter(|e| {
        matches!(e, Event::Log(l) if l.level == "warn"
            && l.message.contains("beta session has no mark"))
    });
    assert_eq!(warnings.count(), 1, "{events:#?}");
}

#[tokio::test]
async fn adoption_restores_engine_marks_and_the_bridge_slices_from_them() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("picked up"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut meta = stored_meta(
        two_engine_spec("adopt me", "beta"),
        &[("alpha", "alpha-s1"), ("beta", "beta-s1")],
    );
    rig.store
        .create_session("s-marks", &meta, &BTreeMap::new())
        .unwrap();
    // The stored log: one turn on beta, then one on alpha, each engine's
    // mark at its own turn's end.
    let history = [
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "beta era task".to_owned(),
            ..AgentInput::default()
        }),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "beta era work".to_owned(),
            r#final: Some(true),
        }),
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "alpha era task".to_owned(),
            ..AgentInput::default()
        }),
        switched_to("alpha"),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "alpha era work".to_owned(),
            r#final: Some(true),
        }),
    ];
    let seqs: Vec<u64> = history
        .iter()
        .map(|e| rig.store.append_event("s-marks", e).unwrap().seq)
        .collect();
    meta.agents.get_mut("a1").unwrap().engine_marks =
        BTreeMap::from([("beta".to_owned(), seqs[2]), ("alpha".to_owned(), seqs[6])]);
    meta.applied_seq = seqs[6];
    rig.store.write_meta("s-marks", &meta).unwrap();

    rig.manager.adopt_session("s-marks").await.unwrap();
    rig.manager
        .send(
            "s-marks",
            None,
            "switch back to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, "s-marks", SessionState::Completed).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(
        b[0].engine_session.as_deref(),
        Some("beta-s1"),
        "the stored session resumes"
    );
    let (bridge, rest) = b[0].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains(BRIDGE_BEGIN));
    assert!(
        bridge.contains("alpha era task") && bridge.contains("alpha era work"),
        "the bridge starts at the restored mark: {bridge}"
    );
    assert!(
        !bridge.contains("beta era"),
        "nothing before the mark re-renders: {bridge}"
    );
    assert!(rest.ends_with("switch back to beta"), "got {rest}");
    assert!(alpha.specs().is_empty(), "no turn runs on alpha");
    let events = decode(&rig.store.events_after("s-marks", 0).unwrap());
    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].engine, "beta");
}

#[tokio::test]
async fn an_adopted_agent_starts_dirty_so_a_due_bridge_still_delivers() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[final_line("picked up"), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut meta = stored_meta(
        two_engine_spec("adopt me", "beta"),
        &[("alpha", "alpha-s1"), ("beta", "beta-s1")],
    );
    rig.store
        .create_session("s-dirty", &meta, &BTreeMap::new())
        .unwrap();
    // The stored log: one turn on alpha, then a beta interim turn past
    // alpha's mark; the previous daemon died before alpha ran again.
    let history = [
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "alpha era task".to_owned(),
            ..AgentInput::default()
        }),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "alpha era work".to_owned(),
            r#final: Some(true),
        }),
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "beta era task".to_owned(),
            ..AgentInput::default()
        }),
        switched_to("beta"),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "beta era work".to_owned(),
            r#final: Some(true),
        }),
    ];
    let seqs: Vec<u64> = history
        .iter()
        .map(|e| rig.store.append_event("s-dirty", e).unwrap().seq)
        .collect();
    meta.agents.get_mut("a1").unwrap().engine_marks =
        BTreeMap::from([("alpha".to_owned(), seqs[2]), ("beta".to_owned(), seqs[6])]);
    meta.applied_seq = seqs[6];
    rig.store.write_meta("s-dirty", &meta).unwrap();

    rig.manager.adopt_session("s-dirty").await.unwrap();
    rig.manager
        .send("s-dirty", None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, "s-dirty", SessionState::Completed).await;

    // A same-engine resume right after adoption still finds the interim
    // turn cycle and bridges it onto the stored session.
    let a = alpha.specs();
    assert_eq!(a.len(), 1);
    assert_eq!(a[0].engine_session.as_deref(), Some("alpha-s1"));
    let (bridge, rest) = a[0].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains(BRIDGE_BEGIN));
    assert!(
        bridge.contains("beta era task") && bridge.contains("beta era work"),
        "the interim cycle renders in the bridge: {bridge}"
    );
    assert!(
        !bridge.contains("alpha era"),
        "nothing before alpha's mark re-renders: {bridge}"
    );
    assert!(rest.ends_with("carry on"), "got {rest}");
    assert!(beta.specs().is_empty(), "no turn runs on beta");
}

/// Drops the rig's session manager in the middle of a turn, as a daemon
/// that dies does, and has another one adopt the session.
async fn restart(rig: Rig, engines: [&Arc<ScriptEngine>; 2], sid: &str) -> Rig {
    let manager = SessionManager::new(
        Arc::clone(&rig.store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        RecordingRunner::new(),
        ManagerConfig {
            state_dir: rig.state_dir().to_owned(),
            ..ManagerConfig::default()
        },
    );
    for engine in engines {
        manager.register_engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    let rig = rig.with_manager(Arc::new(manager));
    rig.manager.adopt_session(sid).await.unwrap();
    rig
}

async fn send_to(rig: &Rig, sid: &str, text: &str, engine: Option<&str>) {
    let model = engine.map(|_| "fake-1");
    let sent = rig
        .manager
        .send(sid, None, text, model, None, engine, true, false);
    sent.await.unwrap();
}

/// Starts on alpha and switches to beta, whose turn plays `cut` and then
/// hangs. Beta runs the `before` turns ahead of that one, and its later
/// turns say "beta next".
async fn hanging_on_beta(
    before: &[String],
    cut: &[String],
) -> (Rig, [Arc<ScriptEngine>; 2], String) {
    let turn = |session: &str, text: &str| {
        lines(&[session_line(session), text_line(text), EXIT_OK.to_owned()])
    };
    let mut scripts = before.to_vec();
    let mut hanging = vec![session_line("beta-s1")];
    hanging.extend_from_slice(cut);
    hanging.push(sleep_line(30_000));
    scripts.push(lines(&hanging));
    scripts.extend(vec![turn("beta-s1", "beta next"); 3]);
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            turn("alpha-s1", "alpha work"),
            turn("alpha-s1", "alpha more"),
        ],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &scripts).with_steer_advert(
        SteerAdvert {
            main: Some(SteerClass::Injected),
            native: None,
        },
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let spec = two_engine_spec("kick off", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    send_to(&rig, &sid, "over to beta", Some("beta")).await;
    for turn in 0..before.len() {
        wait_until(&rig.store, &sid, |events| completions(events) == turn + 2).await;
        send_to(&rig, &sid, "beta again", None).await;
    }
    wait_root_row(&rig.store, &sid, |row| {
        row.engine_sessions.contains_key("beta")
    })
    .await;
    (rig, [alpha, beta], sid)
}

/// Restarts the daemon during a beta turn, which has said `answer` if there
/// is one.
async fn restarted_on_beta(
    before: &[String],
    answer: Option<&str>,
) -> (Rig, [Arc<ScriptEngine>; 2], String) {
    let cut: Vec<String> = answer.into_iter().map(text_line).collect();
    let (rig, engines, sid) = hanging_on_beta(before, &cut).await;
    if let Some(answer) = answer {
        wait_text(&rig.store, &sid, answer).await;
    }
    let rig = restart(rig, engines.each_ref(), &sid).await;
    (rig, engines, sid)
}

/// An engine can run a call and finish its answer before it looks at a steer,
/// so nothing it says afterwards shows that it has. The steer is given
/// again, without what the engine said around it.
#[tokio::test]
async fn a_restart_gives_the_steers_of_the_cut_turn_again_whatever_followed_them() {
    let [started, finished] = tool_lines("c1", "make");
    let gate = gate_line("steered");
    let late = text_line("late");
    let cuts = [
        ("nothing", vec![]),
        ("text", vec![gate.clone(), late.clone()]),
        ("a call", vec![gate.clone(), started.clone(), late.clone()]),
        (
            "the end of a call",
            vec![
                started.clone(),
                gate.clone(),
                finished.clone(),
                started.clone(),
            ],
        ),
        (
            "the end of a call and text",
            vec![started, gate, finished, late],
        ),
    ];
    for (case, rest) in cuts {
        let mut cut = vec![text_line("the answer")];
        cut.extend(rest.iter().cloned());
        let (rig, engines, sid) = hanging_on_beta(&[], &cut).await;
        let first = usize::from(
            rest.first()
                .is_some_and(|line| line.contains("tool.started")),
        );
        let calls = |events: &[Event]| {
            let calls = events.iter().filter(|e| matches!(e, Event::ToolStarted(_)));
            calls.count()
        };
        wait_text(&rig.store, &sid, "the answer").await;
        wait_until(&rig.store, &sid, |events| calls(events) == first).await;
        let steered = rig.manager.steer(&sid, None, "mind the tests", false);
        assert_eq!(steered.await.unwrap().delivery, Delivery::Injected);
        rig.runner.open_gate("steered");
        let whole = rest
            .iter()
            .filter(|line| line.contains("tool.started"))
            .count();
        wait_until(&rig.store, &sid, |events| calls(events) == whole).await;
        if rest.last().is_some_and(|line| line.contains("late")) {
            wait_text(&rig.store, &sid, "late").await;
        }
        let rig = restart(rig, engines.each_ref(), &sid).await;
        send_to(&rig, &sid, "go on", None).await;
        wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

        let spec = engines[1].specs()[1].clone();
        assert_eq!(spec.engine_session.as_deref(), Some("beta-s1"), "{case}");
        let prompt = spec.prompt;
        assert!(prompt.starts_with(BRIDGE_BEGIN), "{case}: {prompt}");
        assert_eq!(prompt.matches("mind the tests").count(), 1, "{case}");
        for own in ["over to beta", "the answer", "late", "make"] {
            assert!(!prompt.contains(own), "{case}: {own} is in {prompt}");
        }
    }
}

/// The mark of an engine that an agent left without a session is zero,
/// whatever ran before it.
#[tokio::test]
async fn a_first_turn_on_another_engine_is_not_taken_for_the_engines_own() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[lines(&[EXIT_OK])]);
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut meta = stored_meta(
        two_engine_spec("adopt me", "beta"),
        &[("alpha", "alpha-s1")],
    );
    rig.store
        .create_session("s-zero", &meta, &BTreeMap::new())
        .unwrap();
    let input = |text: &str| {
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: text.to_owned(),
            ..AgentInput::default()
        })
    };
    let turn = |input: u64| {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: Some(vec![input]),
        })
    };
    let said = |text: &str| {
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: text.to_owned(),
            r#final: Some(true),
        })
    };
    let history = [
        Event::AgentStarted(AgentStarted {
            agent_id: "a1".to_owned(),
            parent_id: None,
            engine: "beta".to_owned(),
            source: AgentSource::Ctx,
            model: None,
            effort: None,
            name: None,
            depth: 0,
            definition: None,
            phase_index: None,
            phase_title: None,
        }),
        input("beta task"),
        turn(2),
        said("beta work"),
        switched_to("alpha"),
        input("alpha task"),
        turn(6),
        said("alpha work"),
    ];
    for event in &history {
        meta.applied_seq = rig.store.append_event("s-zero", event).unwrap().seq;
    }
    meta.agents.get_mut("a1").unwrap().engine_marks =
        BTreeMap::from([("alpha".to_owned(), 0), ("beta".to_owned(), 4)]);
    rig.store.write_meta("s-zero", &meta).unwrap();
    rig.manager.adopt_session("s-zero").await.unwrap();
    send_to(&rig, "s-zero", "go on", None).await;
    wait_state(&rig.store, "s-zero", SessionState::Completed).await;
    let prompt = alpha.specs()[0].prompt.clone();
    for text in ["beta task", "beta work"] {
        assert!(prompt.contains(text), "{text} is missing from {prompt}");
    }
}

#[tokio::test]
async fn a_restart_during_a_turn_does_not_hand_the_engine_its_own_work() {
    let first = lines(&[
        session_line("beta-s1"),
        text_line("beta first"),
        EXIT_OK.to_owned(),
    ]);
    // The cut turn is the one that got the carry, or one after it.
    for before in [vec![], vec![first]] {
        let turns = before.len() + 1;
        let (rig, [alpha, beta], sid) = restarted_on_beta(&before, Some("the answer")).await;
        send_to(&rig, &sid, "go on", None).await;
        wait_until(&rig.store, &sid, |events| completions(events) == turns + 1).await;
        let spec = beta.specs()[turns].clone();
        assert_eq!(spec.engine_session.as_deref(), Some("beta-s1"));
        assert_eq!(spec.prompt, "go on");

        // The other engine never saw that turn.
        send_to(&rig, &sid, "back to alpha", Some("alpha")).await;
        wait_until(&rig.store, &sid, |events| completions(events) == turns + 2).await;
        let bridge = alpha.specs()[1].prompt.clone();
        assert!(bridge.starts_with(BRIDGE_BEGIN), "got {bridge}");
        for text in ["over to beta", "the answer", "go on", "beta next"] {
            assert!(bridge.contains(text), "{text} is missing from {bridge}");
        }
    }
}

#[tokio::test]
async fn after_a_restart_only_the_other_engines_work_is_carried_back() {
    let (rig, [_alpha, beta], sid) = restarted_on_beta(&[], Some("the answer")).await;
    send_to(&rig, &sid, "back to alpha", Some("alpha")).await;
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    send_to(&rig, &sid, "beta once more", Some("beta")).await;
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    let spec = beta.specs()[1].clone();
    assert_eq!(spec.engine_session.as_deref(), Some("beta-s1"));
    let (bridge, rest) = spec.prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.starts_with(BRIDGE_BEGIN), "got {bridge}");
    for text in ["back to alpha", "alpha more"] {
        assert!(bridge.contains(text), "{text} is missing from {bridge}");
    }
    for text in ["over to beta", "the answer", "alpha work"] {
        assert!(!bridge.contains(text), "{text} is in {bridge}");
    }
    assert_eq!(rest, "\n\nbeta once more");
    // The recorded range starts past the engine's own turn.
    let carried = carries(&events);
    let answer = rig.store.events_after(&sid, 0).unwrap();
    let answer = decode(&answer)
        .into_iter()
        .zip(&answer)
        .find_map(|(e, frame)| {
            matches!(e, Event::AgentText(t) if t.text == "the answer").then_some(frame.seq)
        })
        .unwrap();
    assert!(carried.last().unwrap().after.unwrap() >= answer);
}

/// Nothing shows that the turn's prompt arrived, so the input is not taken
/// for known.
#[tokio::test]
async fn a_restart_during_a_turn_without_output_carries_its_input() {
    let (rig, [_alpha, beta], sid) = restarted_on_beta(&[], None).await;
    send_to(&rig, &sid, "go on", None).await;
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let prompt = beta.specs()[1].prompt.clone();
    assert!(prompt.starts_with(BRIDGE_BEGIN), "got {prompt}");
    assert_eq!(prompt.matches("over to beta").count(), 1, "got {prompt}");
    assert!(!prompt.contains("alpha work"), "got {prompt}");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the switch, the failed attempt, and its retry"
)]
async fn a_spawn_failure_retry_re_renders_the_same_bridge_slice() {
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
            // Popped by the switch-back turn whose spawn fails; never
            // played.
            lines(&[EXIT_OK]),
            lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let alpha_mark = rig.store.read_meta(&sid).unwrap().agents["a1"].engine_marks["alpha"];

    rig.runner.fail_next_spawn();
    rig.manager
        .send(
            &sid,
            None,
            "back to alpha",
            Some("fake-1"),
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    assert!(
        events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "the failed spawn rides the engine-death path"
    );
    // The failed attempt and its retry render the same bridge: the turn
    // that never ran stamped no mark, so beta's interim work is not
    // silently dropped.
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    for spec in &a[1..] {
        assert_eq!(
            spec.engine_session.as_deref(),
            Some("alpha-s1"),
            "both attempts resume the stored session"
        );
        let (bridge, _) = spec.prompt.split_once(BRIDGE_END).unwrap();
        assert!(bridge.contains(BRIDGE_BEGIN));
        assert!(bridge.contains("beta interim work"), "got {bridge}");
        assert!(!bridge.contains("alpha groundwork"), "got {bridge}");
    }
    let (bridge, rest) = a[2].prompt.split_once(BRIDGE_END).unwrap();
    assert!(
        !bridge.contains("back to alpha"),
        "the send is the retry's prompt, not history: {bridge}"
    );
    assert!(
        rest.ends_with("\n\nback to alpha"),
        "the send that never arrived follows the bridge: {rest}"
    );
    // The attempt that never ran delivered nothing and records nothing;
    // the retry's bridge starts at the same mark and reads through the
    // failed turn.
    let carried = carries(&events);
    assert_eq!(
        carried.len(),
        2,
        "one record per delivery: beta's replay and the retry's bridge"
    );
    assert_eq!(carried[1].engine, "alpha");
    assert_eq!(carried[1].framing, Some(CarryFraming::Bridge));
    assert_eq!(carried[1].after, Some(alpha_mark));
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let turns = turn_seqs(&frames);
    assert_eq!(turns.len(), 4);
    assert!(carried[1].through.unwrap() > turns[2]);
    assert!(carry_frames(&frames)[1].0 > turns[3]);
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the switch, the cancelled attempt, and its retry"
)]
async fn a_cancel_during_provisioning_records_no_carry_and_the_retry_bridges_from_the_same_mark() {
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
            // Popped by the switch-back turn whose spawn parks; never
            // played.
            lines(&[EXIT_OK]),
            lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let alpha_mark = rig.store.read_meta(&sid).unwrap().agents["a1"].engine_marks["alpha"];

    rig.runner.park_next_spawn();
    rig.manager
        .send(
            &sid,
            None,
            "back to alpha",
            Some("fake-1"),
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    while rig.runner.specs().len() < 3 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the spawn never parked"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::TurnInterrupted(_)))
    })
    .await;
    // The cancelled turn credited alpha with nothing.
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().agents["a1"].engine_marks["alpha"],
        alpha_mark
    );

    rig.manager
        .send(&sid, None, "try again", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    let (bridge, rest) = a[2].prompt.split_once(BRIDGE_END).unwrap();
    assert!(bridge.contains("beta interim work"), "got {bridge}");
    assert!(
        !bridge.contains("back to alpha"),
        "the cancelled turn's send is not history: {bridge}"
    );
    assert!(
        rest.ends_with("back to alpha\n\ntry again"),
        "the cancelled turn's send goes out with the next one: {rest}"
    );
    let carried = carries(&events);
    assert_eq!(
        carried.len(),
        2,
        "beta's replay and the retry's bridge; the cancelled attempt records nothing"
    );
    assert_eq!(carried[1].engine, "alpha");
    assert_eq!(carried[1].after, Some(alpha_mark));
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn a_delivered_bridge_is_not_carried_again_after_its_turn_dies() {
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
            // The switch-back turn takes its bridge, then dies.
            lines(&[text_line("half done"), "#exit 1".to_owned()]),
            lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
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
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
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
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    assert!(
        events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "the switch-back turn died"
    );
    let a = alpha.specs();
    assert_eq!(a.len(), 3);
    assert!(a[1].prompt.contains(BRIDGE_BEGIN), "got {}", a[1].prompt);
    // The resume nudge after the death resumes the same session with no
    // second bridge: the dead turn credited alpha.
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-s1"));
    assert!(!a[2].prompt.contains(BRIDGE_BEGIN), "got {}", a[2].prompt);
    assert_eq!(a[2].prompt, NUDGE);
    let carried = carries(&events);
    assert_eq!(carried.len(), 2, "beta's replay and the one bridge");
    assert_eq!(carried[1].framing, Some(CarryFraming::Bridge));
}

#[tokio::test]
async fn a_delivery_moves_the_engine_mark_before_the_turn_ends() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-s1"),
            sleep_line(3000),
            final_line("late"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| !carries(events).is_empty()).await;
    let through = carries(&events)[0].through.unwrap();

    // The projection holds the delivered range while the turn still
    // runs, so a restart now would never re-deliver it.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    let mark = loop {
        let meta = rig.store.read_meta(&sid).unwrap();
        if let Some(mark) = meta.agents["a1"].engine_marks.get("beta") {
            break *mark;
        }
        assert!(tokio::time::Instant::now() < deadline, "no beta mark");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    };
    assert_eq!(mark, through);
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        completions(&events),
        1,
        "the carrying turn is still running"
    );

    // The turn end then stamps the head past it.
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let meta = rig.store.read_meta(&sid).unwrap();
    assert!(meta.agents["a1"].engine_marks["beta"] > through);
}

#[tokio::test]
async fn a_codex_replay_whose_turn_start_is_rejected_drops_its_thread_and_replays_again() {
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
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[
            // The thread opens, the inject is refused, and then the
            // prompt fallback's input is refused too.
            lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-empty"}}}"#,
                r#"{"id":4,"error":{"code":-32600,"message":"invalid request"}}"#,
                r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#,
                EXIT_OK,
            ]),
            lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-2"}}}"#,
                r#"{"id":4,"result":{}}"#,
                r#"{"id":3,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#,
                r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"recovered","phase":"final_answer"}}}"#,
                r#"{"method":"turn/completed","params":{"turn":{"id":"tu-2","status":"completed"}}}"#,
                EXIT_OK,
            ]),
        ],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    // Both attempts start a fresh thread with the full replay: the
    // thread the refused turn opened never received the carry, so it is
    // dropped rather than resumed with no history.
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    for spec in &b {
        assert!(spec.watched, "the codex drive runs watched turns");
        assert_eq!(spec.engine_session, None);
        assert!(spec.prompt.contains(REPLAY_BEGIN), "got {}", spec.prompt);
        assert!(spec.prompt.contains("alpha history"), "got {}", spec.prompt);
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(Log { level, message })
            if level == "warn" && message.contains("engine session th-empty never received"))),
        "the dropped thread is reported: {events:#?}"
    );
    let carried = carries(&events);
    assert_eq!(carried.len(), 1, "only the accepted replay is recorded");
    assert_eq!(carried[0].engine, "beta");
    assert_eq!(carried[0].framing, Some(CarryFraming::Replay));
    assert_eq!(carried[0].after, Some(0));
    assert_eq!(carried[0].delivery, Some(CarryDelivery::Inject));
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let turns = turn_seqs(&frames);
    assert_eq!(turns.len(), 3);
    assert!(
        carried[0].through.unwrap() > turns[1],
        "the retry reads past the refused turn's start"
    );
    assert_carry_follows_turn_started(&events);
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("beta")
            .map(String::as_str),
        Some("th-2")
    );
}

#[tokio::test]
async fn a_codex_replay_thread_reaches_the_projection_only_with_its_delivery() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[lines(&[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#,
            r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
            // The stderr marker lands on the log after the thread line
            // is processed; the pause holds the inject's ack back.
            "#sleep 200",
            "#stderr thread open, inject not acked",
            "#sleep 1500",
            r#"{"id":4,"result":{}}"#,
            r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
            "#sleep 1500",
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer"}}}"#,
            r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
            EXIT_OK,
        ])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();

    // Between the thread response and the inject's ack, the projection
    // holds no beta session: a restart here must replay into a fresh
    // thread, not resume one that never received the agent's history.
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::Log(Log { message, .. })
                if message.contains("thread open, inject not acked"))
        })
    })
    .await;
    assert!(carries(&events).is_empty(), "the ack has not arrived");
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine_sessions.get("beta"), None);
    assert_eq!(meta.agents["a1"].engine_marks.get("beta"), None);

    // The inject's ack files the thread and the mark in one projection
    // write.
    let events = wait_until(&rig.store, &sid, |events| !carries(events).is_empty()).await;
    let carried = carries(&events);
    assert_eq!(carried[0].framing, Some(CarryFraming::Replay));
    let through = carried[0].through.unwrap();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    let meta = loop {
        let meta = rig.store.read_meta(&sid).unwrap();
        if meta.agents["a1"].engine_sessions.contains_key("beta") {
            break meta;
        }
        assert!(tokio::time::Instant::now() < deadline, "no beta session");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    };
    assert_eq!(meta.agents["a1"].engine_sessions["beta"], "th-1");
    assert_eq!(meta.agents["a1"].engine_marks.get("beta"), Some(&through));
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        completions(&events),
        1,
        "the carrying turn is still running"
    );
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
}

#[tokio::test]
async fn an_input_interrupted_before_its_carry_arrived_is_carried_back() {
    let turn = |text: &str| {
        lines(&[
            session_line("alpha-s1"),
            final_line(text),
            EXIT_OK.to_owned(),
        ])
    };
    let scripts = [turn("phase one"), turn("phase two")];
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &scripts);
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[lines(&[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#,
            r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
            "#stderr inject not acked",
            "#sleep 30000",
        ])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("kick off", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let switch = |text, engine| {
        let model = Some("fake-1");
        rig.manager
            .send(&sid, None, text, model, None, Some(engine), true, false)
    };
    switch("over to beta", "beta").await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::Log(Log { message, .. }) if message.contains("not acked")))
    })
    .await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    switch("back to alpha", "alpha").await.unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let spec = &alpha.specs()[1];
    assert_eq!(spec.engine_session.as_deref(), Some("alpha-s1"));
    let prompt = &spec.prompt;
    assert!(prompt.contains(BRIDGE_BEGIN), "got {prompt}");
    assert_eq!(prompt.matches("over to beta").count(), 1, "got {prompt}");
}

/// A drive whose engine gets the prompt some time after its process starts.
struct LatePrompt {
    name: &'static str,
    engine: fn(&[String]) -> Arc<ScriptEngine>,
    session: &'static str,
    /// Plays a whole turn, on a new conversation or a stored one.
    done: fn(bool, &str) -> String,
    /// Plays a turn up to where the session is known and the prompt is not
    /// out, on a new conversation or a stored one. `None` when such a turn
    /// has its prompt from the start.
    waits: fn(bool) -> Option<Vec<String>>,
}

const OPENCODE: &str = "ses_01a2ab20000070008000000000000001";

/// The last line a turn of [`LatePrompt::waits`] prints before it hangs.
const WAITS: &str = "the prompt is not out";

fn opencode_acp_opening() -> Vec<String> {
    vec![
        json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": OPENCODE}}).to_string(),
    ]
}

fn opencode_acp_done(_resumed: bool, text: &str) -> String {
    let idle = |id: u64| {
        json!({"jsonrpc": "2.0", "id": id, "error": {
            "code": -32603,
            "message": r#"Internal error: {"queued":0,"owed":0,"dropped":0}"#,
            "data": {"service": "command", "errorName": "CommandExecutionError"},
        }})
    };
    let update = |update: serde_json::Value| {
        json!({"jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": OPENCODE, "update": update}})
    };
    let mut script = opencode_acp_opening();
    let rest = [
        update(json!({"sessionUpdate": "available_commands_update",
            "availableCommands": [{"name": "ctx-turn-hold", "description": "2"}]})),
        json!({"jsonrpc": "2.0", "id": 3, "result": {"configOptions": []}}),
        idle(5),
        update(
            json!({"sessionUpdate": "agent_message_chunk", "messageId": "m1",
            "content": {"type": "text", "text": text}}),
        ),
        json!({"jsonrpc": "2.0", "id": 6, "result": {"stopReason": "end_turn",
            "usage": {"inputTokens": 15, "outputTokens": 5, "totalTokens": 20}}}),
        json!({"jsonrpc": "2.0", "id": 100,
            "result": {"outcome": "promptRequired", "reason": "noRunningTurn"}}),
        idle(101),
    ];
    script.extend(rest.iter().map(ToString::to_string));
    script.push("#drain".to_owned());
    lines(&script)
}

fn opencode_run_done(_resumed: bool, text: &str) -> String {
    let record = |kind: &str, at: u64, part: serde_json::Value| {
        json!({"type": kind, "timestamp": at, "sessionID": OPENCODE, "part": part}).to_string()
    };
    lines(&[
        record("step_start", 1, json!({"type": "step-start"})),
        record("text", 2, json!({"type": "text", "text": text})),
        record(
            "step_finish",
            3,
            json!({"type": "step-finish", "reason": "stop", "cost": 0.0001,
                "tokens": {"input": 10, "output": 2, "reasoning": 0,
                    "cache": {"read": 0, "write": 0}}}),
        ),
    ])
}

const LATE_PROMPTS: [LatePrompt; 3] = [
    LatePrompt {
        name: "opencode acp",
        engine: ScriptEngine::opencode_acp,
        session: OPENCODE,
        done: opencode_acp_done,
        waits: |_| Some(opencode_acp_opening()),
    },
    LatePrompt {
        name: "opencode run",
        engine: ScriptEngine::opencode_run,
        session: OPENCODE,
        done: opencode_run_done,
        // The lookup of the stored session prints nothing.
        waits: |resumed| resumed.then(Vec::new),
    },
    LatePrompt {
        name: "antigravity acp",
        engine: ScriptEngine::antigravity_acp,
        session: agy::SID,
        done: |resumed, text| {
            if resumed {
                agy::resumed_done(text)
            } else {
                agy::done(text)
            }
        },
        waits: |resumed| {
            let session = agy::handshake().into_iter().take(3);
            Some(if resumed {
                vec![agy::initialized(), agy::resumed()]
            } else {
                session.collect()
            })
        },
    },
];

/// Waits until the running turn has printed [`WAITS`], and so has everything
/// ahead of it behind it.
async fn wait_for_the_late_prompt(rig: &Rig, sid: &str) {
    let raw = rig.state_dir().join("sessions").join(sid).join("raw");
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let printed = std::fs::read_dir(&raw).unwrap().any(|log| {
            let log = std::fs::read_to_string(log.unwrap().path()).unwrap();
            log.lines().any(|line| line == WAITS)
        });
        if printed {
            return;
        }
        assert!(tokio::time::Instant::now() < deadline, "no turn waits");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// A turn that owes a carry is cut, by an interrupt or by the death of the
/// daemon, after the engine opened its session and before it got the prompt.
/// The next turn carries the same history and the lost input, once.
async fn a_cut_before_the_prompt_keeps_the_carry(drive: &LatePrompt, bridge: bool, dies: bool) {
    let name = format!("{}, bridge {bridge}, daemon dies {dies}", drive.name);
    let Some(mut cut) = (drive.waits)(bridge) else {
        return;
    };
    cut.extend([format!("#stderr {WAITS}"), sleep_line(30_000)]);
    let alpha_turn = |text: &str| {
        lines(&[
            session_line("alpha-s1"),
            text_line(text),
            EXIT_OK.to_owned(),
        ])
    };
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[alpha_turn("alpha work"), alpha_turn("alpha more")],
    );
    let mut scripts = Vec::new();
    if bridge {
        scripts.push((drive.done)(false, "beta work"));
    }
    scripts.push(lines(&cut));
    scripts.push((drive.done)(bridge, "beta next"));
    scripts.push((drive.done)(true, "beta last"));
    let beta = (drive.engine)(&scripts).named("beta");
    let mut rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("kick off", "beta"))
        .await
        .unwrap();
    let mut done = 1;
    wait_until(&rig.store, &sid, |events| completions(events) == done).await;
    if bridge {
        for (text, engine) in [("first visit", "beta"), ("back to alpha", "alpha")] {
            send_to(&rig, &sid, text, Some(engine)).await;
            done += 1;
            wait_until(&rig.store, &sid, |events| completions(events) == done).await;
        }
    }
    let before = carries(&decode(&rig.store.events_after(&sid, 0).unwrap())).len();
    assert_eq!(before, if bridge { 2 } else { 0 }, "{name}");

    send_to(&rig, &sid, "over to beta", Some("beta")).await;
    wait_for_the_late_prompt(&rig, &sid).await;
    if dies {
        rig = restart(rig, [&alpha, &beta], &sid).await;
    } else {
        rig.manager.interrupt(&sid, None).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    }
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(carries(&events).len(), before, "{name}: none was delivered");

    send_to(&rig, &sid, "go on", None).await;
    done += 1;
    let events = wait_until(&rig.store, &sid, |events| completions(events) == done).await;
    let turn = beta.specs().pop().unwrap();
    let prompt = &turn.prompt;
    let (begin, work, framing, session) = if bridge {
        let session = Some(drive.session);
        (BRIDGE_BEGIN, "alpha more", CarryFraming::Bridge, session)
    } else {
        (REPLAY_BEGIN, "alpha work", CarryFraming::Replay, None)
    };
    assert_eq!(turn.engine_session.as_deref(), session, "{name}");
    for part in [begin, work, "over to beta"] {
        let count = prompt.matches(part).count();
        assert_eq!(count, 1, "{name}: {part:?} in {prompt}");
    }
    assert!(prompt.ends_with("go on"), "{name}: {prompt}");
    let carried = carries(&events);
    assert_eq!(carried.len(), before + 1, "{name}");
    let last = carried.last().unwrap();
    assert_eq!(last.framing, Some(framing), "{name}");
    assert_eq!(last.delivery, Some(CarryDelivery::Prompt), "{name}");

    // It has arrived now, so nothing is carried again.
    send_to(&rig, &sid, "and then", None).await;
    done += 1;
    let events = wait_until(&rig.store, &sid, |events| completions(events) == done).await;
    let turn = beta.specs().pop().unwrap();
    assert_eq!(turn.prompt, "and then", "{name}");
    assert_eq!(
        turn.engine_session.as_deref(),
        Some(drive.session),
        "{name}"
    );
    assert_eq!(carries(&events).len(), before + 1, "{name}");
}

#[tokio::test]
async fn an_interrupt_ahead_of_a_late_prompt_keeps_the_bridge() {
    for drive in &LATE_PROMPTS {
        a_cut_before_the_prompt_keeps_the_carry(drive, true, false).await;
    }
}

#[tokio::test]
async fn an_interrupt_ahead_of_a_late_prompt_keeps_the_replay() {
    for drive in &LATE_PROMPTS {
        a_cut_before_the_prompt_keeps_the_carry(drive, false, false).await;
    }
}

#[tokio::test]
async fn a_daemon_death_ahead_of_a_late_prompt_keeps_the_carry() {
    for drive in &LATE_PROMPTS {
        for bridge in [true, false] {
            a_cut_before_the_prompt_keeps_the_carry(drive, bridge, true).await;
        }
    }
}

/// App-server lines answering a watched codex turn on `thread` through
/// its final message: the handshake, the thread response, the inject
/// response when given, then the `turn/start` acknowledgment.
fn app_server_turn(thread: &str, inject: Option<&str>, text: &str) -> String {
    let mut script = vec![
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        json!({"id": 2, "result": {"thread": {"id": thread}}}).to_string(),
    ];
    script.extend(inject.map(str::to_owned));
    script.extend([
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        json!({"method": "item/completed", "params": {"item": {
            "type": "agentMessage", "id": "msg-1", "text": text, "phase": "final_answer",
        }}})
        .to_string(),
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#
            .to_owned(),
        EXIT_OK.to_owned(),
    ]);
    lines(&script)
}

/// The inject's acknowledgment.
const INJECT_OK: &str = r#"{"id":4,"result":{}}"#;

/// The `warn` log messages naming a failed inject.
fn inject_warnings(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(Log { level, message })
                if level == "warn" && message.contains("thread/inject_items") =>
            {
                Some(message.as_str())
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn watched_codex_turns_take_replays_and_bridges_by_inject() {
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
            lines(&[final_line("phase three"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[
            app_server_turn("th-1", Some(INJECT_OK), "phase two"),
            app_server_turn("th-1", Some(INJECT_OK), "phase four"),
        ],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("kick off", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    for (n, (text, model, engine)) in [
        ("over to beta", "fake-2", "beta"),
        ("back to alpha", "fake-1", "alpha"),
        ("beta again", "fake-2", "beta"),
    ]
    .into_iter()
    .enumerate()
    {
        rig.manager
            .send(
                &sid,
                None,
                text,
                Some(model),
                None,
                Some(engine),
                true,
                false,
            )
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| completions(events) == n + 2).await;
    }
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());

    // The fresh thread takes the replay and the resumed thread the
    // bridge, each split into the carry and the send.
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    assert!(b.iter().all(|spec| spec.watched));
    assert_eq!(b[0].engine_session, None);
    assert_eq!(b[1].engine_session.as_deref(), Some("th-1"));
    let replay = b[0].carry.as_ref().unwrap();
    assert!(replay.text.contains(REPLAY_BEGIN), "got {}", replay.text);
    assert_eq!(replay.send, "over to beta");
    let bridge = b[1].carry.as_ref().unwrap();
    assert!(bridge.text.contains(BRIDGE_BEGIN), "got {}", bridge.text);
    assert!(bridge.text.contains("back to alpha"), "got {}", bridge.text);
    assert_eq!(bridge.send, "beta again");

    let carried = carries(&events);
    assert_eq!(carried.len(), 3, "replay, bridge to alpha, bridge to beta");
    assert_eq!(
        carried
            .iter()
            .map(|c| (c.engine.as_str(), c.framing, c.delivery))
            .collect::<Vec<_>>(),
        vec![
            (
                "beta",
                Some(CarryFraming::Replay),
                Some(CarryDelivery::Inject)
            ),
            (
                "alpha",
                Some(CarryFraming::Bridge),
                Some(CarryDelivery::Prompt)
            ),
            (
                "beta",
                Some(CarryFraming::Bridge),
                Some(CarryDelivery::Inject)
            ),
        ]
    );
    assert_carry_follows_turn_started(&events);
    assert!(inject_warnings(&events).is_empty(), "{events:#?}");
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine_sessions["beta"], "th-1");
}

#[tokio::test]
async fn a_refused_inject_delivers_the_carry_in_the_prompt() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[app_server_turn(
            "th-1",
            Some(r#"{"id":4,"error":{"code":-32600,"message":"Invalid request: items"}}"#),
            "done",
        )],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let warned = inject_warnings(&events);
    assert_eq!(warned.len(), 1, "{events:#?}");
    assert!(warned[0].contains("Invalid request: items"), "{warned:?}");
    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].framing, Some(CarryFraming::Replay));
    assert_eq!(carried[0].delivery, Some(CarryDelivery::Prompt));
    assert_carry_follows_turn_started(&events);
}

#[tokio::test]
async fn an_injected_carry_whose_turn_start_is_refused_is_not_carried_again() {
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
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[
            // The inject lands, then the input is refused.
            lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
                INJECT_OK,
                r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#,
                EXIT_OK,
            ]),
            app_server_turn("th-1", None, "recovered"),
        ],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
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
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    // The refused turn dies like any turn whose input never started,
    // but the thread holds the carry: the next turn resumes it with
    // nothing carried.
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(Log { level, message })
                if level == "error" && message.contains("input rejected"))),
        "the refused turn failed: {events:#?}"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].engine_session, None);
    assert!(b[0].carry.is_some());
    assert_eq!(b[1].engine_session.as_deref(), Some("th-1"));
    assert_eq!(b[1].carry, None);
    let carried = carries(&events);
    assert_eq!(carried.len(), 1, "delivered once: {carried:?}");
    assert_eq!(carried[0].delivery, Some(CarryDelivery::Inject));
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine_sessions["beta"], "th-1");
}

/// Script lines emitting a failed bash call's `tool.started` and its
/// `tool.finished` with an exit code and output.
fn failing_tool_lines(call: &str, command: &str, exit_code: i64, output: &str) -> [String; 2] {
    let started = json!({"emit": {"type": "tool.started", "data": {
        "agent_id": "x", "call_id": call, "tool": "bash", "args": {"command": command},
    }}});
    let finished = json!({"emit": {"type": "tool.finished", "data": {
        "call_id": call, "ok": false, "result": {"exit_code": exit_code, "output": output},
    }}});
    [started.to_string(), finished.to_string()]
}

#[tokio::test]
async fn a_failed_command_carries_its_last_lines_under_the_default_output_policy() {
    let output_lines: Vec<String> = (1..=14).map(|i| format!("cargo line {i}")).collect();
    let output = format!("{}\n", output_lines.join("\n"));
    let [started, finished] = failing_tool_lines("c1", "cargo test", 101, &output);
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            started,
            finished,
            text_line("the tests fail"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("fix the tests", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The create named no output policy; the session stores the default.
    let policies = rig.manager.session_policies(&sid).await.unwrap();
    assert_eq!(policies.carry_output, Some(CarryOutput::FailedTail));
    let stored = rig.store.read_meta(&sid).unwrap().config.policies.unwrap();
    assert_eq!(stored.carry_output, Some(CarryOutput::FailedTail));

    rig.manager
        .send(
            &sid,
            None,
            "over to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1);
    let (replay, _) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(
        replay.contains(&format!(
            "[tool] bash: cargo test -> exit 101\n[output tail]\n{}\n",
            output_lines[4..].join("\n")
        )),
        "got {replay}"
    );
    assert!(!replay.contains("cargo line 4\n"), "got {replay}");
    assert!(replay.contains("Tool outputs are omitted except the last lines of failed commands;"));
    let carried = carries(&events);
    assert_eq!(carried.len(), 1);
    assert_eq!(carried[0].elision, CarryElision::default());
}

#[tokio::test]
async fn a_create_naming_an_output_policy_stores_it_unchanged() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[final_line("done"), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("keep every tail", "beta");
    spec.policies = Some(Policies {
        carry_output: Some(CarryOutput::AllTail),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policies = rig.manager.session_policies(&sid).await.unwrap();
    assert_eq!(policies.carry_output, Some(CarryOutput::AllTail));
    let stored = rig.store.read_meta(&sid).unwrap().config.policies.unwrap();
    assert_eq!(stored.carry_output, Some(CarryOutput::AllTail));
    assert_eq!(
        serde_json::to_value(&stored).unwrap()["carry_output"],
        "all-tail"
    );
}

#[tokio::test]
async fn a_session_stored_without_an_output_policy_carries_no_command_output() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("picked up"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut config = two_engine_spec("stored before the policy", "beta");
    config.policies = Some(serde_json::from_value(json!({"carry_budget": 0.25})).unwrap());
    let mut meta = stored_meta(config, &[("alpha", "alpha-s1")]);
    rig.store
        .create_session("s-legacy", &meta, &BTreeMap::new())
        .unwrap();
    let history = [
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "legacy task".to_owned(),
            ..AgentInput::default()
        }),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::ToolStarted(ToolStarted {
            agent_id: "a1".to_owned(),
            call_id: "c1".to_owned(),
            tool: "bash".to_owned(),
            args: json!({"command": "cargo test"}),
            display_name: None,
        }),
        Event::ToolFinished(ToolFinished {
            call_id: "c1".to_owned(),
            ok: false,
            result: Some(json!({"exit_code": 101, "output": "LEGACY-OUTPUT\n"})),
            error: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "legacy work".to_owned(),
            r#final: Some(true),
        }),
    ];
    let mut last = 0;
    for event in &history {
        last = rig.store.append_event("s-legacy", event).unwrap().seq;
    }
    meta.agents.get_mut("a1").unwrap().engine_marks = BTreeMap::from([("alpha".to_owned(), last)]);
    meta.applied_seq = last;
    rig.store.write_meta("s-legacy", &meta).unwrap();

    rig.manager.adopt_session("s-legacy").await.unwrap();
    rig.manager
        .send(
            "s-legacy",
            None,
            "switch to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, "s-legacy", SessionState::Completed).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].engine_session, None, "beta starts fresh with a replay");
    let (replay, _) = b[0].prompt.split_once(REPLAY_END).unwrap();
    assert!(
        replay.contains("[tool] bash: cargo test -> exit 101"),
        "got {replay}"
    );
    assert!(!replay.contains("[output tail]"), "got {replay}");
    assert!(!replay.contains("LEGACY-OUTPUT"), "got {replay}");
    assert!(replay.contains("Tool outputs are omitted; the workspace"));
}

#[tokio::test]
async fn boundary_replay_delivery_survives_a_crash_before_projection() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            final_line("earlier answer"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[
            app_server_turn("th-1", Some(INJECT_OK), "first"),
            app_server_turn("th-1", None, "next"),
        ],
    );
    let engine = alpha.clone();
    let rig = tokio::task::spawn_blocking(move || common_fake::rig_fault_with(engine))
        .await
        .unwrap();
    rig.manager.register_engine(beta.clone());
    let sid = rig
        .manager
        .create_session(two_engine_spec("start", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.fault
        .crash_after_append(|e| matches!(e, Event::AgentCarry(_)));
    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    rig.fault.wait_for_crash().await;
    drop(rig.manager);
    drop(rig.harness);
    let store = rig.store.clone();
    let id = sid.clone();
    let through = tokio::task::spawn_blocking(move || {
        let frames = store.events_after(&id, 0).unwrap();
        let [(seq, carry)] = &carry_frames(&frames)[..] else {
            unreachable!("expected one delivery");
        };
        let through = carry.through.unwrap();
        let before = store.read_meta(&id).unwrap();
        assert!(before.applied_seq < *seq);
        assert!(!before.agents["a1"].engine_sessions.contains_key("beta"));
        through
    })
    .await
    .unwrap();
    let manager = SessionManager::new(
        rig.store.clone(),
        Arc::new(EventHub::default()),
        RecordingRunner::new(),
        ManagerConfig {
            state_dir: rig.dir.path().to_owned(),
            ..ManagerConfig::default()
        },
    );
    manager.register_engine(alpha);
    manager.register_engine(beta.clone());
    manager.adopt_session(&sid).await.unwrap();
    let store = rig.store.clone();
    let id = sid.clone();
    let meta = tokio::task::spawn_blocking(move || store.read_meta(&id).unwrap())
        .await
        .unwrap();
    let root = &meta.agents["a1"];
    assert_eq!(
        root.engine_sessions.get("beta").map(String::as_str),
        Some("th-1")
    );
    assert_eq!(root.engine_marks.get("beta"), Some(&through));
    manager
        .send(&sid, None, "continue", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert_eq!(carries(&events).len(), 1);
    assert_eq!(
        beta.specs().last().unwrap().engine_session.as_deref(),
        Some("th-1")
    );
}
