//! A `session.send` that carries an engine binds its queued input to
//! that engine, applied when the turn draining the input starts, across
//! two registered fake engines: an idle agent switches at once onto a
//! fresh native session, a running turn finishes on the old engine
//! first, a switch-back resumes the old engine's stored session, the
//! send validates the target engine and resolves its model, the switch
//! expires the agent's pending detached waits (answers after the apply
//! moment are stale, callbacks ride across), effort resets unless the
//! switching send supplies one, and the turn allowance carries. Bound
//! sends queued behind a running turn resolve against the tail binding
//! and run in order, one turn per binding. Queued bindings survive a
//! daemon restart through the meta projection, a stored rebind slot
//! migrates to a binding entry, and an applied switch escapes a
//! scheduled rate-limit wait.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;

use ctx::harness::{AnswerError, HarnessConfig};
use ctx::session::{ManagerConfig, PendingResolution, SessionError};
use ctx::store::{AgentMeta, Binding, QueuedInput, SessionMeta, Store};
use ctx::wire::{
    AgentStatus, ApprovalMode, ApprovalPolicy, ApprovalTimeout, Caps, Event, Policies,
    QuestionPolicy, RateLimitedAction, SessionCreate, SessionState, ToolSpec,
};
use serde_json::json;

#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
mod common_helper;
use common_events::completions;
use common_fake::{
    ALPHA_WINDOW, BETA_WINDOW, BLOCK_UNIT, EXIT_FAILED, EXIT_OK, ScriptEngine, final_line,
    holding_two_engine_rig, input_seq, lines, listing, long_turn, occupancy_line, rate_limit_line,
    root_turns, seq_log, session_line, sleep_line, text_line, two_engine_rig, two_engine_spec,
    unix_now, usage_line, wait_state, wait_until, with_context_budget,
};
use common_helper::{call, request, single_freeform};

/// A stored two-engine session with a live root on alpha, optionally
/// carrying a queued binding entry.
fn stored_meta(pending: Option<(&str, &str)>) -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: two_engine_spec("adopt me", "beta"),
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
                engine_sessions: BTreeMap::new(),
                engine_marks: BTreeMap::new(),
                turns_used: 0,
                spent_usd: 0.0,
                native: None,
                anchors: Vec::new(),
                usage_baselines: BTreeMap::new(),
                queue: pending
                    .map(|(engine, model)| {
                        vec![QueuedInput {
                            binding: Some(Binding {
                                engine: engine.to_owned(),
                                model: model.to_owned(),
                                effort: None,
                            }),
                            ..QueuedInput::default()
                        }]
                    })
                    .unwrap_or_default(),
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

/// The bridge carry's opening marker.
const BRIDGE: &str = "=== begin interim context ===";

/// The `agent.engine` events as `(agent_id, engine, model, effort)`.
fn engine_rebinds(events: &[Event]) -> Vec<(String, String, String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentEngine(r) => Some((
                r.agent_id.clone(),
                r.engine.clone(),
                r.model.clone(),
                r.effort.clone(),
            )),
            _ => None,
        })
        .collect()
}

fn budgeted_spec(prompt: &str) -> SessionCreate {
    with_context_budget(two_engine_spec(prompt, "beta"))
}

/// The root agent's `context.usage` snapshots as `(tokens, window)`.
fn usage_windows(events: &[Event]) -> Vec<(u64, u64)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ContextUsage(u) if u.agent_id == "a1" => Some((u.tokens, u.window)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_engine_send_rebinds_an_idle_agent_onto_a_fresh_native_session() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            occupancy_line(100),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[occupancy_line(300), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(budgeted_spec("start on alpha"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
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
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )],
        "the rebind is logged as agent.engine with the resolved model"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::AgentModel(_))),
        "agent.engine is the only event the send emits"
    );
    assert_eq!(alpha.specs().len(), 1);
    let b = beta.specs();
    assert_eq!(b.len(), 1, "the resume turn runs on beta");
    assert_eq!(b[0].model, "fake-2");
    assert_eq!(
        b[0].engine_session, None,
        "the first turn on the new engine starts a fresh native session"
    );
    let windows = usage_windows(&events);
    assert!(
        windows.contains(&(100, ALPHA_WINDOW)),
        "the first turn's gauge is scaled to alpha: {windows:?}"
    );
    assert!(
        windows.contains(&(300, BETA_WINDOW)),
        "the post-switch turn's ladder is scaled to beta's window: {windows:?}"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one flow: the running turn, the apply, and the bound turn"
)]
async fn a_rebind_during_a_running_turn_defers_to_the_boundary() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            occupancy_line(100),
            sleep_line(800),
            occupancy_line(150),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[occupancy_line(400), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    // Wait until the running turn has posted its snapshot, so the send
    // lands mid-turn during the sleep.
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "switch mid-turn",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )],
        "one agent.engine, at the apply"
    );
    let position = |pred: &dyn Fn(&Event) -> bool| events.iter().position(pred).unwrap();
    let applied = position(&|e| matches!(e, Event::AgentEngine(_)));
    let alpha_done = position(&|e| matches!(e, Event::ContextUsage(u) if u.tokens == 150));
    let beta_turn = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Event::TurnStarted(_)))
        .map(|(i, _)| i)
        .nth(1)
        .unwrap();
    assert!(
        alpha_done < applied && applied < beta_turn,
        "agent.engine lands at the drain that starts the bound turn, not at accept"
    );
    let row = events
        .iter()
        .find_map(|e| match e {
            Event::AgentInput(i) if i.text == "switch mid-turn" => Some(i),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        (
            row.engine.as_deref(),
            row.model.as_deref(),
            row.effort.as_deref()
        ),
        (Some("beta"), Some("fake-2"), None),
        "the bound row records the binding resolved at accept"
    );
    assert_eq!(
        alpha.specs().len(),
        1,
        "the running turn finishes on the old engine"
    );
    let windows = usage_windows(&events);
    assert!(
        windows.contains(&(150, ALPHA_WINDOW)),
        "the running turn's post-send snapshot stays on alpha's window: {windows:?}"
    );
    assert!(
        windows.contains(&(400, BETA_WINDOW)),
        "the ladder rescales to beta's window at the boundary: {windows:?}"
    );
    let b = beta.specs();
    assert_eq!(
        b.len(),
        1,
        "the queued message runs on beta at the boundary"
    );
    assert!(
        b[0].prompt.ends_with("switch mid-turn"),
        "the queued message follows the switch carry: {}",
        b[0].prompt
    );
    assert_eq!(b[0].engine_session, None);
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
    assert_eq!(
        meta.agents["a1"].engine_sessions.get("alpha").cloned(),
        Some("alpha-s1".to_owned()),
        "the old turn's harvest lands in the old engine's slot"
    );
}

#[tokio::test]
async fn switching_back_resumes_the_stored_native_session() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[session_line("alpha-s1"), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[session_line("beta-s1"), EXIT_OK.to_owned()])],
    );
    // The switch back names no model, so it resolves alpha's default;
    // the first switch names fake-2, which must win over beta's default.
    let manager = ManagerConfig {
        default_models: std::collections::HashMap::from([
            ("alpha".to_owned(), "fake-1".to_owned()),
            ("beta".to_owned(), "fake-9".to_owned()),
        ]),
        ..ManagerConfig::default()
    };
    let rig = two_engine_rig(&alpha, &beta, manager, HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(two_engine_spec("bounce between engines", "beta"))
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
            None,
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 3).await;

    assert_eq!(
        engine_rebinds(&events),
        vec![
            (
                "a1".to_owned(),
                "beta".to_owned(),
                "fake-2".to_owned(),
                None
            ),
            (
                "a1".to_owned(),
                "alpha".to_owned(),
                "fake-1".to_owned(),
                None
            ),
        ],
        "the model-less switch back resolves alpha's default model"
    );
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(
        a[1].engine_session.as_deref(),
        Some("alpha-s1"),
        "the switch back resumes alpha's stored native session"
    );
    assert_eq!(a[1].model, "fake-1");
    let b = beta.specs();
    assert_eq!(b[0].engine_session, None);
    assert_eq!(
        b[0].model, "fake-2",
        "the send's explicit model wins over beta's default"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"].engine_sessions,
        BTreeMap::from([
            ("alpha".to_owned(), "alpha-s1".to_owned()),
            ("beta".to_owned(), "beta-s1".to_owned()),
        ])
    );
}

#[tokio::test]
async fn an_engine_naming_the_current_engine_is_plain_model_handling() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[session_line("alpha-s1"), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK]),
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
        .create_session(two_engine_spec("stay on alpha", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "same engine",
            Some("fake-2"),
            None,
            Some("alpha"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    assert!(
        engine_rebinds(&events).is_empty(),
        "naming the current engine is not a switch"
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::AgentModel(m) if m.agent_id == "a1" && m.model == "fake-2")
        ),
        "the send reduces to plain model handling"
    );
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(a[1].model, "fake-2");
    assert_eq!(
        a[1].engine_session.as_deref(),
        Some("alpha-s1"),
        "the same-engine send resumes the same conversation"
    );
    assert!(beta.specs().is_empty());
}

#[tokio::test]
async fn an_invalid_engine_rebind_fails_the_send() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[EXIT_OK]), lines(&[EXIT_OK])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );

    // A session profiling alpha and an engine that was never registered.
    let sid = rig
        .manager
        .create_session(two_engine_spec("limited profiles", "ghost"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let err = rig
        .manager
        .send(
            &sid,
            None,
            "go",
            Some("fake-1"),
            None,
            Some("ghost"),
            true,
            false,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::RebindInvalid { detail } if detail.contains("not registered")),
        "got {err:?}"
    );
    let err = rig
        .manager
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
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::RebindInvalid { detail } if detail.contains("no profile")),
        "got {err:?}"
    );

    // A session profiling beta, whose engine has no default model.
    let sid2 = rig
        .manager
        .create_session(two_engine_spec("no default model", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid2, SessionState::Completed).await;
    let err = rig
        .manager
        .send(&sid2, None, "go", None, None, Some("beta"), true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::RebindInvalid { detail } if detail.contains("no model")),
        "got {err:?}"
    );

    for session in [&sid, &sid2] {
        let events = common_fake::decode(&rig.store.events_after(session, 0).unwrap());
        assert!(
            engine_rebinds(&events).is_empty(),
            "a refused rebind emits nothing"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentInput(i) if i.text == "go")),
            "a refused request appends no input row"
        );
        let meta = rig.store.read_meta(session).unwrap();
        assert_eq!(meta.agents["a1"].engine, "alpha");
        assert!(meta.agents["a1"].queue.is_empty(), "and queues nothing");
    }
}

#[tokio::test]
async fn a_rebind_expires_detached_questions_and_denies_detached_approvals() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            sleep_line(500),
            final_line("waiting on you"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    );
    let mut spec = two_engine_spec("wait for answers", "beta");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 2,
            ttl_s: None,
        }),
        approval: Some(ApprovalPolicy {
            block_s: 2,
            on_timeout: ApprovalTimeout::Wait,
            deny_after_s: None,
            ops: BTreeMap::from([("notify".to_owned(), ApprovalMode::Ask)]),
        }),
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;

    // Both waits detach inside the running turn's sleep: the blocking
    // windows lapse long before anyone answers.
    let response = call(
        socket.clone(),
        request("ask", &token, single_freeform("Proceed?")),
    )
    .await;
    let question = response["detached"].as_str().unwrap().to_owned();
    let response = call(
        socket,
        request("notify", &token, json!({"message": "gated"})),
    )
    .await;
    let approval = response["detached"].as_str().unwrap().to_owned();
    wait_state(&rig.store, &sid, SessionState::Suspended).await;

    rig.manager
        .send(
            &sid,
            None,
            "carry on",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == question))
    })
    .await;

    wait_until(&rig.store, &sid, |_| beta.specs().len() == 1).await;
    let prompt = &beta.specs()[0].prompt;
    assert!(
        prompt.contains(&format!("Question {question} expired")),
        "the expiry notice rides the first post-switch turn: {prompt}"
    );
    assert!(
        prompt.contains(&format!(
            "Answer to approval {approval}: denied: approval timed out"
        )),
        "the approval resolves as the standard timeout deny: {prompt}"
    );
    assert!(
        prompt.contains("carry on"),
        "the send's own text rides the same turn: {prompt}"
    );
    assert!(
        prompt.find("carry on") < prompt.find(&format!("Question {question} expired")),
        "the switch-expiry notices join the batch after its entries: {prompt}"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::Notify(_))),
        "the denied notify never runs"
    );
}

#[tokio::test]
async fn answers_after_the_switch_expiry_are_stale_and_run_nothing() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            sleep_line(500),
            final_line("waiting"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("switched"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    );
    let mut spec = two_engine_spec("wait for answers", "beta");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 2,
            ttl_s: None,
        }),
        approval: Some(ApprovalPolicy {
            block_s: 2,
            on_timeout: ApprovalTimeout::Wait,
            deny_after_s: None,
            ops: BTreeMap::from([("notify".to_owned(), ApprovalMode::Ask)]),
        }),
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;

    let response = call(
        socket.clone(),
        request("ask", &token, single_freeform("Go?")),
    )
    .await;
    let question = response["detached"].as_str().unwrap().to_owned();
    let response = call(
        socket,
        request("notify", &token, json!({"message": "gated"})),
    )
    .await;
    let approval = response["detached"].as_str().unwrap().to_owned();
    wait_state(&rig.store, &sid, SessionState::Suspended).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == question))
    })
    .await;

    let err = rig
        .harness
        .answer_question(&question, json!("late"))
        .await
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    let err = rig
        .harness
        .answer_approval(&approval, true, None)
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");

    let events = wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::Notify(_))),
        "the post-switch allow never runs the denied notify"
    );
}

#[tokio::test]
async fn a_notice_driven_turns_input_rides_a_later_switch_replay() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[sleep_line(500), final_line("asked"), EXIT_OK.to_owned()]),
            lines(&[text_line("noted"), final_line("noted"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("switched"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    );
    let mut spec = two_engine_spec("start on alpha", "beta");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 1,
            ttl_s: Some(8),
        }),
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;

    // The ask detaches inside turn 1 and its ttl lapses: the expiry
    // notice injects and alpha's second turn consumes it.
    let response = call(socket, request("ask", &token, single_freeform("Proceed?"))).await;
    let id = response["detached"].as_str().unwrap().to_owned();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    let notice = format!(
        "[ctx] Question {id} expired with no answer; none is coming, proceed on your own judgment."
    );
    assert_eq!(alpha.specs()[1].prompt, notice);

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

    // The switch's full replay renders the notice-driven turn: the
    // injected notice is its input line.
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    let (replay, rest) = b[0]
        .prompt
        .split_once("=== end inherited context ===")
        .unwrap();
    assert!(
        replay.contains(&format!("[input]\n{notice}")),
        "the injected notice renders as the turn's input: {replay}"
    );
    assert!(replay.contains("noted"), "got {replay}");
    assert!(rest.ends_with("over to beta"), "got {rest}");
}

#[tokio::test]
async fn a_pending_detached_callback_survives_the_switch() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            sleep_line(500),
            final_line("called"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[
            lines(&[final_line("switched"), EXIT_OK.to_owned()]),
            lines(&[final_line("got it"), EXIT_OK.to_owned()]),
        ],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    );
    let mut spec = two_engine_spec("call a slow tool", "beta");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 2,
            ttl_s: None,
        }),
        tool_timeout_s: 1000,
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;
    rig.harness
        .register_tools(
            &sid,
            "w1",
            vec![ToolSpec {
                name: "lookup".to_owned(),
                description: "looks things up".to_owned(),
                json_schema: json!({}),
                ask_first: None,
            }],
        )
        .await
        .unwrap();

    let response = call(socket, request("tool", &token, json!({"name": "lookup"}))).await;
    let call_id = response["detached"].as_str().unwrap().to_owned();
    wait_state(&rig.store, &sid, SessionState::Suspended).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |_| !beta.specs().is_empty()).await;
    assert!(
        !beta.specs()[0].prompt.contains(&call_id),
        "the switch neither expires nor denies the callback"
    );

    let resolution = rig
        .harness
        .tool_result(&call_id, Ok(json!("done")))
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Injected);
    wait_until(&rig.store, &sid, |_| beta.specs().len() == 2).await;
    assert!(
        beta.specs()[1]
            .prompt
            .ends_with(&format!("Result of tool call {call_id}: \"done\"")),
        "the late answer drives the next turn: {}",
        beta.specs()[1].prompt
    );
}

#[tokio::test]
async fn a_switch_resets_the_engine_opaque_effort() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[lines(&[EXIT_OK])]);
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("think hard", "beta");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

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
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    assert_eq!(
        alpha.specs()[0].effort.as_deref(),
        Some("high"),
        "the pre-switch turn carries the bound effort"
    );
    assert_eq!(
        beta.specs()[0].effort,
        None,
        "effort is engine-opaque and resets on the switch"
    );
    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )],
        "the effort-less switch's agent.engine carries the reset binding"
    );
}

#[tokio::test]
async fn a_switch_carrying_an_effort_binds_it_on_the_new_engine() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[lines(&[EXIT_OK])]);
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("think hard", "beta");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            Some("max"),
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            Some("max".to_owned()),
        )],
        "the switch's agent.engine carries the send's effort"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::AgentModel(_))),
        "agent.engine is the only event the send emits"
    );
    assert_eq!(
        beta.specs()[0].effort.as_deref(),
        Some("max"),
        "the send's effort rides the switch instead of the reset"
    );
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().agents["a1"]
            .effort
            .as_deref(),
        Some("max"),
        "the new binding's effort persists in the agent record"
    );
}

#[tokio::test]
async fn turns_used_carries_across_the_switch_so_the_cap_still_binds() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[lines(&[EXIT_OK])]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("second"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("one turn on alpha", "beta");
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(2),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "second turn",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert_eq!(
        beta.specs()[0].max_turns,
        Some(1),
        "only the remaining allowance crosses the switch"
    );

    rig.manager
        .send(&sid, None, "past the cap", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(f)
                if f.agent_id == "a1" && f.status == AgentStatus::CapExceeded
        )),
        "the cumulative cap finishes the agent after the post-switch turn"
    );
    assert_eq!(beta.specs().len(), 1, "no invocation past the cap");
}

#[tokio::test]
async fn spent_usd_carries_across_the_switch_so_the_budget_cap_still_binds() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[usage_line(0.04), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            usage_line(0.02),
            final_line("second"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("spend on alpha", "beta");
    spec.caps = Some(Caps {
        max_budget_usd: Some(0.05),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "second turn",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert!(
        (beta.specs()[0].max_budget_usd.unwrap() - 0.01).abs() < 1e-9,
        "only the unspent budget crosses the switch, got {:?}",
        beta.specs()[0].max_budget_usd
    );

    rig.manager
        .send(&sid, None, "past the cap", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(f)
                if f.agent_id == "a1" && f.status == AgentStatus::CapExceeded
        )),
        "the cumulative spend finishes the agent after the post-switch turn"
    );
    assert_eq!(beta.specs().len(), 1, "no invocation past the cap");
}

#[tokio::test]
async fn a_multi_message_run_accepts_one_rebind_and_drains_into_one_turn() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[lines(&[EXIT_OK])]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("both done"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("start on alpha", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .run(
            &sid,
            None,
            vec!["first fix".to_owned(), "second fix".to_owned()],
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )],
        "a multi-message run accepts exactly one rebind"
    );
    let batch: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) if i.text != "start on alpha" => Some(i.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        batch,
        vec!["first fix", "second fix"],
        "one input event per batch message"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 1, "the whole batch drains into one turn on beta");
    assert!(
        b[0].prompt.ends_with("first fix\n\nsecond fix"),
        "both messages follow the switch carry: {}",
        b[0].prompt
    );
    assert_eq!(alpha.specs().len(), 1, "nothing runs on alpha again");
}

/// The `agent.model` events as `(model, effort)`.
fn model_changes(events: &[Event]) -> Vec<(String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentModel(m) if m.agent_id == "a1" => Some((m.model.clone(), m.effort.clone())),
            _ => None,
        })
        .collect()
}

/// An alpha root whose first turn runs long enough for sends to queue
/// behind it, and a beta engine with `beta_turns` quick turns.
fn long_alpha_rig(
    beta_turns: usize,
) -> (
    std::sync::Arc<ScriptEngine>,
    std::sync::Arc<ScriptEngine>,
    common_fake::Rig,
) {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            occupancy_line(100),
            sleep_line(800),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &vec![lines(&[session_line("beta-s1"), EXIT_OK.to_owned()]); beta_turns],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    (alpha, beta, rig)
}

#[tokio::test]
async fn a_model_send_behind_a_queued_switch_binds_against_the_tail() {
    let (alpha, beta, rig) = long_alpha_rig(2);
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    rig.manager
        .send(
            &sid,
            None,
            "and a newer model",
            Some("fake-3"),
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    // The turn still runs: the agent keeps its binding, and both bound
    // entries ride the meta projection in accept order.
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "alpha");
    assert_eq!(meta.agents["a1"].model, "fake-1");
    let bindings: Vec<Option<Binding>> = meta.agents["a1"]
        .queue
        .iter()
        .map(|q| q.binding.clone())
        .collect();
    let bound = |model: &str| {
        Some(Binding {
            engine: "beta".to_owned(),
            model: model.to_owned(),
            effort: None,
        })
    };
    assert_eq!(
        bindings,
        vec![bound("fake-2"), bound("fake-3")],
        "the model-only send resolves against the queued switch, not the agent"
    );

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )]
    );
    assert_eq!(
        model_changes(&events),
        vec![("fake-3".to_owned(), None)],
        "the second binding applies at its own drain"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 2, "differently bound sends never share a turn");
    assert_eq!(b[0].model, "fake-2");
    assert!(b[0].prompt.ends_with("switch"), "got {}", b[0].prompt);
    assert_eq!(b[1].model, "fake-3");
    assert_eq!(b[1].prompt, "and a newer model");
    assert_eq!(alpha.specs().len(), 1);
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
    assert_eq!(meta.agents["a1"].model, "fake-3");
}

#[tokio::test]
async fn an_effort_send_behind_a_queued_switch_keeps_the_tail_model() {
    let (_alpha, beta, rig) = long_alpha_rig(2);
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    rig.manager
        .send(
            &sid,
            None,
            "and think hard",
            None,
            Some("high"),
            None,
            false,
            false,
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        model_changes(&events),
        vec![("fake-2".to_owned(), Some("high".to_owned()))],
        "the effort-only binding applies with the tail's model"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].effort, None, "the switch resets effort");
    assert_eq!(b[1].model, "fake-2");
    assert_eq!(b[1].effort.as_deref(), Some("high"));
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
    assert_eq!(meta.agents["a1"].effort.as_deref(), Some("high"));
}

#[tokio::test]
async fn a_send_naming_the_tail_engine_is_not_a_second_switch() {
    let (_alpha, beta, rig) = long_alpha_rig(2);
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "switch",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    // Naming the queued switch's engine again binds against the tail:
    // no default-model resolution, and its own model wins.
    rig.manager
        .send(
            &sid,
            None,
            "newer model",
            Some("fake-3"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            None
        )],
        "the send naming the tail engine emits no second agent.engine"
    );
    assert_eq!(model_changes(&events), vec![("fake-3".to_owned(), None)]);
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].model, "fake-2");
    assert_eq!(b[1].model, "fake-3");
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].model, "fake-3");
}

#[tokio::test]
async fn a_model_less_switch_back_carries_the_agents_current_model() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[occupancy_line(100), sleep_line(800), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK]),
        ],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[lines(&[EXIT_OK])]);
    // No default models anywhere: the switch-back's model can only come
    // from the agent itself.
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "over to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    rig.manager
        .send(
            &sid,
            None,
            "no, stay",
            None,
            None,
            Some("alpha"),
            false,
            false,
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        engine_rebinds(&events),
        vec![
            (
                "a1".to_owned(),
                "beta".to_owned(),
                "fake-2".to_owned(),
                None
            ),
            (
                "a1".to_owned(),
                "alpha".to_owned(),
                "fake-1".to_owned(),
                None
            ),
        ],
        "the model-less switch-back carries the agent's current model"
    );
    assert_eq!(alpha.specs()[1].model, "fake-1");
}

#[tokio::test]
async fn a_stored_pending_rebind_migrates_to_a_binding_entry_at_adoption() {
    let alpha = ScriptEngine::configured_windowed("alpha", ALPHA_WINDOW, &[]);
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("on beta"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.store
        .create_session("s-reb", &stored_meta(None), &BTreeMap::new())
        .unwrap();
    // A meta written with the single rebind slot, as before queue entries
    // carried bindings.
    let path = rig.state_dir().join("sessions/s-reb/meta.json");
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    raw["agents"]["a1"]["pending_rebind"] =
        json!({"engine": "beta", "model": "fake-2", "effort": "high"});
    std::fs::write(&path, serde_json::to_vec(&raw).unwrap()).unwrap();

    rig.manager.adopt_session("s-reb").await.unwrap();
    rig.manager
        .send("s-reb", None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_until(&rig.store, "s-reb", |events| completions(events) == 1).await;

    let b = beta.specs();
    assert_eq!(b.len(), 1, "the next turn runs on the migrated binding");
    assert_eq!(b[0].model, "fake-2");
    assert_eq!(b[0].effort.as_deref(), Some("high"));
    assert_eq!(b[0].prompt, "carry on", "the unbound send rides its batch");
    assert!(alpha.specs().is_empty());
    assert_eq!(
        engine_rebinds(&events),
        vec![(
            "a1".to_owned(),
            "beta".to_owned(),
            "fake-2".to_owned(),
            Some("high".to_owned()),
        )]
    );
    let meta = rig.store.read_meta("s-reb").unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
    assert_eq!(meta.agents["a1"].effort.as_deref(), Some("high"));
    assert!(meta.agents["a1"].queue.is_empty());
}

#[tokio::test]
async fn adoption_restores_the_stored_agent_effort() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[final_line("still alpha"), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut stored = stored_meta(None);
    stored.agents.get_mut("a1").unwrap().effort = Some("high".to_owned());
    rig.store
        .create_session("s-eff", &stored, &BTreeMap::new())
        .unwrap();

    rig.manager.adopt_session("s-eff").await.unwrap();
    rig.manager
        .send("s-eff", None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, "s-eff", |_| !alpha.specs().is_empty()).await;

    assert_eq!(
        alpha.specs()[0].effort.as_deref(),
        Some("high"),
        "the adopted agent's next turn runs on its stored effort"
    );
}

#[tokio::test]
async fn queued_bindings_to_an_unregistered_engine_are_dropped_at_adoption() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[final_line("still alpha"), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    // The bindings' engine was profiled at creation but is not registered
    // in this process: a bound input entry, then a binding entry.
    let mut meta = stored_meta(Some(("ghost", "g-1")));
    meta.config
        .profiles
        .insert("ghost".to_owned(), "default".to_owned());
    let queue = &mut meta.agents.get_mut("a1").unwrap().queue;
    queue.insert(
        0,
        QueuedInput {
            text: "kept input".to_owned(),
            seq: Some(3),
            binding: Some(Binding {
                engine: "ghost".to_owned(),
                model: "g-1".to_owned(),
                effort: None,
            }),
            ..QueuedInput::default()
        },
    );
    rig.store
        .create_session("s-ghost", &meta, &BTreeMap::new())
        .unwrap();

    rig.manager.adopt_session("s-ghost").await.unwrap();
    let events = wait_until(&rig.store, "s-ghost", |events| {
        events.iter().any(|e| {
            matches!(e, Event::Log(l) if l.level == "warn"
                && l.message.contains("queued binding to ghost dropped"))
        })
    })
    .await;
    assert!(
        events.iter().any(|e| {
            matches!(e, Event::Log(l) if l.level == "warn"
                && l.message.contains("bound to ghost stays queued unbound"))
        }),
        "the bound entry loses its binding with a warning"
    );

    rig.manager
        .send("s-ghost", None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, "s-ghost", |_| !alpha.specs().is_empty()).await;
    let a = alpha.specs();
    assert_eq!(a[0].model, "fake-1", "the agent stays on its old engine");
    assert_eq!(
        a[0].prompt, "kept input\n\ncarry on",
        "the unbound entry stays queued ahead of the send"
    );
    assert!(beta.specs().is_empty());
    let meta = rig.store.read_meta("s-ghost").unwrap();
    assert_eq!(meta.agents["a1"].engine, "alpha");
}

#[tokio::test]
async fn an_applied_rebind_escapes_a_scheduled_rate_limit_wait() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            session_line("alpha-s1"),
            occupancy_line(100),
            sleep_line(300),
            rate_limit_line(Some(unix_now() + 3600), "requests exhausted"),
            EXIT_FAILED.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            final_line("continued on beta"),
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
        .create_session(budgeted_spec("run into the limit"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    // An empty batch records the rebind without queueing text, so only
    // the escape's own nudge can resume the task.
    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();

    // The turn ends rate limited with an hour-long wait scheduled; the
    // rebind applying at the boundary cancels it and resumes on beta at
    // once, long before the ten-second polling deadline.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        events.iter().any(|e| {
            matches!(e, Event::RateLimited(r) if r.action == RateLimitedAction::Waiting)
        }),
        "the rate-limited turn scheduled a wait"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert!(
        b[0].prompt.contains("Continue the task"),
        "the continuation nudge rides the escape: {}",
        b[0].prompt
    );
    assert_eq!(
        alpha.specs().len(),
        1,
        "nothing retries on the rate-limited engine"
    );
}

#[tokio::test]
async fn a_cancelled_turns_straggler_drops_after_a_reopen_rebinds_the_engine() {
    let alpha = ScriptEngine::configured("alpha", &[], &[long_turn()]);
    let beta = ScriptEngine::configured(
        "beta",
        &[],
        &[lines(&[
            session_line("beta-s1"),
            sleep_line(2000),
            final_line("made it"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = holding_two_engine_rig(&alpha, &beta);
    let mut spec = two_engine_spec("race the straggler", "beta");
    spec.result_schema = Some(json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false,
    }));
    spec.caps = Some(Caps {
        max_result_retries: 1,
        ..Caps::default()
    });
    // The root's first turn is held: its cancel parks in terminate, so
    // its end report stays in flight until the release below.
    rig.runner.hold_next_spawn();
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let socket = rig.harness.serve_session(&sid).await.unwrap();
    let token = rig.manager.agent_token(&sid, "a1").unwrap();

    // One rejected submit exhausts the retry budget: the root fails and
    // its running alpha turn is cancelled out from under it.
    let response = call(
        socket.clone(),
        request("result", &token, json!({"payload": {"nope": 1}})),
    )
    .await;
    assert_eq!(response["error"]["code"], "invalid");
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    // The reopen rebinds the root onto beta and starts a new turn while
    // the dead alpha turn is still terminating.
    rig.manager
        .send(
            &sid,
            None,
            "try again on beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;

    // The dead turn now reports its cancelled end - a straggler of a
    // non-current turn, which must drop instead of being processed as
    // the beta turn's.
    rig.runner.release();

    let token = rig.manager.agent_token(&sid, "a1").unwrap();
    let response = call(
        socket,
        request("result", &token, json!({"payload": {"ok": true}})),
    )
    .await;
    assert!(response["ok"].as_bool().unwrap(), "got {response}");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::TurnInterrupted(_))),
        "the straggler end report was processed as the live beta turn's"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    let sessions = &meta.agents["a1"].engine_sessions;
    assert_eq!(
        sessions.get("beta").map(String::as_str),
        Some("beta-s1"),
        "the beta turn's own session id is what the beta key holds"
    );
    assert_eq!(
        sessions.len(),
        1,
        "the cancelled alpha turn filed nothing: {sessions:?}"
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one flow: two queued bindings, their turns, and the bridge back"
)]
async fn differently_bound_sends_queued_behind_a_turn_run_in_order() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                occupancy_line(100),
                sleep_line(800),
                EXIT_OK.to_owned(),
            ]),
            lines(&[EXIT_OK]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[
            session_line("beta-s1"),
            text_line("beta did it"),
            EXIT_OK.to_owned(),
        ])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = budgeted_spec("run long on alpha");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    // Naming the agent's own engine behind the queued switch is itself a
    // switch from the tail. The agent's effort was given for another model.
    rig.manager
        .send(
            &sid,
            None,
            "back on alpha",
            Some("fake-3"),
            None,
            Some("alpha"),
            false,
            false,
        )
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let log = seq_log(&rig.store, &sid);
    let first = input_seq(&log, "run long on alpha");
    let a = input_seq(&log, "to beta");
    let b = input_seq(&log, "back on alpha");
    assert_eq!(
        root_turns(&log),
        vec![listing(&[first]), listing(&[a]), listing(&[b])],
        "each turn lists exactly the row it drains"
    );
    assert_eq!(
        engine_rebinds(&events),
        vec![
            (
                "a1".to_owned(),
                "beta".to_owned(),
                "fake-2".to_owned(),
                None
            ),
            (
                "a1".to_owned(),
                "alpha".to_owned(),
                "fake-3".to_owned(),
                None,
            ),
        ],
        "each binding applies at its own drain, in accept order"
    );
    assert!(model_changes(&events).is_empty());
    let on_beta = &beta.specs()[0].prompt;
    assert!(on_beta.ends_with("to beta"), "got {on_beta}");
    assert_eq!(on_beta.matches("to beta").count(), 1, "got {on_beta}");
    assert!(
        !on_beta.contains("back on alpha"),
        "the second send waits for its own turn: {on_beta}"
    );
    let a_specs = alpha.specs();
    assert_eq!(a_specs.len(), 2);
    assert_eq!(a_specs[1].model, "fake-3");
    assert_eq!(a_specs[1].effort, None);
    assert_eq!(
        a_specs[1].engine_session.as_deref(),
        Some("alpha-s1"),
        "the switch back resumes alpha's stored session"
    );
    // Both rows sit before alpha's mark; the bridge still carries the
    // one beta's turn consumed, with that turn's reply.
    let on_alpha = &a_specs[1].prompt;
    assert!(on_alpha.contains(BRIDGE), "got {on_alpha}");
    assert!(
        on_alpha.contains("[input]\nto beta\n\n[assistant]\nbeta did it"),
        "the bridge carries the beta turn's input with its reply: {on_alpha}"
    );
    assert!(on_alpha.ends_with("back on alpha"), "got {on_alpha}");
    assert_eq!(
        on_alpha.matches("back on alpha").count(),
        1,
        "the carry never reads the turn's own input as prior work: {on_alpha}"
    );
}

#[tokio::test]
async fn sends_batch_by_binding_and_unbound_sends_ride_their_batch() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                occupancy_line(100),
                sleep_line(800),
                EXIT_OK.to_owned(),
            ]),
            lines(&[EXIT_OK]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[
            lines(&[
                session_line("beta-s1"),
                occupancy_line(300),
                sleep_line(800),
                EXIT_OK.to_owned(),
            ]),
            lines(&[session_line("beta-s1"), EXIT_OK.to_owned()]),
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
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    // [u0, a0(beta)]: an unbound entry ahead of a bound one rides its
    // batch.
    rig.manager
        .send(&sid, None, "u0", None, None, None, false, false)
        .await
        .unwrap();
    rig.manager
        .send(
            &sid,
            None,
            "a0",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(300, BETA_WINDOW))
    })
    .await;

    // [a(B), a2(B), u, c(C)] behind the beta turn: same-bound entries
    // share a turn, the unbound one joins them, and the change to C is a
    // hard boundary.
    for (text, model, engine) in [
        ("a", Some("fake-3"), None),
        ("a2", Some("fake-3"), None),
        ("u", None, None),
        ("c", Some("fake-1"), Some("alpha")),
    ] {
        rig.manager
            .send(&sid, None, text, model, None, engine, false, false)
            .await
            .unwrap();
    }
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let log = seq_log(&rig.store, &sid);
    let seq = |text: &str| input_seq(&log, text);
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[seq("run long on alpha")]),
            listing(&[seq("u0"), seq("a0")]),
            listing(&[seq("a"), seq("a2"), seq("u")]),
            listing(&[seq("c")]),
        ]
    );
    let b = beta.specs();
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].model, "fake-2");
    assert!(b[0].prompt.ends_with("u0\n\na0"), "got {}", b[0].prompt);
    assert_eq!(b[1].model, "fake-3");
    assert_eq!(b[1].prompt, "a\n\na2\n\nu");
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(a[1].model, "fake-1");
    assert_eq!(a[1].engine_session.as_deref(), Some("alpha-s1"));
    assert!(a[1].prompt.ends_with("\n\nc"), "got {}", a[1].prompt);
}

#[tokio::test]
async fn a_binding_only_request_applies_at_once_on_an_idle_live_agent() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[sleep_line(500), EXIT_OK.to_owned()])],
    );
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    );
    let mut spec = two_engine_spec("ask and wait", "beta");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 2,
            ttl_s: None,
        }),
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;
    call(socket, request("ask", &token, single_freeform("Go?"))).await;
    // The root's turn ends on the detached question: live and idle.
    wait_state(&rig.store, &sid, SessionState::Suspended).await;
    let before = seq_log(&rig.store, &sid);

    // An empty text is no input: the send is an empty batch carrying a
    // binding, which applies before the reply.
    rig.manager
        .send(
            &sid,
            None,
            "",
            Some("fake-2"),
            Some("high"),
            None,
            false,
            false,
        )
        .await
        .unwrap();
    let after = seq_log(&rig.store, &sid);
    let new: Vec<Event> = after[before.len()..]
        .iter()
        .map(|(_, e)| e.clone())
        .collect();
    assert_eq!(
        model_changes(&new),
        vec![("fake-2".to_owned(), Some("high".to_owned()))]
    );
    assert!(
        !new.iter()
            .any(|e| matches!(e, Event::AgentInput(_) | Event::TurnStarted(_))),
        "no row and no turn: {new:?}"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].model, "fake-2");
    assert_eq!(meta.agents["a1"].effort.as_deref(), Some("high"));
    assert!(meta.agents["a1"].queue.is_empty());
    assert_eq!(alpha.specs().len(), 1);
}

#[tokio::test]
async fn a_binding_only_request_on_a_busy_agent_binds_the_unbound_entries_of_its_batch() {
    let (alpha, beta, rig) = long_alpha_rig(1);
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .send(&sid, None, "u", None, None, None, false, false)
        .await
        .unwrap();
    rig.manager
        .run(
            &sid,
            None,
            vec![String::new()],
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    // While the turn runs the binding waits as its own entry, with no row
    // and no event.
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "alpha");
    let queue = &meta.agents["a1"].queue;
    assert_eq!(queue.len(), 2);
    assert_eq!(queue[0].text, "u");
    assert_eq!(queue[0].binding, None);
    assert_eq!(
        queue[1],
        QueuedInput {
            binding: Some(Binding {
                engine: "beta".to_owned(),
                model: "fake-2".to_owned(),
                effort: None,
            }),
            ..QueuedInput::default()
        }
    );
    assert!(
        engine_rebinds(&common_fake::decode(
            &rig.store.events_after(&sid, 0).unwrap()
        ))
        .is_empty()
    );

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        log.iter()
            .filter(|(_, e)| matches!(e, Event::AgentInput(_)))
            .count(),
        2,
        "the empty message records no row"
    );
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[input_seq(&log, "run long on alpha")]),
            listing(&[input_seq(&log, "u")]),
        ]
    );
    let b = beta.specs();
    assert_eq!(b.len(), 1, "the unbound send rides the binding's batch");
    assert_eq!(b[0].model, "fake-2");
    assert!(b[0].prompt.ends_with("\n\nu"), "got {}", b[0].prompt);
    assert_eq!(alpha.specs().len(), 1);
}

#[tokio::test]
async fn a_completed_root_keeps_a_binding_entry_until_a_binding_only_request_applies_it() {
    let (alpha, _beta, rig) = long_alpha_rig(0);
    let sid = rig
        .manager
        .create_session(budgeted_spec("run long on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;

    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    // A binding entry is not outstanding work: the root completes and
    // keeps it for its next life.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(model_changes(&events).is_empty());
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].model, "fake-1");
    assert_eq!(meta.agents["a1"].queue.len(), 1);

    // A binding-only request to the finished root with no queued work
    // applies at accept: the kept entry first, then its own, resolved
    // against the kept entry as the tail.
    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            None,
            Some("high"),
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        model_changes(&events),
        vec![
            ("fake-2".to_owned(), None),
            ("fake-2".to_owned(), Some("high".to_owned())),
        ]
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Completed, "nothing revives");
    assert_eq!(meta.agents["a1"].model, "fake-2");
    assert_eq!(meta.agents["a1"].effort.as_deref(), Some("high"));
    assert!(meta.agents["a1"].queue.is_empty());
    assert_eq!(alpha.specs().len(), 1);
}

#[tokio::test]
async fn a_nudge_turn_runs_on_the_current_binding_and_drains_nothing() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            lines(&[
                session_line("alpha-s1"),
                occupancy_line(100),
                sleep_line(800),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[EXIT_OK]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[session_line("beta-s1"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(budgeted_spec("die on alpha"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, ALPHA_WINDOW))
    })
    .await;
    rig.manager
        .send(
            &sid,
            None,
            "to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            false,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[input_seq(&log, "die on alpha")]),
            (true, None),
            listing(&[input_seq(&log, "to beta")]),
        ],
        "the nudge drains nothing; the bound send drains after it"
    );
    let a = alpha.specs();
    assert_eq!(a.len(), 2, "the continuation resumes on alpha");
    assert!(
        a[1].prompt.contains("Continue the task"),
        "got {}",
        a[1].prompt
    );
    assert!(!a[1].prompt.contains("to beta"));
    assert_eq!(a[1].model, "fake-1");
    assert_eq!(a[1].engine_session.as_deref(), Some("alpha-s1"));
    let nudge_at = log
        .iter()
        .position(|(_, e)| matches!(e, Event::TurnStarted(t) if t.nudge))
        .unwrap();
    let applied_at = log
        .iter()
        .position(|(_, e)| matches!(e, Event::AgentEngine(_)))
        .unwrap();
    assert!(
        nudge_at < applied_at,
        "the queued binding applies only at the drain after the nudge"
    );
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert!(b[0].prompt.ends_with("to beta"), "got {}", b[0].prompt);
}

#[tokio::test]
async fn a_rebind_expires_an_async_question_with_no_notice() {
    let ask = json!({"ask": {
        "id": "nq-switch",
        "prompt": "Pick a color",
        "options": ["Blue"],
        "async": true,
    }});
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[lines(&[
            ask.to_string(),
            final_line("asked"),
            EXIT_OK.to_owned(),
        ])],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[lines(&[final_line("switched"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("ask", "beta"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "carry on",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let expired = events
        .iter()
        .filter(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == "nq-switch"))
        .count();
    assert_eq!(expired, 1);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.text.starts_with("[ctx]"))),
        "no expiry notice: {events:#?}"
    );
    assert!(!beta.specs()[0].prompt.contains("expired"));
    let err = rig
        .harness
        .answer_question("nq-switch", json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
}

/// The switch to beta is still queued, so alpha is the engine the agent
/// runs on, not the one the send would change from.
#[tokio::test]
async fn a_send_back_to_the_running_engine_keeps_the_effort_only_on_its_model() {
    for (model, effort, expected) in [
        (None, None, Some("high")),
        (Some("fake-9"), None, None),
        (Some("fake-9"), Some("low"), Some("low")),
        (None, Some(""), None),
    ] {
        let (_alpha, _beta, rig) = long_alpha_rig(1);
        let mut spec = budgeted_spec("run long on alpha");
        spec.effort = Some("high".to_owned());
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_until(&rig.store, &sid, |events| {
            usage_windows(events).contains(&(100, ALPHA_WINDOW))
        })
        .await;
        for (text, model, effort, engine) in [
            ("over", Some("fake-2"), None, "beta"),
            ("back", model, effort, "alpha"),
        ] {
            rig.manager
                .send(&sid, None, text, model, effort, Some(engine), false, false)
                .await
                .unwrap();
        }
        let queue = &rig.store.read_meta(&sid).unwrap().agents["a1"].queue;
        let bound = Binding {
            engine: "alpha".to_owned(),
            model: model.unwrap_or("fake-1").to_owned(),
            effort: expected.map(str::to_owned),
        };
        assert_eq!(queue[1].binding, Some(bound), "{model:?} {effort:?}");
        rig.manager.kill(&sid).await.unwrap();
    }
}
