//! The engine-reported session totals each settled turn leaves behind:
//! stored per engine and engine session id, handed back only to a turn
//! resuming that same session, restored by adoption, untouched by a
//! turn that settles none, and kept per engine across a switch away
//! and back.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::time::Duration;

use ctx::engine::TurnUsage;
use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::{AgentMeta, FsStore, SessionMeta, Store, UsageBaseline};
use ctx::wire::{AgentInput, AgentText, Event, SessionState, TurnStarted};

#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_events::completions;
use common_fake::{
    ALPHA_WINDOW, BETA_WINDOW, EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig_with,
    session_line, two_engine_rig, two_engine_spec, usage_line, usage_totals, wait_state,
    wait_until,
};

fn baseline(session: &str, cost: f64) -> UsageBaseline {
    UsageBaseline {
        session: session.to_owned(),
        totals: usage_totals(cost),
    }
}

/// One clean turn on engine session `session` reporting `cost`.
fn turn(session: &str, cost: f64) -> String {
    lines(&[
        session_line(session),
        usage_line(cost),
        final_line("ok"),
        EXIT_OK.to_owned(),
    ])
}

/// Polls the meta projection until the root agent's stored baselines
/// equal `expected`; panics after ten seconds.
async fn wait_baselines(store: &FsStore, sid: &str, expected: &BTreeMap<String, UsageBaseline>) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let stored = store.read_meta(sid).unwrap().agents["a1"]
            .usage_baselines
            .clone();
        if &stored == expected {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {expected:?}; got {stored:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn settled_totals_ride_only_the_next_turn_of_the_same_engine_session() {
    let engine = ScriptEngine::new(&[
        turn("es1", 0.01),
        turn("es1", 0.03),
        // A turn that moves to a new engine session and settles no
        // totals: the stored baseline still names the old session.
        lines(&[session_line("es2"), final_line("moved"), EXIT_OK.to_owned()]),
        turn("es2", 0.02),
    ])
    .with_reported_totals();
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let expected = BTreeMap::from([("fake".to_owned(), baseline("es1", 0.01))]);
    wait_baselines(&rig.store, &sid, &expected).await;

    for (n, prompt) in [(2, "again"), (3, "move")] {
        rig.manager
            .send(&sid, None, prompt, None, None, None, true, false)
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| completions(events) == n).await;
    }
    let expected = BTreeMap::from([("fake".to_owned(), baseline("es1", 0.03))]);
    wait_baselines(&rig.store, &sid, &expected).await;
    rig.manager
        .send(&sid, None, "after the move", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 4).await;

    let specs = rig.engine.specs();
    assert_eq!(specs[0].usage_baseline, None, "a fresh conversation");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
    assert_eq!(specs[1].usage_baseline, Some(usage_totals(0.01)));
    assert_eq!(specs[2].usage_baseline, Some(usage_totals(0.03)));
    assert_eq!(specs[3].engine_session.as_deref(), Some("es2"));
    assert_eq!(
        specs[3].usage_baseline, None,
        "the stored totals belong to es1, not the resumed es2"
    );
    let expected = BTreeMap::from([("fake".to_owned(), baseline("es2", 0.02))]);
    wait_baselines(&rig.store, &sid, &expected).await;
}

#[tokio::test]
async fn the_cached_input_reaches_the_logged_event_and_the_stored_baseline() {
    let engine = ScriptEngine::new(&[lines(&[
        session_line("es1"),
        r#"{"usage":{"input_tokens":30,"cached_input_tokens":20,"output_tokens":2}}"#.to_owned(),
        final_line("ok"),
        EXIT_OK.to_owned(),
    ])])
    .with_reported_totals();
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();

    let events = wait_until(&rig.store, &sid, |events| completions(events) == 1).await;
    let logged: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Usage(usage) => Some((usage.input_tokens, usage.cached_input_tokens)),
            _ => None,
        })
        .collect();
    assert_eq!(logged, [(30, Some(20))]);

    let totals = TurnUsage {
        input_tokens: 30,
        cached_input_tokens: Some(20),
        output_tokens: 2,
        cost_usd: None,
    };
    let session = "es1".to_owned();
    let expected = BTreeMap::from([("fake".to_owned(), UsageBaseline { session, totals })]);
    wait_baselines(&rig.store, &sid, &expected).await;
}

#[tokio::test]
async fn adoption_restores_the_stored_baseline_for_the_next_turn() {
    let engine = ScriptEngine::new(&[lines(&[final_line("picked up"), EXIT_OK.to_owned()])])
        .with_reported_totals();
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: create_spec("adopt me"),
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "fake".to_owned(),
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
                engine_sessions: BTreeMap::from([("fake".to_owned(), "es-old".to_owned())]),
                engine_marks: BTreeMap::new(),
                turns_used: 1,
                spent_usd: 0.05,
                native: None,
                anchors: Vec::new(),
                usage_baselines: BTreeMap::from([("fake".to_owned(), baseline("es-old", 0.05))]),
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
    };
    rig.store
        .create_session("s-baseline", &meta, &BTreeMap::new())
        .unwrap();
    assert_eq!(rig.store.read_meta("s-baseline").unwrap(), meta);
    for event in [
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "old task".to_owned(),
            ..AgentInput::default()
        }),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "old work".to_owned(),
            r#final: Some(true),
        }),
    ] {
        rig.store.append_event("s-baseline", &event).unwrap();
    }

    rig.manager.adopt_session("s-baseline").await.unwrap();
    rig.manager
        .send(
            "s-baseline",
            None,
            "carry on",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, "s-baseline", SessionState::Completed).await;

    let specs = rig.engine.specs();
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-old"));
    assert_eq!(specs[0].usage_baseline, Some(usage_totals(0.05)));
}

#[tokio::test]
async fn a_turn_ending_without_a_settlement_leaves_the_baseline_unchanged() {
    let engine = ScriptEngine::new(&[
        turn("es1", 0.01),
        // The stream names the session, then ends mid-turn: the turn is
        // harvested with no totals and the engine death resumes es1.
        lines(&[session_line("es1")]),
        turn("es1", 0.04),
    ])
    .with_reported_totals();
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "long haul", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths, vec!["engine stream ended mid-turn"]);

    let specs = rig.engine.specs();
    assert_eq!(specs[2].engine_session.as_deref(), Some("es1"));
    assert_eq!(
        specs[2].usage_baseline,
        Some(usage_totals(0.01)),
        "the unsettled turn left the first turn's totals in place"
    );
    let expected = BTreeMap::from([("fake".to_owned(), baseline("es1", 0.04))]);
    wait_baselines(&rig.store, &sid, &expected).await;
}

#[tokio::test]
async fn a_switch_away_and_back_keeps_each_engines_baseline() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[turn("alpha-s1", 0.01), turn("alpha-s1", 0.05)],
    )
    .with_reported_totals();
    let beta = ScriptEngine::configured_windowed("beta", BETA_WINDOW, &[turn("beta-s1", 0.02)])
        .with_reported_totals();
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

    assert_eq!(beta.specs()[0].usage_baseline, None);
    let back = &alpha.specs()[1];
    assert_eq!(back.engine_session.as_deref(), Some("alpha-s1"));
    assert_eq!(back.usage_baseline, Some(usage_totals(0.01)));
    let expected = BTreeMap::from([
        ("alpha".to_owned(), baseline("alpha-s1", 0.05)),
        ("beta".to_owned(), baseline("beta-s1", 0.02)),
    ]);
    wait_baselines(&rig.store, &sid, &expected).await;
}

#[tokio::test]
async fn opencode_cost_diffs_across_acp_failed_and_run_turns_in_session() {
    let sid_oc = "ses_cost_e2e";
    let acp_ok = |total_cost: f64, text: &str| {
        lines(&[
            r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
            format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
            ),
            r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"{text}"}}}}}}}}"#
            ),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"usage_update","used":100,"size":1047576,"cost":{{"amount":{total_cost},"currency":"USD"}}}}}}}}"#
            ),
            r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":80,"outputTokens":20,"totalTokens":100}}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
            "#drain".to_owned(),
        ])
    };
    let acp_fail = lines(&[
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":2,"result":{"configOptions":[]}}"#.to_owned(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
        ),
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":6,"error":{"code":-32603,"message":"Internal error: transient 500","data":{"service":"session","errorName":"provider.internal","status":500}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let run_turn = lines(&[
        format!(
            r#"{{"type":"step_start","timestamp":1,"sessionID":"{sid_oc}","part":{{"id":"p1","type":"step-start"}}}}"#
        ),
        format!(
            r#"{{"type":"text","timestamp":2,"sessionID":"{sid_oc}","part":{{"id":"p2","type":"text","text":"compacted"}}}}"#
        ),
        format!(
            r#"{{"type":"step_finish","timestamp":3,"sessionID":"{sid_oc}","part":{{"id":"p3","type":"step-finish","reason":"stop","cost":0.03,"tokens":{{"input":10,"output":2,"reasoning":0,"cache":{{"read":0,"write":0}}}}}}}}"#
        ),
    ]);

    let engine = ScriptEngine::opencode_acp(&[
        acp_ok(0.05, "t1"),
        acp_ok(0.12, "t2"),
        acp_fail,
        acp_ok(0.17, "t3"),
        run_turn,
        acp_ok(0.26, "t5"),
    ]);
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("t1")).await.unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;

    let mut events = Vec::new();
    for (n, prompt) in [(2, "t2"), (3, "t3"), (4, "/compact"), (5, "t5")] {
        rig.manager
            .send(&sid, None, prompt, None, None, None, true, false)
            .await
            .unwrap();
        events = wait_until(&rig.store, &sid, |events| completions(events) == n).await;
    }

    let costs: Vec<f64> = events
        .into_iter()
        .filter_map(|event| match event {
            Event::Usage(u) => u.cost_usd,
            _ => None,
        })
        .collect();
    assert_eq!(costs.len(), 5, "expected 5 settled usage events: {costs:?}");
    for (got, expected) in costs.iter().zip([0.05, 0.07, 0.05, 0.03, 0.06]) {
        assert!(
            (got - expected).abs() < 1e-9,
            "got {got}, expected {expected} in {costs:?}"
        );
    }
}
