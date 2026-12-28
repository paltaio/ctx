//! The codex steer surface: the adapter's advertisement mapped into
//! the `session.create` capability block, and session-core routing over
//! the real app-server drive - main and child steers inject mid-turn,
//! an idle child answers invalid.

#![expect(clippy::unwrap_used, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, SteerAdvert, SteerClass, TurnSpec};
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SessionError};
use ctx::store::Store;
use ctx::wire::{
    AgentStatus, ContextBudgetPolicy, Delivery, ErrorCode, Event, Policies, SessionState,
    SteerCapability,
};
use serde_json::json;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, decode, final_line, gate_line, lines, rig, rig_with,
    sleep_line, wait_state, wait_until,
};

fn steer_texts(events: &[Event]) -> Vec<(&str, Delivery, &str)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentSteered(s) => Some((s.agent_id.as_str(), s.delivery, s.text.as_str())),
            _ => None,
        })
        .collect()
}

fn inputs<'a>(events: &'a [Event], text: &str) -> Vec<&'a str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) if i.text == text => Some(i.agent_id.as_str()),
            _ => None,
        })
        .collect()
}

/// A rig whose watched turns run the real codex app-server drive over
/// the given script, under the codex advert.
fn app_rig(script: String) -> Rig {
    let engine = ScriptEngine::app_server(&[script]).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: Some(SteerClass::Injected),
    });
    rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
}

#[tokio::test]
async fn the_capability_block_maps_the_codex_advert() {
    let rig = rig(&[]);
    rig.manager.register_engine(Arc::new(CodexEngine::new()));

    // The same mapping `session.create` answers with, fed by the real
    // adapter's advertisement.
    let engines = vec!["codex".to_owned()];
    let block = rig.manager.steer_capabilities(&engines);
    assert_eq!(
        block,
        BTreeMap::from([(
            "codex".to_owned(),
            SteerCapability {
                main: Some(Delivery::Injected),
                native: Some(Delivery::Injected),
            },
        )])
    );
    assert_eq!(
        serde_json::to_value(&block).unwrap(),
        json!({"codex": {"main": "injected", "native": "injected"}})
    );
}

#[tokio::test]
async fn mid_turn_steers_inject_into_the_child_and_the_main_agent() {
    let rig = app_rig(lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        "#await turn/steer 1000001".to_owned(),
        r#"{"id":1000001,"result":{"turnId":"ct-1"}}"#.to_owned(),
        "#await turn/steer 1000002".to_owned(),
        r#"{"id":1000002,"result":{"turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-2","content":[{"type":"text","text":"focus the main"}]},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]));
    let sid = rig
        .manager
        .create_session(create_spec("collab"))
        .await
        .unwrap();
    // The child's turn/started both opens its node and sets its
    // in-flight turn, so the started node is a steerable target.
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;

    let delivery = rig
        .manager
        .steer(&sid, Some("a2"), "focus the child", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);
    let delivery = rig
        .manager
        .steer(&sid, None, "focus the main", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        steer_texts(&events),
        vec![
            ("a2", Delivery::Injected, "focus the child"),
            ("a1", Delivery::Injected, "focus the main"),
        ]
    );
    // Each accept records the single input on its target: the child
    // node's own agent.input for the native steer.
    assert_eq!(inputs(&events, "focus the child"), vec!["a2"]);
    assert_eq!(inputs(&events, "focus the main"), vec!["a1"]);
    // Injected never queues: one turn total.
    assert_eq!(rig.engine.specs().len(), 1);
}

#[tokio::test]
async fn an_idle_child_answers_invalid() {
    let rig = app_rig(lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        sleep_line(3000),
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        EXIT_OK.to_owned(),
    ]));
    let sid = rig
        .manager
        .create_session(create_spec("collab"))
        .await
        .unwrap();
    // The child's turn/completed closes its node while the parent turn
    // still runs: a codex child with no in-flight turn is a finished
    // target.
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a2" && f.status == AgentStatus::Completed)
        })
    })
    .await;

    let err = rig
        .manager
        .steer(&sid, Some("a2"), "too late", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        steer_texts(&events),
        vec![],
        "a refused steer records nothing"
    );
}

#[test]
fn the_per_turn_advert_follows_the_drive() {
    // turn/steer rides the app-server drive alone; an unwatched exec
    // turn advertises no per-turn channel.
    let engine = CodexEngine::new();
    let unwatched = TurnSpec {
        engine_session: None,
        agent: "a1".to_owned(),
        prompt: "hi".to_owned(),
        model: "gpt-5.4-mini".to_owned(),
        effort: None,
        max_turns: None,
        max_budget_usd: None,
        tool_timeout_s: 120,
        prologue: None,
        system_prompt_extra: None,
        tools: None,
        settings: None,
        kit: None,
        watched: false,
        carry: None,
        usage_baseline: None,
        native_ask: false,
        base_url: None,
    };
    assert_eq!(engine.turn_steer(&unwatched), SteerAdvert::default());
    let watched = TurnSpec {
        watched: true,
        ..unwatched
    };
    assert_eq!(engine.turn_steer(&watched), engine.steer_advert());
}

#[tokio::test]
async fn an_unwatched_turn_degrades_a_mid_turn_steer_to_the_queue() {
    // The default codex shape: no context budget, so turns run
    // unwatched and no mid-turn inject channel exists. A mid-turn
    // steer must answer queued and hold the text for the boundary,
    // never claim injected.
    let engine = ScriptEngine::app_server(&[
        lines(&[sleep_line(3000), final_line("done"), EXIT_OK.to_owned()]),
        lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
    ])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: Some(SteerClass::Injected),
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let mut spec = create_spec("long haul");
    spec.policies = Some(Policies {
        context_budget: Some(ContextBudgetPolicy::Off),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    let delivery = rig
        .manager
        .steer(&sid, None, "sharpen focus", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Queued);

    // The queued text drains as the next turn's prompt.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(!specs[0].watched, "the rig runs unwatched turns");
    assert_eq!(specs[1].prompt, "sharpen focus");
    assert!(
        rig.engine.steered_texts().is_empty(),
        "no inject channel exists on an unwatched turn"
    );
    assert_eq!(
        steer_texts(&events),
        vec![("a1", Delivery::Queued, "sharpen focus")]
    );
    assert_eq!(inputs(&events, "sharpen focus"), vec!["a1"]);
}

#[tokio::test]
async fn an_announced_child_answers_invalid_until_its_turn_starts() {
    let rig = app_rig(lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call-1","tool":"spawnAgent","status":"completed","receiverThreadIds":["ch-1"],"prompt":"paint it","model":"gpt-5.4-mini","agentsStates":{"ch-1":{"status":"pendingInit","message":null}}}}}"#.to_owned(),
        sleep_line(1500),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        sleep_line(1500),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        EXIT_OK.to_owned(),
    ]));
    let sid = rig
        .manager
        .create_session(create_spec("collab"))
        .await
        .unwrap();
    // The spawn announcement opens the node before the child's first
    // turn: a known target with nothing in flight to join.
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;

    let err = rig
        .manager
        .steer(&sid, Some("a2"), "not yet", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(steer_texts(&events), vec![], "the refusal records nothing");
    assert!(inputs(&events, "not yet").is_empty());

    // Once the child's turn/started lands, the same target injects.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let delivery = loop {
        if let Ok(ok) = rig.manager.steer(&sid, Some("a2"), "go now", false).await {
            break ok.delivery;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the started child never became steerable"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert_eq!(delivery, Delivery::Injected);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        steer_texts(&events),
        vec![("a2", Delivery::Injected, "go now")]
    );
    assert_eq!(inputs(&events, "go now"), vec!["a2"]);
    assert!(inputs(&events, "not yet").is_empty());
}

#[tokio::test]
async fn a_handshake_window_steer_lands_at_the_next_boundary() {
    // A watched turn accepts an inject before the drive's handshake
    // names the thread and turn; the parser has no channel yet, so the
    // text requeues and drains at the boundary with its single input
    // record standing.
    let engine = ScriptEngine::app_server(&[
        lines(&[
            sleep_line(3000),
            r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
            r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
            r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer"}}}"#.to_owned(),
            r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
            r#"{"id":2,"result":{"thread":{"id":"th-2"}}}"#.to_owned(),
            r#"{"id":3,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-2","text":"resumed","phase":"final_answer"}}}"#.to_owned(),
            r#"{"method":"turn/completed","params":{"turn":{"id":"tu-2","status":"completed"}}}"#.to_owned(),
            EXIT_OK.to_owned(),
        ]),
    ])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: Some(SteerClass::Injected),
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("collab"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    // Accept-time truth: the watched turn advertises the channel, so
    // the answer is injected even though delivery is still pending.
    let delivery = rig
        .manager
        .steer(&sid, None, "focus", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the refused inject drains as a new turn");
    assert_eq!(specs[1].prompt, "focus");
    assert_eq!(
        steer_texts(&events),
        vec![("a1", Delivery::Injected, "focus")]
    );
    assert_eq!(
        inputs(&events, "focus"),
        vec!["a1"],
        "the requeue records no second input"
    );
}

#[tokio::test]
async fn a_v2_child_steer_answers_unsupported_without_writing_a_frame() {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin.jsonl");
    let rig = app_rig(lines(&[
        format!("#record {}", recorded.display()),
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-v2","agentPath":"/root/kid","model":"gpt-6-luna","reasoningEffort":"low"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-v2","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        gate_line("after_steer"),
        r#"{"method":"turn/completed","params":{"threadId":"ch-v2","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"w1","tool":"wait","status":"completed","senderThreadId":"th-1","receiverThreadIds":[],"agentsStates":{}},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]));
    let sid = rig
        .manager
        .create_session(create_spec("collab v2"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;

    let err = rig
        .manager
        .steer(&sid, Some("a2"), "redirect v2", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::SteerUnsupported { .. }),
        "v2 child must answer unsupported, got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Unsupported);
    rig.runner.open_gate("after_steer");

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(steer_texts(&events), vec![]);
    let stdin = std::fs::read_to_string(&recorded).unwrap_or_default();
    assert!(
        !stdin.contains("turn/steer"),
        "refused v2 steer must write no frame: {stdin}"
    );
}
