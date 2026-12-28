//! `session.steer` against the fake engine: accept-time delivery
//! classification, the `agent.steered` record, the queued degrade with
//! none of send's riders, and the error matrix for unknown, finished,
//! and native targets.

#![expect(clippy::unwrap_used, reason = "tests fail loudly")]

use std::time::Duration;

use ctx::engine::{SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SessionError};
use ctx::store::Store;
use ctx::wire::{AgentStatus, Caps, Delivery, ErrorCode, Event, SessionState};
use serde_json::json;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, decode, final_line, held_turn, input_seq, interrupts,
    lines, listing, rig, rig_with, root_turns, seq_log, session_line, sleep_line, text_line,
    wait_state, wait_text, wait_until,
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

fn rebind_events(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::AgentModel(_) | Event::AgentEngine(_)))
        .count()
}

#[tokio::test]
async fn a_steer_on_an_idle_agent_queues_and_drains_at_the_next_boundary() {
    let rig = rig(&[
        lines(&[session_line("es1"), sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    // No injected advertisement: the steer degrades to the send queue,
    // and the idle agent picks it up at once.
    let ok = rig
        .manager
        .steer(&sid, None, "pick it back up", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Queued);
    assert_eq!(ok.interrupted, None);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The queued text drains as the next turn's prompt, with none of
    // send's riders: no rebind events, and the same binding on the
    // resumed turn.
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "pick it back up");
    assert_eq!(specs[1].model, specs[0].model);
    assert_eq!(
        steer_texts(&events),
        vec![("a1", Delivery::Queued, "pick it back up")]
    );
    assert_eq!(inputs(&events, "pick it back up"), vec!["a1"]);
    assert_eq!(rebind_events(&events), 0);

    // The event rides the wire stream in its contracted shape.
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let steered = frames
        .iter()
        .find(|f| f.r#type == "agent.steered")
        .expect("no agent.steered frame");
    assert_eq!(
        steered.data,
        json!({"agent_id": "a1", "delivery": "queued", "text": "pick it back up"})
    );

    // A finished root stays invalid: steer never reopens a session.
    let err = rig
        .manager
        .steer(&sid, None, "one more thing", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        steer_texts(&after).len(),
        1,
        "a refused steer records nothing"
    );
    assert_eq!(rig.engine.specs().len(), 2, "no turn started");
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().state,
        SessionState::Completed
    );
}

#[tokio::test]
async fn an_injected_steer_joins_the_running_turn() {
    let engine = ScriptEngine::new(&[lines(&[
        sleep_line(3000),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("stay on it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    let delivery = rig
        .manager
        .steer(&sid, None, "focus on the tests", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);

    // The text reaches the engine seam through the parser channel, and
    // both records land at injection, while the turn still runs.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while rig.engine.steered_texts().is_empty() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the steer never reached the parser channel"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.engine.steered_texts(), vec!["focus on the tests"]);
    let events = wait_until(&rig.store, &sid, |events| {
        !inputs(events, "focus on the tests").is_empty()
    })
    .await;
    assert_eq!(
        steer_texts(&events),
        vec![("a1", Delivery::Injected, "focus on the tests")]
    );

    // The injected text never queues: one turn total, one input record,
    // flagged as injected.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1);
    assert_eq!(inputs(&events, "focus on the tests"), vec!["a1"]);
    assert!(events.iter().any(
        |e| matches!(e, Event::AgentInput(i) if i.text == "focus on the tests" && i.injected)
    ));
}

#[tokio::test]
async fn a_refused_injection_requeues_with_its_row_and_the_delivering_turn_lists_it() {
    let engine = ScriptEngine::new(&[
        lines(&[sleep_line(1500), EXIT_OK.to_owned()]),
        lines(&[final_line("done"), EXIT_OK.to_owned()]),
    ])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
    .refusing_steer();
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("stay on it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    // The running turn advertises the channel, so the steer is answered
    // injected; its parser then refuses the text.
    let delivery = rig
        .manager
        .steer(&sid, None, "focus on the tests", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;

    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log)[1],
        listing(&[input_seq(&log, "focus on the tests")]),
        "the turn that delivers the refused injection lists its row"
    );
    assert_eq!(rig.engine.specs()[1].prompt, "focus on the tests");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        inputs(&events, "focus on the tests"),
        vec!["a1"],
        "the requeue records no second input"
    );
}

#[tokio::test]
async fn an_empty_steer_is_invalid_and_records_nothing() {
    let rig = rig(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("busy"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let before = seq_log(&rig.store, &sid).len();

    let err = rig.manager.steer(&sid, None, "", false).await.unwrap_err();
    assert!(
        matches!(&err, SessionError::NotSteerable { detail, .. } if detail == "empty text"),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    assert_eq!(
        seq_log(&rig.store, &sid).len(),
        before,
        "no agent.steered and no agent.input"
    );
}

#[tokio::test]
async fn a_steer_of_an_unknown_agent_is_invalid() {
    let rig = rig(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("busy"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    let err = rig
        .manager
        .steer(&sid, Some("a9"), "hi", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
}

#[tokio::test]
async fn a_native_advert_short_of_injected_is_unsupported() {
    // A reserved class with no delivery machinery must answer loudly
    // instead of riding the inject route.
    let engine = ScriptEngine::new(&[lines(&[
        json!({"native_open": {"key": "n1", "turn_live": true}}).to_string(),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])])
    .with_steer_advert(SteerAdvert {
        main: None,
        native: Some(SteerClass::Relayed),
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("hands off"))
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
        .steer(&sid, Some("a2"), "hi", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::SteerUnsupported { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Unsupported);
}

#[tokio::test]
async fn a_native_node_steers_only_while_its_turn_is_in_flight() {
    // n1 opens announcement-shaped (no in-flight turn yet), n2 opens
    // live; only the live node takes an injection.
    let engine = ScriptEngine::new(&[lines(&[
        json!({"native_open": {"key": "n1"}}).to_string(),
        json!({"native_open": {"key": "n2", "turn_live": true}}).to_string(),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])])
    .with_steer_advert(SteerAdvert {
        main: None,
        native: Some(SteerClass::Injected),
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("two nodes"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a3"))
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

    let delivery = rig
        .manager
        .steer(&sid, Some("a3"), "go now", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Injected);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while rig.engine.steered_texts().is_empty() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the steer never reached the parser channel"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.engine.steered_texts(), vec!["n2:go now"]);

    // The refused steer recorded nothing; the accepted one recorded its
    // pair on the node.
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        steer_texts(&events),
        vec![("a3", Delivery::Injected, "go now")]
    );
    assert!(inputs(&events, "not yet").is_empty());
    assert_eq!(inputs(&events, "go now"), vec!["a3"]);
}

#[tokio::test]
async fn a_native_target_without_an_advertisement_is_unsupported() {
    let rig = rig(&[lines(&[
        json!({"native_open": {"key": "n1"}}).to_string(),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("hands off"))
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
        .steer(&sid, Some("a2"), "hi", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::SteerUnsupported { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Unsupported);

    // Once the reporting turn is cut the node is orphaned: a finished
    // target answers invalid, ahead of the capability question.
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a2" && f.status == AgentStatus::Orphaned)
        })
    })
    .await;
    let err = rig
        .manager
        .steer(&sid, Some("a2"), "hi", false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
}

#[tokio::test]
async fn a_restart_steer_on_a_turn_without_mid_turn_input_queues_and_interrupts() {
    let rig = rig(&[
        held_turn("es1", "working"),
        lines(&[final_line("steered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let ok = rig
        .manager
        .steer(&sid, None, "stop and test", true)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Queued);
    assert_eq!(ok.interrupted, Some(true));

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events).len(), 1);
    assert_eq!(
        steer_texts(&events),
        vec![("a1", Delivery::Queued, "stop and test")]
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "stop and test");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
    assert_eq!(rebind_events(&events), 0);
}

#[tokio::test]
async fn a_restart_steer_the_turn_takes_is_injected_without_an_interrupt() {
    let engine = ScriptEngine::new(&[lines(&[
        sleep_line(1500),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("stay on it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    let ok = rig
        .manager
        .steer(&sid, None, "focus on the tests", true)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    assert_eq!(ok.interrupted, Some(false));

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(interrupts(&events).is_empty());
    assert_eq!(rig.engine.specs().len(), 1);
    assert_eq!(rig.engine.steered_texts(), vec!["focus on the tests"]);
}

#[tokio::test]
async fn a_restart_steer_on_an_idle_agent_queues_without_an_interrupt() {
    let rig = rig(&[
        held_turn("es1", "working"),
        lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    let ok = rig
        .manager
        .steer(&sid, None, "pick it back up", true)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Queued);
    assert_eq!(ok.interrupted, Some(false));

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events).len(), 1, "only the earlier interrupt");
    assert_eq!(rig.engine.specs()[1].prompt, "pick it back up");

    // A finished target stays invalid, restart or not.
    let err = rig
        .manager
        .steer(&sid, None, "one more thing", true)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotSteerable { .. }),
        "got {err:?}"
    );
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    assert_eq!(rig.engine.specs().len(), 2, "no turn started");
}

/// The turn is cut with the session, so nothing tells whether the engine
/// had looked at the text by then.
#[tokio::test]
async fn a_steer_into_a_turn_that_a_rejected_result_ends_goes_to_the_next_turn() {
    let first = lines(&[text_line("at work"), sleep_line(30_000), EXIT_OK.to_owned()]);
    let second = lines(&[sleep_line(300), EXIT_OK.to_owned()]);
    let engine = ScriptEngine::new(&[first, second]).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let mut spec = create_spec("long haul");
    spec.result_schema = Some(json!({"type": "object"}));
    spec.caps = Some(Caps {
        max_result_retries: 1,
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "at work").await;
    for text in ["mind the tests", "and the docs"] {
        let steer = rig.manager.steer(&sid, None, text, false).await.unwrap();
        assert_eq!(steer.delivery, Delivery::Injected);
    }
    let rejected = rig.manager.submit_result(&sid, "a1", json!("no")).await;
    rejected.unwrap_err();
    wait_state(&rig.store, &sid, SessionState::Failed).await;
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    let kept: Vec<&str> = row.queue.iter().map(|entry| entry.text.as_str()).collect();
    assert_eq!(kept, ["mind the tests", "and the docs"]);
    assert_eq!(rig.engine.specs().len(), 1, "a failed session rests");

    rig.manager
        .send(&sid, None, "go on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let result = rig.manager.submit_result(&sid, "a1", json!({})).await;
    result.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "mind the tests\n\nand the docs\n\ngo on");
    assert_eq!(inputs(&events, "mind the tests"), ["a1"], "recorded once");
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert!(row.queue.is_empty());
}

#[tokio::test]
async fn a_kill_drops_the_texts_sent_into_the_turn() {
    let script = lines(&[text_line("at work"), sleep_line(30_000), EXIT_OK.to_owned()]);
    let engine = ScriptEngine::new(&[script]).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "at work").await;
    rig.manager
        .steer(&sid, None, "mind the tests", false)
        .await
        .unwrap();
    rig.manager.kill(&sid).await.unwrap();
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert!(row.queue.is_empty());
}
