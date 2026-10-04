//! The claude steer surface: the adapter's advertisement mapped into
//! the `session.create` capability block, and session-core routing
//! under that exact advert - a main steer queues and drains as the next
//! turn's plain prompt, a native target answers unsupported.

#![expect(clippy::unwrap_used, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::sync::Arc;

use ctx::engine::claude::ClaudeEngine;
use ctx::engine::{SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SessionError};
use ctx::wire::{Delivery, ErrorCode, Event, SessionState, SteerCapability};
use serde_json::json;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, rig_with, session_line, sleep_line,
    wait_state, wait_until,
};

#[tokio::test]
async fn the_capability_block_maps_the_claude_advert() {
    let rig = rig(&[]);
    rig.manager.register_engine(Arc::new(ClaudeEngine::new()));

    // The same mapping `session.create` answers with, fed by the real
    // adapter's advertisement.
    let engines = vec!["claude".to_owned()];
    let block = rig.manager.steer_capabilities(&engines);
    assert_eq!(
        block,
        BTreeMap::from([(
            "claude".to_owned(),
            SteerCapability {
                main: Some(Delivery::Queued),
                native: None,
            },
        )])
    );
    // The wire shape, null slot included.
    assert_eq!(
        serde_json::to_value(&block).unwrap(),
        json!({"claude": {"main": "queued", "native": null}})
    );
}

#[tokio::test]
async fn under_the_claude_advert_main_queues_and_native_is_unsupported() {
    let engine = ScriptEngine::new(&[
        lines(&[
            session_line("es1"),
            json!({"native_open": {"key": "n1"}}).to_string(),
            sleep_line(30_000),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
    ])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Queued),
        native: None,
    });
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;

    // native: null - steering the open native node has no path.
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

    // main: queued - the steer joins the send queue and runs at the
    // next turn boundary.
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    let delivery = rig
        .manager
        .steer(&sid, None, "pick it back up", false)
        .await
        .unwrap()
        .delivery;
    assert_eq!(delivery, Delivery::Queued);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The queued text is the next turn's plain prompt, with none of
    // send's riders: same binding, no rebind events.
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "pick it back up");
    assert_eq!(specs[1].model, specs[0].model);
    assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
    let steered: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentSteered(s) => Some((s.agent_id.as_str(), s.delivery, s.text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(steered, vec![("a1", Delivery::Queued, "pick it back up")]);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::AgentModel(_) | Event::AgentEngine(_)))
            .count(),
        0
    );
}
