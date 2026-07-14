//! A `session.send` that carries a model rebinds the target agent's model
//! at its next turn boundary against the fake engine: the rescale of the
//! window-scaled ladder is immediate when the agent is idle and deferred
//! to the boundary when a turn is running, and a send without a model
//! leaves both untouched.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::wire::{Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, lines, occupancy_line, rig_with, sleep_line,
    wait_state, wait_until,
};

/// Windows for the two models a rebind moves between; the default ceiling
/// of 0.5 gives C = 500 for `fake-1` and C = 1000 for `fake-2`.
const W1: u64 = 1000;
const W2: u64 = 2000;

fn rig(engine: std::sync::Arc<ScriptEngine>) -> Rig {
    rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
}

/// The `context.usage` snapshots for the root agent as `(tokens, window)`.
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
async fn a_send_with_a_model_rebinds_it_and_rescales_the_idle_ladder() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1), ("fake-2", W2)],
        false,
        &[
            lines(&[occupancy_line(100), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(300), EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(create_spec("start on fake-1"))
        .await
        .unwrap();
    // The first turn ends, leaving the root idle and reopenable.
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "switch to fake-2", Some("fake-2"), None, true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "one turn per model");
    assert_eq!(specs[0].model, "fake-1");
    assert_eq!(
        specs[1].model, "fake-2",
        "the resume turn runs on the rebound model"
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::AgentModel(m) if m.agent_id == "a1" && m.model == "fake-2")
        ),
        "the rebind is logged as an agent.model event"
    );
    let windows = usage_windows(&events);
    assert!(
        windows.contains(&(100, W1)),
        "the first turn's gauge is scaled to fake-1: {windows:?}"
    );
    assert!(
        windows.contains(&(300, W2)),
        "the resume turn's ladder is rescaled to fake-2's window: {windows:?}"
    );
}

#[tokio::test]
async fn a_send_without_a_model_leaves_the_model_and_ladder_untouched() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1), ("fake-2", W2)],
        false,
        &[
            lines(&[occupancy_line(100), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(300), EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(create_spec("stay on fake-1"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "keep going", None, None, true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].model, "fake-1");
    assert_eq!(specs[1].model, "fake-1", "no model means no rebind");
    for (_, window) in usage_windows(&events) {
        assert_eq!(window, W1, "the ladder stays on fake-1's window");
    }
    assert!(
        !events.iter().any(|e| matches!(e, Event::AgentModel(_))),
        "no rebind means no agent.model event"
    );
}

#[tokio::test]
async fn a_model_send_during_a_running_turn_defers_the_rescale_to_the_boundary() {
    // The first turn emits a snapshot, then idles long enough for a
    // mid-turn model send to land, then emits a second snapshot. The
    // second snapshot must still be scored against fake-1's window: the
    // live ladder is not dropped or rescaled under the running turn.
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1), ("fake-2", W2)],
        false,
        &[
            lines(&[
                occupancy_line(100),
                sleep_line(800),
                occupancy_line(150),
                EXIT_OK.to_owned(),
            ]),
            lines(&[occupancy_line(400), EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(create_spec("run long on fake-1"))
        .await
        .unwrap();
    // Wait until the running turn has posted its first snapshot, so the
    // send lands mid-turn during the sleep.
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, W1))
    })
    .await;

    // A live, running agent takes the send without reopen.
    rig.manager
        .send(&sid, None, "switch mid-turn", Some("fake-2"), None, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let windows = usage_windows(&events);
    assert!(
        windows.contains(&(150, W1)),
        "the running turn's post-send snapshot stays on fake-1's window: {windows:?}"
    );
    assert!(
        windows.contains(&(400, W2)),
        "the next turn's ladder is rescaled to fake-2 at the boundary: {windows:?}"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[0].model, "fake-1",
        "the running turn keeps its already-built model"
    );
    assert_eq!(
        specs[1].model, "fake-2",
        "the rebind takes effect at the next turn"
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::AgentModel(m) if m.agent_id == "a1" && m.model == "fake-2")
        ),
        "the mid-turn rebind is logged as an agent.model event"
    );
}
