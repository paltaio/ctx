//! A `session.send` that carries a model binds its queued input to that
//! model against the fake engine, applied when the turn draining the
//! input starts: the window-scaled ladder rescales at that drain, a send
//! accepted while a turn runs changes nothing until the turn ends, and a
//! send without a model leaves both untouched. A send's effort binds the
//! same way: alone it applies as one `agent.model` carrying the
//! unchanged model, beside a model it rides the same single event, and it
//! never touches the ladder.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::{Binding, Store};
use ctx::wire::{Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, lines, occupancy_line, rig_with, sleep_line,
    wait_state, wait_until, with_context_budget,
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

/// The root agent's `agent.model` payloads as `(model, effort)`.
fn model_rebinds(events: &[Event]) -> Vec<(String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentModel(m) if m.agent_id == "a1" => Some((m.model.clone(), m.effort.clone())),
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
        .create_session(with_context_budget(create_spec("start on fake-1")))
        .await
        .unwrap();
    // The first turn ends, leaving the root idle and reopenable.
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch to fake-2",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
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
        .create_session(with_context_budget(create_spec("stay on fake-1")))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "keep going", None, None, None, true, false)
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
#[expect(
    clippy::too_many_lines,
    reason = "one flow: the accept, the running turn, and the apply"
)]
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
        .create_session(with_context_budget(create_spec("run long on fake-1")))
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
        .send(
            &sid,
            None,
            "switch mid-turn",
            Some("fake-2"),
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    // At accept nothing about the agent changes: no agent.model, the
    // meta keeps fake-1, and the binding rides the queued entry.
    let accepted = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !accepted.iter().any(|e| matches!(e, Event::AgentModel(_))),
        "no agent.model at accept"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].model, "fake-1");
    assert_eq!(
        meta.agents["a1"].queue[0].binding,
        Some(Binding {
            engine: "fake".to_owned(),
            model: "fake-2".to_owned(),
            effort: None,
        })
    );

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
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
        (Some("fake"), Some("fake-2"), None),
        "the bound row records the binding resolved at accept"
    );
    let applied = events
        .iter()
        .position(|e| matches!(e, Event::AgentModel(_)))
        .unwrap();
    let running_snapshot = events
        .iter()
        .position(|e| matches!(e, Event::ContextUsage(u) if u.tokens == 150))
        .unwrap();
    let next_turn = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Event::TurnStarted(_)))
        .map(|(i, _)| i)
        .nth(1)
        .unwrap();
    assert!(
        running_snapshot < applied && applied < next_turn,
        "agent.model lands after the running turn and before the bound turn starts"
    );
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
    assert_eq!(model_rebinds(&events), vec![("fake-2".to_owned(), None)]);
}

#[tokio::test]
async fn an_effort_only_send_rebinds_it_against_the_unchanged_model() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1)],
        false,
        &[
            lines(&[occupancy_line(100), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(300), EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("start on fake-1")))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "think hard",
            None,
            Some("high"),
            None,
            true,
            false,
        )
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

    assert_eq!(
        model_rebinds(&events),
        vec![("fake-1".to_owned(), Some("high".to_owned()))],
        "the effort-only rebind emits one agent.model carrying the unchanged model"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].effort, None);
    assert_eq!(
        specs[1].effort.as_deref(),
        Some("high"),
        "the resume turn runs on the rebound effort"
    );
    assert_eq!(specs[1].model, "fake-1", "the model stays put");
    for (_, window) in usage_windows(&events) {
        assert_eq!(window, W1, "an effort rebind never touches the ladder");
    }
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().agents["a1"]
            .effort
            .as_deref(),
        Some("high"),
        "the rebound effort persists in the agent record"
    );
}

#[tokio::test]
async fn an_idle_rebind_persists_in_the_agent_meta_without_a_turn() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1), ("fake-2", W2)],
        false,
        &[lines(&[occupancy_line(100), EXIT_OK.to_owned()])],
    ));
    let sid = rig
        .manager
        .create_session(create_spec("start on fake-1"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // An empty batch to the completed root applies its binding at accept
    // and runs nothing.
    rig.manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            Some("high"),
            None,
            true,
            false,
        )
        .await
        .unwrap();

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"].model, "fake-2",
        "the rebound model persists before any turn runs"
    );
    assert_eq!(
        meta.agents["a1"].effort.as_deref(),
        Some("high"),
        "the rebound effort persists beside it"
    );
    assert_eq!(rig.engine.specs().len(), 1, "no turn ran for the rebind");
}

#[tokio::test]
async fn a_send_with_model_and_effort_emits_one_agent_model_event() {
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
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "new binding",
            Some("fake-2"),
            Some("high"),
            None,
            true,
            false,
        )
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

    assert_eq!(
        model_rebinds(&events),
        vec![("fake-2".to_owned(), Some("high".to_owned()))],
        "a model+effort send emits exactly one agent.model with the resulting binding"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].model, "fake-2");
    assert_eq!(specs[1].effort.as_deref(), Some("high"));
}

#[tokio::test]
async fn an_effort_send_during_a_running_turn_lands_at_the_boundary() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", W1)],
        false,
        &[
            lines(&[
                occupancy_line(100),
                sleep_line(800),
                occupancy_line(150),
                EXIT_OK.to_owned(),
            ]),
            lines(&[occupancy_line(300), EXIT_OK.to_owned()]),
        ],
    ));
    let mut spec = with_context_budget(create_spec("run long on fake-1"));
    spec.effort = Some("low".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        usage_windows(events).contains(&(100, W1))
    })
    .await;

    rig.manager
        .send(
            &sid,
            None,
            "push harder",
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
        model_rebinds(&events),
        vec![("fake-1".to_owned(), Some("high".to_owned()))],
        "the binding applies against the unchanged model"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[0].effort.as_deref(),
        Some("low"),
        "the running turn keeps its already-built effort"
    );
    assert_eq!(
        specs[1].effort.as_deref(),
        Some("high"),
        "the rebind takes effect at the next turn"
    );
}

/// Another model can refuse the effort the last one took, so only a send
/// that stays on the model keeps it.
#[tokio::test]
async fn an_effort_stays_with_the_model_it_was_given_for() {
    let cases = [
        (Some("fake-2"), None, None),
        (Some("fake-2"), Some("low"), Some("low")),
        (Some("fake-2"), Some(""), None),
        (Some("fake-1"), None, Some("high")),
        (None, None, Some("high")),
        (None, Some(""), None),
        (None, Some(" \t"), None),
    ];
    for (model, effort, expected) in cases {
        let script = lines(&[occupancy_line(100), EXIT_OK.to_owned()]);
        let rig = rig(ScriptEngine::windowed_by_model(
            &[("fake-1", W1), ("fake-2", W2)],
            false,
            &[script.clone(), script],
        ));
        let mut spec = create_spec("start on fake-1");
        spec.effort = Some("high".to_owned());
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        rig.manager
            .send(&sid, None, "go on", model, effort, None, true, false)
            .await
            .unwrap();
        let events = wait_until(&rig.store, &sid, |events| {
            let completed = |e: &&Event| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed);
            events.iter().filter(completed).count() == 2
        })
        .await;

        let case = format!("model {model:?}, effort {effort:?}");
        let expected = expected.map(str::to_owned);
        let specs = rig.engine.specs();
        assert_eq!(specs[0].effort.as_deref(), Some("high"), "{case}");
        assert_eq!(specs[1].effort, expected, "{case}");
        let runs_on = model.unwrap_or("fake-1");
        assert_eq!(specs[1].model, runs_on, "{case}");
        let changed = runs_on != "fake-1" || expected.as_deref() != Some("high");
        let rebinds = changed.then(|| (runs_on.to_owned(), expected.clone()));
        assert_eq!(model_rebinds(&events), Vec::from_iter(rebinds), "{case}");
        let row = &rig.store.read_meta(&sid).unwrap().agents["a1"];
        assert_eq!(row.effort, expected, "{case}");
    }
}

#[tokio::test]
async fn a_blank_effort_at_create_and_spawn_is_the_engines_default() {
    let done = lines(&[EXIT_OK]);
    let waits = lines(&[sleep_line(1000), EXIT_OK.to_owned()]);
    let rig = rig(ScriptEngine::new(&[waits, done.clone(), done]));
    let mut spec = create_spec("start");
    spec.effort = Some(String::new());
    let sid = rig.manager.create_session(spec).await.unwrap();
    let mut child = common_fake::spawn_spec("help");
    child.effort = Some(" ".to_owned());
    rig.manager.spawn_agent(&sid, "a1", child).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let started = events.iter().filter_map(|e| match e {
        Event::AgentStarted(a) => Some(a.effort.as_deref()),
        _ => None,
    });
    assert_eq!(started.collect::<Vec<_>>(), [None, None]);
    assert!(rig.engine.specs().iter().all(|spec| spec.effort.is_none()));
}
