//! One session serving two registered fake engines: a root agent on one
//! engine spawns a child on the other, each engine runs only its own
//! agent's turns, resumes ride each engine's own native session id, and
//! the ladder scales each agent's gauge to its own engine's window.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::sync::Arc;

use ctx::engine::Engine;
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SpawnSpec};
use ctx::store::Store;
use ctx::wire::{Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, lines, occupancy_line, rig_with, session_line,
    sleep_line, wait_state, wait_until,
};

/// Windows for the two engines; the default ceiling of 0.5 gives C = 500
/// for alpha and C = 1000 for beta, with every scripted occupancy below
/// the first step threshold.
const ALPHA_WINDOW: u64 = 1000;
const BETA_WINDOW: u64 = 2000;

/// The `context.usage` snapshots for one agent as `(tokens, window,
/// ceiling)`.
fn usage(events: &[Event], agent: &str) -> Vec<(u64, u64, u64)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ContextUsage(u) if u.agent_id == agent => Some((u.tokens, u.window, u.ceiling)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives all the per-engine assertions"
)]
async fn two_engines_serve_one_session_with_per_engine_resumes_and_windows() {
    let alpha = ScriptEngine::configured_windowed(
        "alpha",
        ALPHA_WINDOW,
        &[
            // Root turn 1: outlives the spawn, records its native
            // session, gauges its own window.
            lines(&[
                session_line("alpha-s1"),
                occupancy_line(100),
                sleep_line(600),
                final_line("phase one"),
                EXIT_OK.to_owned(),
            ]),
            // Root turn 2: the child's completion summary.
            lines(&[final_line("all done"), EXIT_OK.to_owned()]),
            // Root turn 3: revived by the child's re-completion.
            lines(&[final_line("all done v2"), EXIT_OK.to_owned()]),
        ],
    );
    let beta = ScriptEngine::configured_windowed(
        "beta",
        BETA_WINDOW,
        &[
            lines(&[
                session_line("beta-s1"),
                occupancy_line(150),
                final_line("child v1"),
                EXIT_OK.to_owned(),
            ]),
            // Child revival turn.
            lines(&[
                occupancy_line(300),
                final_line("child v2"),
                EXIT_OK.to_owned(),
            ]),
        ],
    );
    let rig = rig_with(
        Arc::clone(&alpha),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.manager
        .register_engine(Arc::clone(&beta) as Arc<dyn Engine>);

    let mut spec = create_spec("orchestrate across engines");
    spec.engine = "alpha".to_owned();
    spec.profiles = BTreeMap::from([
        ("alpha".to_owned(), "default".to_owned()),
        ("beta".to_owned(), "default".to_owned()),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("beta".to_owned()),
                model: Some("fake-2".to_owned()),
                effort: None,
                prompt: "child work".to_owned(),
                agent: None,
            },
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // A send revives the child on its own engine; its re-completion
    // cascades a revival turn to the root on the other.
    rig.manager
        .send(&sid, Some("a2"), "one more fix", None, None, false)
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

    // Each engine executed exactly its own agent's turns, on its own
    // model.
    let a = alpha.specs();
    let b = beta.specs();
    assert_eq!(a.len(), 3, "the root ran three turns on alpha");
    assert_eq!(b.len(), 2, "the child ran two turns on beta");
    assert_eq!(a[0].prompt, "orchestrate across engines");
    assert_eq!(a[1].prompt, "Agent a2 completed: child v1");
    assert_eq!(a[2].prompt, "Agent a2 completed: child v2");
    assert_eq!(b[0].prompt, "child work");
    assert_eq!(b[1].prompt, "one more fix");
    assert!(a.iter().all(|s| s.model == "fake-1"));
    assert!(b.iter().all(|s| s.model == "fake-2"));
    for (agent, engine) in [("a1", "alpha"), ("a2", "beta")] {
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::AgentStarted(s) if s.agent_id == agent && s.engine == engine
            )),
            "agent {agent} started on engine {engine}"
        );
    }

    // Each turn received its own engine's native session id to resume.
    assert_eq!(a[0].engine_session, None);
    assert_eq!(a[1].engine_session.as_deref(), Some("alpha-s1"));
    assert_eq!(a[2].engine_session.as_deref(), Some("alpha-s1"));
    assert_eq!(b[0].engine_session, None);
    assert_eq!(b[1].engine_session.as_deref(), Some("beta-s1"));

    // The agent table maps each agent to its engine and native session.
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "alpha");
    assert_eq!(
        meta.agents["a1"].engine_sessions,
        BTreeMap::from([("alpha".to_owned(), "alpha-s1".to_owned())])
    );
    assert_eq!(meta.agents["a2"].engine, "beta");
    assert_eq!(
        meta.agents["a2"].engine_sessions,
        BTreeMap::from([("beta".to_owned(), "beta-s1".to_owned())])
    );

    // Each agent's gauge is scaled to its own engine's window.
    let a1_usage = usage(&events, "a1");
    let a2_usage = usage(&events, "a2");
    assert!(
        a1_usage.iter().any(|(tokens, ..)| *tokens == 100),
        "got {a1_usage:?}"
    );
    for (_, window, ceiling) in &a1_usage {
        assert_eq!((*window, *ceiling), (ALPHA_WINDOW, ALPHA_WINDOW / 2));
    }
    for tokens in [150, 300] {
        assert!(
            a2_usage.iter().any(|(t, ..)| *t == tokens),
            "got {a2_usage:?}"
        );
    }
    for (_, window, ceiling) in &a2_usage {
        assert_eq!((*window, *ceiling), (BETA_WINDOW, BETA_WINDOW / 2));
    }
}
