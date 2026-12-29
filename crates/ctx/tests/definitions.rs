//! Named agent definitions: create-time validation of the `agents`
//! map, `ctx spawn --agent` resolution and field-by-field overrides,
//! the spawn-time tools check against the effective engine, turn-cap
//! composition, and adoption re-arming the resolved fields.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::{Engine, TurnSpec};
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SessionError, SpawnSpec};
use ctx::store::{AgentMeta, SessionMeta, Store};
use ctx::wire::{AgentDefinition, AgentStatus, Caps, Event, SessionCreate, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, long_turn, rig_with, slow_turn,
    wait_until,
};

/// A rig on the surfaced fake engine, with a second surface-less engine
/// registered as `plain`.
fn surfaced_rig(scripts: &[String]) -> Rig {
    let rig = rig_with(
        ScriptEngine::surfaced("fake", scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.manager
        .register_engine(ScriptEngine::configured("plain", &[], &[]) as Arc<dyn Engine>);
    rig
}

fn definition(f: impl FnOnce(&mut AgentDefinition)) -> AgentDefinition {
    let mut def = AgentDefinition::default();
    f(&mut def);
    def
}

/// The create spec with one named definition.
fn spec_with(name: &str, def: AgentDefinition) -> SessionCreate {
    let mut spec = create_spec("orchestrate");
    spec.agents = Some(BTreeMap::from([(name.to_owned(), def)]));
    spec
}

fn spawn_by_name(name: &str, prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: None,
        model: None,
        effort: None,
        prompt: prompt.to_owned(),
        agent: Some(name.to_owned()),
    }
}

/// Waits until the engine has been asked to run `n` turns, then returns
/// the recorded specs.
async fn wait_specs(rig: &Rig, n: usize) -> Vec<TurnSpec> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let specs = rig.engine.specs();
        if specs.len() >= n {
            return specs;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {n} turns; got {}",
            specs.len()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn create_rejects_each_invalid_definition_shape() {
    let rig = surfaced_rig(&[]);
    let invalid = |name: &'static str, def: AgentDefinition| {
        let manager = Arc::clone(&rig.manager);
        async move {
            match manager.create_session(spec_with(name, def)).await {
                Err(SessionError::InvalidAgents { detail }) => detail,
                other => panic!("expected invalid agents, got {other:?}"),
            }
        }
    };

    let detail = invalid("Reviewer", definition(|_| {})).await;
    assert!(detail.contains("must match"), "got {detail}");
    let detail = invalid("", definition(|_| {})).await;
    assert!(detail.contains("must match"), "got {detail}");

    let detail = invalid("w", definition(|d| d.max_turns = Some(0))).await;
    assert!(
        detail.contains("max_turns must be positive"),
        "got {detail}"
    );

    let detail = invalid(
        "w",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.tools = Some(Vec::new());
        }),
    )
    .await;
    assert!(detail.contains("must not be empty"), "got {detail}");

    let detail = invalid("w", definition(|d| d.tools = Some(vec!["Read".to_owned()]))).await;
    assert!(detail.contains("tools requires engine"), "got {detail}");

    // A registered engine without a restriction mechanism, and an
    // engine that is not registered at all, both fail the same way.
    for engine in ["plain", "ghost"] {
        let detail = invalid(
            "w",
            definition(|d| {
                d.engine = Some(engine.to_owned());
                d.tools = Some(vec!["Read".to_owned()]);
            }),
        )
        .await;
        assert!(
            detail.contains("no tool-restriction mechanism"),
            "got {detail}"
        );
    }

    let detail = invalid(
        "w",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.tools = Some(vec!["Subagent".to_owned()]);
        }),
    )
    .await;
    assert!(detail.contains("never grantable"), "got {detail}");

    let detail = invalid(
        "w",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.tools = Some(vec!["Read".to_owned(), "Bogus".to_owned()]);
        }),
    )
    .await;
    assert!(
        detail.contains("outside the fake standard tool surface"),
        "got {detail}"
    );
}

#[tokio::test]
async fn an_unmounted_engine_definition_passes_create_and_fails_at_spawn() {
    let rig = surfaced_rig(&[slow_turn("root")]);
    let spec = spec_with("scout", definition(|d| d.engine = Some("plain".to_owned())));
    let sid = rig.manager.create_session(spec).await.unwrap();

    wait_specs(&rig, 1).await;
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_by_name("scout", "look around"))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::NoProfile { engine } if engine == "plain"),
        "got {err:?}"
    );
}

#[tokio::test]
async fn spawn_by_name_applies_the_definition_and_flags_override() {
    let rig = surfaced_rig(&[
        long_turn(),
        lines(&[final_line("child one"), EXIT_OK.to_owned()]),
        lines(&[final_line("child two"), EXIT_OK.to_owned()]),
    ]);
    let spec = spec_with(
        "worker",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.model = Some("def-model".to_owned());
            d.effort = Some("low".to_owned());
            d.max_turns = Some(5);
            d.system_prompt_extra = Some("WORKER EXTRA".to_owned());
            d.tools = Some(vec!["Read".to_owned(), "Shell".to_owned()]);
        }),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_specs(&rig, 1).await;

    let id = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_by_name("worker", "do a chunk"))
        .await
        .unwrap();
    assert_eq!(id, "a2");
    let specs = wait_specs(&rig, 2).await;
    assert_eq!(specs[1].model, "def-model");
    assert_eq!(specs[1].effort.as_deref(), Some("low"));
    assert_eq!(specs[1].max_turns, Some(5));
    assert_eq!(
        specs[1].system_prompt_extra.as_deref(),
        Some("WORKER EXTRA")
    );
    assert_eq!(
        specs[1].tools,
        Some(vec!["Read".to_owned(), "Shell".to_owned()])
    );
    assert_eq!(
        specs[0].tools, None,
        "an undecorated agent's turns carry no restriction"
    );

    // Inline flags override field-by-field; the rest of the definition
    // still applies.
    let id = rig
        .manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: None,
                model: Some("flag-model".to_owned()),
                effort: None,
                prompt: "another chunk".to_owned(),
                agent: Some("worker".to_owned()),
            },
        )
        .await
        .unwrap();
    assert_eq!(id, "a3");
    let specs = wait_specs(&rig, 3).await;
    assert_eq!(specs[2].model, "flag-model");
    assert_eq!(specs[2].effort.as_deref(), Some("low"));
    assert_eq!(
        specs[2].system_prompt_extra.as_deref(),
        Some("WORKER EXTRA")
    );

    // agent.started names the applied definition; the root carries none.
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(a) if a.agent_id == "a3"))
    })
    .await;
    let started: Vec<(String, Option<String>)> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentStarted(a) => Some((a.agent_id.clone(), a.definition.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        started,
        vec![
            ("a1".to_owned(), None),
            ("a2".to_owned(), Some("worker".to_owned())),
            ("a3".to_owned(), Some("worker".to_owned())),
        ]
    );

    // The meta agent table records the definition and its resolved
    // fields, projected once the children's finishes sync it.
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::AgentFinished(_)))
            .count()
            >= 2
    })
    .await;
    let meta = rig.store.read_meta(&sid).unwrap();
    let a2 = &meta.agents["a2"];
    assert_eq!(a2.definition.as_deref(), Some("worker"));
    assert_eq!(a2.tools, Some(vec!["Read".to_owned(), "Shell".to_owned()]));
    assert_eq!(a2.max_turns, Some(5));
    assert_eq!(a2.system_prompt_extra.as_deref(), Some("WORKER EXTRA"));
    assert_eq!(meta.agents["a1"].definition, None);
}

#[tokio::test]
async fn an_unknown_name_and_an_unnamed_engine_fail_the_spawn() {
    let rig = surfaced_rig(&[slow_turn("root")]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_specs(&rig, 1).await;

    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_by_name("ghost", "boo"))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::UnknownDefinition { name } if name == "ghost"),
        "got {err:?}"
    );

    let err = rig
        .manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: None,
                model: None,
                effort: None,
                prompt: "adrift".to_owned(),
                agent: None,
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::EngineUnnamed), "got {err:?}");
}

#[tokio::test]
async fn a_tools_spawn_fails_on_an_effective_engine_without_a_mechanism() {
    let rig = surfaced_rig(&[slow_turn("root"), slow_turn("child")]);
    let mut spec = spec_with(
        "reader",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.tools = Some(vec!["Read".to_owned()]);
        }),
    );
    spec.profiles
        .insert("plain".to_owned(), "default".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_specs(&rig, 1).await;

    // An `--engine` override onto an engine with no restriction
    // mechanism fails before anything executes.
    let err = rig
        .manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("plain".to_owned()),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "read things".to_owned(),
                agent: Some("reader".to_owned()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, SessionError::ToolsUnsupported { detail }
            if detail == "engine plain has no tool-restriction mechanism"),
        "got {err:?}"
    );
    assert_eq!(rig.engine.specs().len(), 1, "no child turn started");

    // A same-engine override stays a working no-op.
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("fake".to_owned()),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "read things".to_owned(),
                agent: Some("reader".to_owned()),
            },
        )
        .await
        .unwrap();
    let specs = wait_specs(&rig, 2).await;
    assert_eq!(specs[1].tools, Some(vec!["Read".to_owned()]));
}

#[tokio::test]
async fn the_tighter_of_definition_and_session_turn_caps_binds() {
    // Child one: definition cap 1, no session cap - one turn, then the
    // queued send exhausts it. Child two under a session cap of 1 with
    // definition cap 5: the session cap binds.
    let rig = surfaced_rig(&[
        slow_turn("root"),
        lines(&[final_line("one and done"), EXIT_OK.to_owned()]),
    ]);
    let spec = spec_with(
        "brief",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.model = Some("fake-1".to_owned());
            d.max_turns = Some(1);
        }),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_specs(&rig, 1).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_by_name("brief", "one shot"))
        .await
        .unwrap();
    let specs = wait_specs(&rig, 2).await;
    assert_eq!(specs[1].max_turns, Some(1), "the definition seeds the cap");

    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;
    // The revival send has no turn allowance left: the child finishes
    // cap-exceeded instead of running a second turn.
    rig.manager
        .send(&sid, Some("a2"), "again", None, None, None, false, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"
                && f.status == AgentStatus::CapExceeded)
        })
    })
    .await;

    // A session cap tighter than the definition's binds instead.
    let rig = surfaced_rig(&[slow_turn("root"), slow_turn("child")]);
    let mut spec = spec_with(
        "roomy",
        definition(|d| {
            d.engine = Some("fake".to_owned());
            d.model = Some("fake-1".to_owned());
            d.max_turns = Some(5);
        }),
    );
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(1),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_specs(&rig, 1).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_by_name("roomy", "one shot"))
        .await
        .unwrap();
    let specs = wait_specs(&rig, 2).await;
    assert_eq!(specs[1].max_turns, Some(1), "the session cap is tighter");
}

#[tokio::test]
async fn adoption_restores_the_definition_fields_for_later_execs() {
    let rig = surfaced_rig(&[lines(&[final_line("resumed"), EXIT_OK.to_owned()])]);
    let agent = |definition: Option<&str>| AgentMeta {
        parent_id: definition.is_some().then(|| "a1".to_owned()),
        engine: "fake".to_owned(),
        model: "fake-1".to_owned(),
        effort: None,
        definition: definition.map(str::to_owned),
        tools: definition.map(|_| vec!["Read".to_owned()]),
        max_turns: definition.map(|_| 2),
        system_prompt_extra: definition.map(|_| "WORKER EXTRA".to_owned()),
        depth: u32::from(definition.is_some()),
        status: None,
        handoff_triggered: false,
        stop_cause: None,
        engine_sessions: definition
            .map(|_| BTreeMap::from([("fake".to_owned(), "es-2".to_owned())]))
            .unwrap_or_default(),
        engine_marks: BTreeMap::new(),
        turns_used: u32::from(definition.is_some()),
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
    };
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: create_spec("adopted"),
        state: SessionState::Suspended,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([
            ("a1".to_owned(), agent(None)),
            ("a2".to_owned(), agent(Some("worker"))),
        ]),
        pins: BTreeMap::new(),
        kit: None,
    };
    rig.store
        .create_session("s-def", &meta, &BTreeMap::new())
        .unwrap();

    rig.manager.adopt_session("s-def").await.unwrap();
    rig.manager
        .send(
            "s-def",
            Some("a2"),
            "pick it up",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    let specs = wait_specs(&rig, 1).await;
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-2"));
    assert_eq!(specs[0].tools, Some(vec!["Read".to_owned()]));
    assert_eq!(
        specs[0].system_prompt_extra.as_deref(),
        Some("WORKER EXTRA")
    );
    assert_eq!(
        specs[0].max_turns,
        Some(1),
        "one of the definition's two turns is already used"
    );
}
