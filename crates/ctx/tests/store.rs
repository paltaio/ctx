#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::assert_matches;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use ctx::engine::{TurnEnd, TurnUsage};
use ctx::store::{
    AgentMeta, Binding, ForkAnchor, FsStore, InputTurnMeta, QueuedInput, RetryMeta, SessionMeta,
    Store, StoreError, UsageBaseline,
};
use ctx::wire::{
    AgentFinished, AgentStatus, Event, Log, SessionCreate, SessionState, SessionStateChange,
    StopCause,
};
use tempfile::TempDir;
use tokio::task::spawn_blocking;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/store.rs"]
mod common_store;
use common_fake::{FaultStore, create_spec, exit_lines, final_line, lines, rig_fault};
use common_store::CreateBare;

fn meta() -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            effort: None,
            prompt: "count the machines".into(),
            profiles: BTreeMap::from([("claude".into(), "default".into())]),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        },
        state: SessionState::Created,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::new(),
        pins: BTreeMap::from([("claude".into(), "2.1.201".into())]),
        kit: None,
    }
}

fn log_event(message: &str) -> Event {
    Event::Log(Log {
        level: "info".into(),
        message: message.into(),
    })
}

fn append_n(store: &FsStore, sid: &str, n: usize) {
    for i in 1..=n {
        store
            .append_event(sid, &log_event(&format!("event {i}")))
            .unwrap();
    }
}

fn events_path(state: &Path, sid: &str) -> std::path::PathBuf {
    state.join("sessions").join(sid).join("events.jsonl")
}

#[test]
fn create_materializes_layout_and_meta_roundtrips() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let meta = meta();
    store.create_bare("s1", &meta).unwrap();

    let dir = tmp.path().join("sessions/s1");
    assert!(dir.join("meta.json").is_file());
    assert!(dir.join("events.jsonl").is_file());
    assert!(dir.join("raw").is_dir());
    assert!(dir.join("run").is_dir());
    assert!(dir.join("workspace").is_dir());
    assert!(dir.join("engine/claude").is_dir());

    let mode = fs::metadata(dir.join("run")).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);

    assert_eq!(store.read_meta("s1").unwrap(), meta);
}

#[test]
fn session_meta_applied_seq_and_stop_cause_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut running = meta();
    running.state = SessionState::Running;
    running
        .agents
        .insert("a1".into(), agent_meta(BTreeMap::new()));
    store.create_bare("s1", &running).unwrap();

    let started = Event::SessionState(SessionStateChange {
        state: SessionState::Running,
        stop_cause: None,
        reason: None,
    });
    running.applied_seq = store.append_event("s1", &started).unwrap().seq;
    store.write_meta("s1", &running).unwrap();

    let cause = Some(StopCause::ContextHandoff);
    let finished = Event::AgentFinished(AgentFinished {
        agent_id: "a1".into(),
        status: AgentStatus::Completed,
        stop_cause: cause,
        message: None,
    });
    let completed = Event::SessionState(SessionStateChange {
        state: SessionState::Completed,
        stop_cause: cause,
        reason: None,
    });
    let fault = FaultStore::new(store.into());
    fault.crash_after_append(|event| matches!(event, Event::AgentFinished(_)));
    let frame = fault.append_event("s1", &finished).unwrap();
    let mut settled = running.clone();
    settled.applied_seq = frame.seq;
    let root = settled.agents.get_mut("a1").unwrap();
    root.status = Some(AgentStatus::Completed);
    root.handoff_triggered = true;
    root.stop_cause = cause;
    assert!(fault.write_meta("s1", &settled).is_err());
    assert!(fault.append_event("s1", &completed).is_err());
    drop(fault);

    let store = FsStore::open(tmp.path()).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), running);
    assert_eq!(frame.seq, running.applied_seq + 1);
    assert_eq!(
        store.events_after("s1", running.applied_seq).unwrap(),
        [frame]
    );
    store.write_meta("s1", &settled).unwrap();

    let fault = FaultStore::new(store.into());
    fault.crash_after_append(|event| matches!(event, Event::SessionState(_)));
    let frame = fault.append_event("s1", &completed).unwrap();
    let mut done = settled.clone();
    done.applied_seq = frame.seq;
    done.state = SessionState::Completed;
    done.stop_cause = cause;
    assert!(fault.write_meta("s1", &done).is_err());
    drop(fault);

    let store = FsStore::open(tmp.path()).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), settled);
    assert_eq!(frame.seq, settled.applied_seq + 1);
    assert_eq!(
        store.events_after("s1", settled.applied_seq).unwrap(),
        [frame]
    );
    store.write_meta("s1", &done).unwrap();
    assert_eq!(
        FsStore::open(tmp.path()).unwrap().read_meta("s1").unwrap(),
        done
    );
}

#[test]
fn only_a_missing_watermark_inherits_the_log_tail() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 2);
    assert_eq!(store.read_checkpoint("s1").unwrap().applied_seq, 0);

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value = serde_json::to_value(meta()).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .remove("applied_seq")
        .unwrap();
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert_eq!(store.read_meta("s1").unwrap().applied_seq, 0);
    assert_eq!(store.read_checkpoint("s1").unwrap().applied_seq, 2);
    append_n(&store, "s1", 1);
    assert_eq!(store.read_checkpoint("s1").unwrap().applied_seq, 2);
}

#[test]
fn stored_lifecycle_flags_only_apply_to_their_own_state() {
    for (parent, status, expected) in [
        (None, Some(AgentStatus::Completed), Some("awaiting_result")),
        (Some("a1"), Some(AgentStatus::Completed), None),
        (Some("a1"), None, Some("interrupted")),
        (None, Some(AgentStatus::Failed), None),
    ] {
        let mut value = serde_json::to_value(agent_meta(BTreeMap::new())).unwrap();
        value["parent_id"] = serde_json::json!(parent);
        value["status"] = serde_json::json!(status);
        value["interrupted"] = true.into();
        value["awaiting_result"] = true.into();
        let row: AgentMeta = serde_json::from_value(value).unwrap();
        let written = serde_json::to_value(&row).unwrap();
        for field in ["interrupted", "awaiting_result"] {
            assert_eq!(
                written.get(field).and_then(serde_json::Value::as_bool),
                (expected == Some(field)).then_some(true)
            );
        }
        assert_eq!(serde_json::from_value::<AgentMeta>(written).unwrap(), row);
    }
}

#[test]
fn legacy_meta_defaults_missing_stop_fields() {
    let mut expected = meta();
    expected
        .agents
        .insert("a1".into(), agent_meta(BTreeMap::new()));
    let mut data = serde_json::to_value(&expected).unwrap();
    assert!(data.get("stop_cause").is_none());
    assert!(data["agents"]["a1"].get("stop_cause").is_none());
    data.as_object_mut().unwrap().remove("applied_seq");
    data["agents"]["a1"]
        .as_object_mut()
        .unwrap()
        .remove("handoff_triggered");
    assert_eq!(
        serde_json::from_value::<SessionMeta>(data).unwrap(),
        expected
    );
}

#[tokio::test]
async fn session_writes_stop_after_the_selected_terminal_event() {
    for after_finish in [true, false] {
        let script = lines(&[
            final_line("done"),
            exit_lines(TurnEnd::Completed, Some(StopCause::Completed), true),
        ]);
        let rig = spawn_blocking(move || rig_fault(&[script])).await.unwrap();
        if after_finish {
            rig.fault
                .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
        } else {
            rig.fault.crash_after_append(
                |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed),
            );
        }
        let sid = rig
            .manager
            .create_session(create_spec("finish"))
            .await
            .unwrap();
        rig.fault.wait_for_crash().await;
        // The session answers after it attempts the remaining writes for this event.
        rig.manager.session_state(&sid).await.unwrap();
        let (events, meta) = spawn_blocking(move || {
            let frames = rig.store.events_after(&sid, 0).unwrap();
            let meta = rig.store.read_meta(&sid).unwrap();
            assert!(frames.last().unwrap().seq > meta.applied_seq);
            drop(rig);
            (common_fake::decode(&frames), meta)
        })
        .await
        .unwrap();
        assert_eq!(meta.state, SessionState::Running);
        assert_eq!(meta.agents["a1"].status, None);
        if after_finish {
            assert_matches!(events.last(), Some(Event::AgentFinished(_)));
        } else {
            assert_matches!(
                events.last(),
                Some(Event::SessionState(s)) if s.state == SessionState::Completed
            );
        }
    }
}

#[test]
fn run_dir_is_recreated_confined_when_missing() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    let run = tmp.path().join("sessions/s1/run");
    fs::remove_dir(&run).unwrap();

    assert_eq!(store.run_dir("s1").unwrap(), run);
    let mode = fs::metadata(&run).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
}

#[test]
fn an_external_workspace_skips_the_session_owned_directory() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.config.workspace = Some("/home/user/project".into());
    store.create_bare("s1", &meta).unwrap();

    assert!(!tmp.path().join("sessions/s1/workspace").exists());
    assert!(tmp.path().join("sessions/s1/run").is_dir());
}

#[test]
fn create_existing_session_is_a_conflict() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    let err = store.create_bare("s1", &meta()).unwrap_err();
    assert!(matches!(err, StoreError::Exists { .. }));
}

#[test]
fn meta_rewrite_on_state_change_is_atomic() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    let mut updated = meta();
    updated.state = SessionState::Running;
    updated.agents.insert(
        "a1".into(),
        AgentMeta {
            parent_id: None,
            engine: "claude".into(),
            model: "haiku".into(),
            effort: Some("high".into()),
            definition: Some("reviewer".into()),
            tools: Some(vec!["Read".into(), "Grep".into()]),
            max_turns: Some(4),
            system_prompt_extra: Some("review only".into()),
            depth: 0,
            status: None,
            handoff_triggered: false,
            stop_cause: None,
            engine_sessions: BTreeMap::from([(
                "claude".into(),
                "11111111-2222-3333-4444-555555555555".into(),
            )]),
            engine_marks: BTreeMap::new(),
            turns_used: 2,
            spent_usd: 0.25,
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
    );
    store.write_meta("s1", &updated).unwrap();

    assert_eq!(store.read_meta("s1").unwrap(), updated);
    assert!(!tmp.path().join("sessions/s1/meta.json.tmp").exists());
}

#[test]
fn meta_written_before_pins_existed_deserializes_with_none() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value.as_object_mut().unwrap().remove("pins");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    let read = store.read_meta("s1").unwrap();
    assert!(read.pins.is_empty());
    assert_eq!(read.config, meta().config);
}

#[test]
fn session_env_rides_the_meta_and_old_meta_without_it_loads_empty() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.config.env = BTreeMap::from([("APP_KEY".into(), "on-disk-value".into())]);
    store.create_bare("s1", &meta).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        value["config"]["env"],
        serde_json::json!({"APP_KEY": "on-disk-value"})
    );
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    value["config"].as_object_mut().unwrap().remove("env");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(store.read_meta("s1").unwrap().config.env.is_empty());
}

#[test]
fn agent_meta_without_effort_deserializes_with_none() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.agents.insert(
        "a1".into(),
        AgentMeta {
            parent_id: None,
            engine: "claude".into(),
            model: "haiku".into(),
            effort: Some("high".into()),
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
    );
    store.create_bare("s1", &meta).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["agents"]["a1"]
        .as_object_mut()
        .unwrap()
        .remove("effort");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    assert_eq!(store.read_meta("s1").unwrap().agents["a1"].effort, None);
}

#[test]
fn queue_entries_round_trip_their_seq_and_binding() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    let mut agent = agent_meta(BTreeMap::new());
    let codex = Binding {
        engine: "codex".into(),
        model: "gpt-5.4-mini".into(),
        effort: Some("low".into()),
    };
    let claude = Binding {
        engine: "claude".into(),
        model: "haiku".into(),
        effort: None,
    };
    agent.queue = vec![
        QueuedInput {
            text: "bound".into(),
            seq: Some(7),
            binding: Some(codex.clone()),
            ..QueuedInput::default()
        },
        QueuedInput {
            binding: Some(claude.clone()),
            ..QueuedInput::default()
        },
        QueuedInput {
            seq: Some(9),
            ..QueuedInput::default()
        },
        QueuedInput {
            text: "unbound".into(),
            seq: Some(10),
            ..QueuedInput::default()
        },
        QueuedInput {
            text: "left".into(),
            seq: Some(11),
            binding: Some(claude.clone()),
            rest: true,
        },
    ];
    meta.agents.insert("a1".into(), agent);
    store.create_bare("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    let path = tmp.path().join("sessions/s1/meta.json");
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        value["agents"]["a1"]["queue"],
        serde_json::json!([
            {"text": "bound", "seq": 7,
             "binding": {"engine": "codex", "model": "gpt-5.4-mini", "effort": "low"}},
            {"text": "", "binding": {"engine": "claude", "model": "haiku"}},
            {"text": "", "seq": 9},
            {"text": "unbound", "seq": 10},
            {"text": "left", "seq": 11, "rest": true,
             "binding": {"engine": "claude", "model": "haiku"}},
        ]),
        "absent fields never serialize: a binding entry, a tombstone, an unbound entry"
    );
}

#[test]
fn a_stored_pending_rebind_loads_as_a_tail_binding_entry_and_is_never_written() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent_meta(BTreeMap::new()));
    meta.agents.insert("a2".into(), agent_meta(BTreeMap::new()));
    store.create_bare("s1", &meta).unwrap();

    // a1 is stored by a daemon with kept queues and the rebind slot, a2
    // by one predating kept queues.
    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["agents"]["a1"]["queue"] = serde_json::json!([{"text": "kept"}]);
    value["agents"]["a1"]["pending_rebind"] =
        serde_json::json!({"engine": "codex", "model": "gpt-5.4-mini", "effort": "low"});
    value["agents"]["a2"]["pending_rebind"] =
        serde_json::json!({"engine": "codex", "model": "gpt-5.4-mini"});
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    let read = store.read_meta("s1").unwrap();
    assert_eq!(
        read.agents["a1"].queue,
        vec![
            QueuedInput {
                text: "kept".into(),
                ..QueuedInput::default()
            },
            QueuedInput {
                binding: Some(Binding {
                    engine: "codex".into(),
                    model: "gpt-5.4-mini".into(),
                    effort: Some("low".into()),
                }),
                ..QueuedInput::default()
            },
        ]
    );
    assert_eq!(
        read.agents["a2"].queue,
        vec![QueuedInput {
            binding: Some(Binding {
                engine: "codex".into(),
                model: "gpt-5.4-mini".into(),
                effort: None,
            }),
            ..QueuedInput::default()
        }]
    );

    store.write_meta("s1", &read).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for agent in ["a1", "a2"] {
        assert!(
            value["agents"][agent].get("pending_rebind").is_none(),
            "{agent}: the slot is read, never written"
        );
    }
    assert_eq!(store.read_meta("s1").unwrap(), read);
}

fn agent_meta(engine_sessions: BTreeMap<String, String>) -> AgentMeta {
    AgentMeta {
        parent_id: None,
        engine: "claude".into(),
        model: "haiku".into(),
        effort: None,
        definition: None,
        tools: None,
        max_turns: None,
        system_prompt_extra: None,
        depth: 0,
        status: None,
        handoff_triggered: false,
        stop_cause: None,
        engine_sessions,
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
    }
}

#[test]
fn legacy_scalar_engine_session_keys_under_the_agents_engine() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent_meta(BTreeMap::new()));
    store.create_bare("s1", &meta).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["agents"]["a1"]
        .as_object_mut()
        .unwrap()
        .insert("engine_session".into(), serde_json::json!("es-legacy"));
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    assert_eq!(
        store.read_meta("s1").unwrap().agents["a1"].engine_sessions,
        BTreeMap::from([("claude".to_owned(), "es-legacy".to_owned())])
    );
}

#[test]
fn legacy_null_engine_session_deserializes_empty() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent_meta(BTreeMap::new()));
    store.create_bare("s1", &meta).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["agents"]["a1"]
        .as_object_mut()
        .unwrap()
        .insert("engine_session".into(), serde_json::Value::Null);
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    assert!(
        store.read_meta("s1").unwrap().agents["a1"]
            .engine_sessions
            .is_empty()
    );
}

#[test]
fn engine_sessions_write_the_map_shape_and_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut meta = meta();
    meta.agents.insert(
        "a1".into(),
        agent_meta(BTreeMap::from([
            ("claude".to_owned(), "c-1".to_owned()),
            ("codex".to_owned(), "x-1".to_owned()),
        ])),
    );
    store.create_bare("s1", &meta).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        value["agents"]["a1"]["engine_sessions"],
        serde_json::json!({"claude": "c-1", "codex": "x-1"})
    );

    assert_eq!(store.read_meta("s1").unwrap(), meta);
}

#[test]
fn usage_baselines_round_trip_and_old_meta_without_them_loads_empty() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let totals = TurnUsage {
        input_tokens: 2000,
        cached_input_tokens: Some(1500),
        output_tokens: 10,
        cost_usd: Some(0.002_05),
    };
    let mut agent = agent_meta(BTreeMap::from([("claude".to_owned(), "c-1".to_owned())]));
    agent.usage_baselines = BTreeMap::from([(
        "claude".to_owned(),
        UsageBaseline {
            session: "c-1".to_owned(),
            totals: totals.clone(),
        },
    )]);
    agent.anchors = vec![ForkAnchor {
        seq: 4,
        engine: "claude".to_owned(),
        model: "haiku".to_owned(),
        native_session: Some("c-1".to_owned()),
        path: Some("projects/workspace/c-1.jsonl".into()),
        bytes: Some(12),
        sha256: Some("beef".to_owned()),
        usage_baseline: Some(totals),
    }];
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent);
    store.create_bare("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let row = value["agents"]["a1"].as_object_mut().unwrap();
    assert!(row.remove("usage_baselines").is_some());
    assert!(
        row["anchors"][0]
            .as_object_mut()
            .unwrap()
            .remove("usage_baseline")
            .is_some()
    );
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    let read = store.read_meta("s1").unwrap();
    assert!(read.agents["a1"].usage_baselines.is_empty());
    assert_eq!(read.agents["a1"].anchors[0].usage_baseline, None);
    assert_eq!(read.agents["a1"].anchors[0].sha256.as_deref(), Some("beef"));
}

#[test]
fn a_queue_round_trips_in_accept_order_and_old_meta_without_it_loads_empty() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut agent = agent_meta(BTreeMap::new());
    agent.queue = ["first", "[ctx] agent a2 failed: boom"]
        .into_iter()
        .map(|text| QueuedInput {
            text: text.to_owned(),
            ..QueuedInput::default()
        })
        .collect();
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent);
    store.create_bare("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(
        value["agents"]["a1"]["queue"],
        serde_json::json!([{"text": "first"}, {"text": "[ctx] agent a2 failed: boom"}])
    );
    let row = value["agents"]["a1"].as_object_mut().unwrap();
    assert!(row.remove("queue").is_some());
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(store.read_meta("s1").unwrap().agents["a1"].queue.is_empty());

    // An empty queue is omitted from the written row.
    store
        .write_meta("s1", &store.read_meta("s1").unwrap())
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert!(value["agents"]["a1"].get("queue").is_none());
}

#[test]
fn a_pending_retry_and_its_counters_round_trip_and_old_meta_without_them_loads_empty() {
    const RETRY_FIELDS: [&str; 5] = [
        "retry",
        "rate_waited_s",
        "rate_backoff",
        "overload_waited_s",
        "overload_backoff",
    ];
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut agent = agent_meta(BTreeMap::new());
    agent.retry = Some(RetryMeta {
        kind: "rate_limit".to_owned(),
        due_ms: 1_790_000_000_123,
        charged_s: 120,
        undelivered: 0,
        nudge: None,
    });
    agent.rate_waited_s = 180;
    agent.rate_backoff = 2;
    agent.overload_waited_s = 90;
    agent.overload_backoff = 2;
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent);
    store.create_bare("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let row = value["agents"]["a1"].as_object_mut().unwrap();
    assert_eq!(
        row["retry"],
        serde_json::json!({"kind": "rate_limit", "due_ms": 1_790_000_000_123_i64, "charged_s": 120})
    );
    assert_eq!(row["rate_waited_s"], 180);
    assert_eq!(row["rate_backoff"], 2);
    assert_eq!(row["overload_waited_s"], 90);
    assert_eq!(row["overload_backoff"], 2);

    // A kind this build does not know still loads; adoption drops it.
    row["retry"]["kind"] = serde_json::json!("capacity");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let read = store.read_meta("s1").unwrap();
    assert_eq!(read.agents["a1"].retry.as_ref().unwrap().kind, "capacity");

    let row = value["agents"]["a1"].as_object_mut().unwrap();
    for key in RETRY_FIELDS {
        assert!(row.remove(key).is_some());
    }
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let read = store.read_meta("s1").unwrap();
    assert_eq!(read.agents["a1"].retry, None);
    assert_eq!(read.agents["a1"].rate_waited_s, 0);
    assert_eq!(read.agents["a1"].rate_backoff, 0);
    assert_eq!(read.agents["a1"].overload_waited_s, 0);
    assert_eq!(read.agents["a1"].overload_backoff, 0);

    // Empty fields are omitted from the written row.
    store.write_meta("s1", &read).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for key in RETRY_FIELDS {
        assert!(value["agents"]["a1"].get(key).is_none(), "{key} written");
    }
}

#[test]
fn undelivered_input_round_trips_and_is_omitted_when_there_is_none() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let mut agent = agent_meta(BTreeMap::new());
    agent.retry = Some(RetryMeta {
        kind: "overload".to_owned(),
        due_ms: 5,
        charged_s: 30,
        undelivered: 2,
        nudge: Some("result".to_owned()),
    });
    agent.input_turn = Some(InputTurnMeta {
        seq: 9,
        joined: vec![4],
        completed: true,
    });
    agent.unanchored = vec![7];
    let mut meta = meta();
    meta.agents.insert("a1".into(), agent);
    store.create_bare("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);

    let agent = meta.agents.get_mut("a1").unwrap();
    let retry = agent.retry.as_mut().unwrap();
    (retry.undelivered, retry.nudge) = (0, None);
    agent.input_turn = None;
    agent.unanchored = Vec::new();
    store.write_meta("s1", &meta).unwrap();
    assert_eq!(store.read_meta("s1").unwrap(), meta);
    let path = tmp.path().join("sessions/s1/meta.json");
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let row = &value["agents"]["a1"];
    assert!(row.get("input_turn").is_none());
    assert!(row.get("unanchored").is_none());
    assert!(row["retry"].get("undelivered").is_none());
    assert!(row["retry"].get("nudge").is_none());
}

#[test]
fn meta_tolerates_unknown_fields() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    let path = tmp.path().join("sessions/s1/meta.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["later_field"] = serde_json::json!({"x": 1});
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();

    assert_eq!(store.read_meta("s1").unwrap(), meta());
}

#[test]
fn append_allocates_gapless_seq_and_resumes_after_reopen() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    for i in 1..=3u64 {
        let frame = store.append_event("s1", &log_event("hi")).unwrap();
        assert_eq!(frame.seq, i);
        assert_eq!(frame.sid, "s1");
        assert_eq!(frame.r#type, "log");
    }
    let content = fs::read_to_string(events_path(tmp.path(), "s1")).unwrap();
    assert_eq!(content.lines().count(), 3);
    assert!(content.ends_with('\n'));

    drop(store);
    let store = FsStore::open(tmp.path()).unwrap();
    let frame = store.append_event("s1", &log_event("hi")).unwrap();
    assert_eq!(frame.seq, 4);
}

#[test]
fn torn_tail_without_newline_is_truncated() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 2);
    drop(store);

    let path = events_path(tmp.path(), "s1");
    let intact = fs::read(&path).unwrap();
    let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
    file.write_all(br#"{"v":1,"sid":"s1","seq":3,"ty"#).unwrap();
    drop(file);

    let store = FsStore::open(tmp.path()).unwrap();
    let frame = store.append_event("s1", &log_event("after crash")).unwrap();
    assert_eq!(frame.seq, 3);

    let content = fs::read(&path).unwrap();
    assert!(content.starts_with(&intact));
    #[expect(
        clippy::naive_bytecount,
        reason = "a few bytes; not worth a bytecount dependency"
    )]
    let newlines = content.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(newlines, 3);
    let backfill = store.events_after("s1", 0).unwrap();
    assert_eq!(
        backfill.iter().map(|f| f.seq).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn invalid_final_complete_line_is_truncated() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 2);
    drop(store);

    let path = events_path(tmp.path(), "s1");
    let intact = fs::read(&path).unwrap();
    let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
    file.write_all(b"{\"v\":1,\"sid\":\"s1\"\n").unwrap();
    drop(file);

    let torn = fs::read(&path).unwrap();
    let permissions = fs::metadata(&path).unwrap().permissions();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let backfill = store.events_after("s1", 0).unwrap();
    assert_eq!(
        backfill.iter().map(|f| f.seq).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(store.last_seq("s1").unwrap(), 2);
    assert_eq!(fs::read(&path).unwrap(), torn);
    fs::set_permissions(&path, permissions).unwrap();
    let frame = store.append_event("s1", &log_event("after crash")).unwrap();
    let line = serde_json::to_string(&frame).unwrap();
    assert_eq!(
        fs::read(&path).unwrap(),
        [intact, format!("{line}\n").into_bytes()].concat()
    );
    assert_eq!(frame.seq, 3);
}

#[test]
fn invalid_line_before_the_tail_is_corruption() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 3);
    drop(store);

    let path = events_path(tmp.path(), "s1");
    let content = fs::read_to_string(&path).unwrap();
    let mut lines: Vec<&str> = content.lines().collect();
    lines[1] = "garbage";
    fs::write(&path, lines.join("\n") + "\n").unwrap();

    let store = FsStore::open(tmp.path()).unwrap();
    let err = store.events_after("s1", 0).unwrap_err();
    assert!(matches!(err, StoreError::Corrupt { .. }));
}

#[test]
fn seq_gap_is_corruption() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 3);
    drop(store);

    let path = events_path(tmp.path(), "s1");
    let content = fs::read_to_string(&path).unwrap();
    let kept: Vec<&str> = content
        .lines()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, l)| l)
        .collect();
    fs::write(&path, kept.join("\n") + "\n").unwrap();

    let store = FsStore::open(tmp.path()).unwrap();
    let err = store.append_event("s1", &log_event("hi")).unwrap_err();
    assert!(matches!(err, StoreError::Corrupt { .. }));
}

#[test]
fn backfill_honors_after_seq_across_reopen() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 5);

    let seqs =
        |frames: Vec<ctx::wire::EventFrame>| -> Vec<u64> { frames.iter().map(|f| f.seq).collect() };
    assert_eq!(
        seqs(store.events_after("s1", 0).unwrap()),
        vec![1, 2, 3, 4, 5]
    );
    assert_eq!(seqs(store.events_after("s1", 3).unwrap()), vec![4, 5]);
    assert!(store.events_after("s1", 5).unwrap().is_empty());

    drop(store);
    let store = FsStore::open(tmp.path()).unwrap();
    assert_eq!(seqs(store.events_after("s1", 2).unwrap()), vec![3, 4, 5]);

    let frame = store.append_event("s1", &log_event("late")).unwrap();
    assert_eq!(frame.seq, 6);
    assert_eq!(seqs(store.events_after("s1", 5).unwrap()), vec![6]);
}

#[test]
fn backfill_round_trips_event_payloads() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    let event = log_event("payload check");
    store.append_event("s1", &event).unwrap();

    let frames = store.events_after("s1", 0).unwrap();
    let decoded = Event::decode(&frames[0].r#type, &frames[0].data).unwrap();
    assert_eq!(decoded, event);
}

#[test]
fn listing_reports_corrupt_entries_without_failing() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    store.create_bare("s2", &meta()).unwrap();

    let sessions_dir = tmp.path().join("sessions");
    fs::create_dir(sessions_dir.join("alien")).unwrap();
    fs::create_dir(sessions_dir.join("broken")).unwrap();
    fs::write(sessions_dir.join("broken/meta.json"), b"not json").unwrap();
    fs::write(sessions_dir.join("stray.txt"), b"hello").unwrap();

    let listing = store.list_sessions().unwrap();
    let ids: Vec<&str> = listing
        .sessions
        .iter()
        .map(|(sid, _)| sid.as_str())
        .collect();
    assert_eq!(ids, ["s1", "s2"]);
    let bad: Vec<&str> = listing
        .errors
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(bad, ["alien", "broken", "stray.txt"]);
}

#[test]
fn delete_removes_the_session_dir() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 1);

    store.delete_session("s1").unwrap();
    assert!(!tmp.path().join("sessions/s1").exists());
    assert!(matches!(
        store.delete_session("s1").unwrap_err(),
        StoreError::NotFound { .. }
    ));
    assert!(matches!(
        store.append_event("s1", &log_event("hi")).unwrap_err(),
        StoreError::NotFound { .. }
    ));
}

#[test]
fn raw_turn_log_appends_verbatim_lines() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();

    let mut turn = store.create_raw_turn("s1", "turn-1.jsonl").unwrap();
    turn.append_line(r#"{"type":"system","subtype":"init"}"#)
        .unwrap();
    turn.append_line("plain text passes through untouched")
        .unwrap();
    drop(turn);
    let mut turn = store.create_raw_turn("s1", "turn-1.jsonl").unwrap();
    turn.append_line("appended on reopen").unwrap();

    let content = fs::read_to_string(tmp.path().join("sessions/s1/raw/turn-1.jsonl")).unwrap();
    assert_eq!(
        content,
        "{\"type\":\"system\",\"subtype\":\"init\"}\nplain text passes through untouched\nappended on reopen\n"
    );
}

#[test]
fn path_escaping_and_bind_breaking_names_are_rejected() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    for sid in ["", ".", "..", "a/b", "a\\b", "a:b"] {
        assert!(matches!(
            store.create_bare(sid, &meta()).unwrap_err(),
            StoreError::InvalidName { .. }
        ));
    }
    store.create_bare("s1", &meta()).unwrap();
    assert!(matches!(
        store.create_raw_turn("s1", "../escape").unwrap_err(),
        StoreError::InvalidName { .. }
    ));
}

#[test]
fn last_seq_tracks_appends() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    assert_eq!(store.last_seq("s1").unwrap(), 0);
    append_n(&store, "s1", 3);
    assert_eq!(store.last_seq("s1").unwrap(), 3);
    assert!(matches!(
        store.last_seq("missing").unwrap_err(),
        StoreError::NotFound { .. }
    ));
}

#[test]
fn a_scan_streams_frames_in_order_and_stops_when_asked() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 5);

    let mut seen = Vec::new();
    store
        .scan_events("s1", &mut |frame| {
            seen.push(frame.seq);
            frame.seq < 3
        })
        .unwrap();
    assert_eq!(seen, [1, 2, 3]);
    assert!(matches!(
        store.scan_events("missing", &mut |_| true).unwrap_err(),
        StoreError::NotFound { .. }
    ));
}

#[test]
fn appends_land_during_a_scan_and_stay_out_of_it() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    append_n(&store, "s1", 3);

    // Each visit appends to the same log: were the store lock held for
    // the scan, the first append would block on it forever.
    let mut seen = Vec::new();
    store
        .scan_events("s1", &mut |frame| {
            seen.push(frame.seq);
            store
                .append_event("s1", &log_event("during the scan"))
                .unwrap();
            true
        })
        .unwrap();
    assert_eq!(
        seen,
        [1, 2, 3],
        "the scan ends at the length it started with"
    );
    assert_eq!(store.last_seq("s1").unwrap(), 6);

    let mut seen = Vec::new();
    store
        .scan_events("s1", &mut |frame| {
            seen.push(frame.seq);
            true
        })
        .unwrap();
    assert_eq!(seen, [1, 2, 3, 4, 5, 6]);
}

#[test]
fn recovery_skips_the_applied_prefix_and_repairs_only_the_torn_tail() {
    for fragment in ["partial", "partial\n", "\n"] {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::open(tmp.path()).unwrap();
        store.create_bare("s1", &meta()).unwrap();
        append_n(&store, "s1", 4);
        drop(store);
        let path = events_path(tmp.path(), "s1");
        let data = fs::read_to_string(&path).unwrap();
        let mut lines: Vec<_> = data.lines().collect();
        lines[0] = "invalid applied record";
        let prefix = lines.join("\n") + "\n";
        fs::write(&path, format!("{prefix}{fragment}")).unwrap();

        let store = FsStore::open(tmp.path()).unwrap();
        for after in [2, 4] {
            let mut seen = Vec::new();
            store
                .scan_unapplied("s1", after, &mut |frame| {
                    seen.push(frame.seq);
                    true
                })
                .unwrap();
            assert_eq!(seen, (after + 1..=4).collect::<Vec<_>>());
        }
        let frame = store
            .append_recovered("s1", &log_event("recovered"))
            .unwrap();
        assert_eq!(frame.seq, 5);
        let line = serde_json::to_string(&frame).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            format!("{prefix}{line}\n")
        );
    }
}

#[test]
fn recovery_rejects_missing_and_short_logs() {
    for count in 0..=2 {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::open(tmp.path()).unwrap();
        store.create_bare("s1", &meta()).unwrap();
        append_n(&store, "s1", 3);
        drop(store);
        let path = events_path(tmp.path(), "s1");
        if count == 0 {
            fs::remove_file(&path).unwrap();
        } else {
            let data = fs::read_to_string(&path).unwrap();
            fs::write(
                path,
                data.lines().take(count - 1).collect::<Vec<_>>().join("\n") + "\n",
            )
            .unwrap();
        }
        let store = FsStore::open(tmp.path()).unwrap();
        assert_matches!(
            store.scan_unapplied("s1", 3, &mut |_| true),
            Err(StoreError::Corrupt { .. })
        );
    }
}

#[test]
fn recovery_append_preserves_full_validation() {
    for (sid, seq) in [("s1", 4), ("s2", 2)] {
        for append in [true, false] {
            let tmp = TempDir::new().unwrap();
            let store = FsStore::open(tmp.path()).unwrap();
            store.create_bare("s1", &meta()).unwrap();
            append_n(&store, "s1", 3);
            drop(store);
            let path = events_path(tmp.path(), "s1");
            let data = fs::read_to_string(&path).unwrap();
            let mut lines: Vec<_> = data.lines().collect();
            let bad = ctx::wire::EventFrame::new(sid, seq, &log_event("bad")).unwrap();
            let line = serde_json::to_string(&bad).unwrap();
            lines[1] = &line;
            fs::write(path, lines.join("\n") + "\n").unwrap();
            let store = FsStore::open(tmp.path()).unwrap();
            store.append_recovered("s1", &log_event("repair")).unwrap();
            let result = if append {
                store.append_event("s1", &log_event("next")).map(drop)
            } else {
                store.events_after("s1", 0).map(drop)
            };
            assert_matches!(result, Err(StoreError::Corrupt { .. }));
        }
    }
}

#[test]
fn recovery_reads_both_notice_formats_without_exposing_them() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    store.create_bare("s1", &meta()).unwrap();
    let finish = Event::AgentFinished(AgentFinished {
        agent_id: "a2".into(),
        status: AgentStatus::Completed,
        stop_cause: Some(StopCause::Completed),
        message: None,
    });
    let notice = ctx::store::ChildNotice {
        text: "report".into(),
        notify_parent: true,
    };
    let frame = store
        .append_with_notice("s1", &finish, Some(&notice))
        .unwrap();
    assert!(frame.data.get("child_notice").is_none());
    drop(store);
    let path = events_path(tmp.path(), "s1");
    let mut record: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(record["child_notice"]["text"], "report");
    let legacy = record
        .as_object_mut()
        .unwrap()
        .remove("child_notice")
        .unwrap();
    record["data"]["child_notice"] = legacy;
    record["seq"] = 2.into();
    writeln!(
        fs::OpenOptions::new().append(true).open(path).unwrap(),
        "{record}"
    )
    .unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let frames = store.events_after("s1", 0).unwrap();
    assert_eq!(frames.len(), 2);
    assert!(frames.iter().all(|f| f.data == frame.data));
    let mut saved = Vec::new();
    store
        .scan_records("s1", Some(0), &mut |_, details| {
            saved.push(details.child_notice.unwrap().text);
            true
        })
        .unwrap();
    assert_eq!(saved, ["report", "report"]);
}

#[tokio::test]
async fn recovery_rejects_a_duplicate_at_the_watermark() {
    let (rig, before) = spawn_blocking(|| {
        let rig = rig_fault(&[]);
        let store = &rig.store;
        let mut before = meta();
        before.applied_seq = 1;
        store.create_bare("s1", &before).unwrap();
        let mut file = fs::File::create(events_path(rig.dir.path(), "s1")).unwrap();
        let refusal = Event::AgentFinished(AgentFinished {
            agent_id: "a1".into(),
            status: AgentStatus::Failed,
            stop_cause: Some(StopCause::Refusal),
            message: None,
        });
        for (seq, event) in [
            (1, log_event("first")),
            (2, refusal),
            (2, log_event("last")),
        ] {
            let frame = ctx::wire::EventFrame::new("s1", seq, &event).unwrap();
            serde_json::to_writer(&mut file, &frame).unwrap();
            writeln!(file).unwrap();
        }
        let mut visited = false;
        let result = store.scan_unapplied("s1", before.applied_seq, &mut |_| {
            visited = true;
            true
        });
        assert_matches!(result, Err(StoreError::Corrupt { .. }));
        assert!(!visited);
        (rig, before)
    })
    .await
    .unwrap();
    assert_matches!(
        rig.manager.adopt_unchecked("s1").await,
        Err(ctx::session::SessionError::Store(
            StoreError::Corrupt { .. }
        ))
    );
    spawn_blocking(move || assert_eq!(rig.store.read_meta("s1").unwrap(), before))
        .await
        .unwrap();
}

#[test]
fn recovery_reads_legacy_notices_and_rejects_missing_payloads() {
    use ctx::store::StoredNotice;
    let mut data = serde_json::to_value(agent_meta(BTreeMap::new())).unwrap();
    data["pending_notice_delivery"] = true.into();
    assert!(serde_json::from_value::<AgentMeta>(data.clone()).is_err());
    data["notice"] = "report".into();
    for pending in [true, false] {
        data["pending_notice_delivery"] = pending.into();
        let row: AgentMeta = serde_json::from_value(data.clone()).unwrap();
        let expected = if pending {
            StoredNotice::Pending("report".into())
        } else {
            StoredNotice::Delivered("report".into())
        };
        assert_eq!(row.notice, Some(expected));
        let encoded = serde_json::to_value(&row).unwrap();
        assert!(encoded.get("pending_notice_delivery").is_none());
        assert_eq!(serde_json::from_value::<AgentMeta>(encoded).unwrap(), row);
    }
}

#[test]
fn boundary_concurrent_inspection_preserves_every_append() {
    let tmp = TempDir::new().unwrap();
    let writer = FsStore::open(tmp.path()).unwrap();
    writer.create_bare("s1", &meta()).unwrap();
    let reader = FsStore::open(tmp.path()).unwrap();
    let event = log_event(&"x".repeat(4096));
    for _ in 0..32 {
        writer.append_event("s1", &event).unwrap();
    }
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for seq in 33..=128 {
                assert_eq!(writer.append_event("s1", &event).unwrap().seq, seq);
            }
        });
        start.wait();
        for _ in 0..8 {
            let last = reader.last_seq("s1").unwrap();
            let mut count = 0;
            reader
                .scan_events("s1", &mut |frame| {
                    count += 1;
                    assert_eq!(frame.seq, count);
                    true
                })
                .unwrap();
            assert!(count >= last);
            assert!(reader.events_after("s1", 0).unwrap().len() as u64 >= count);
        }
    });
    let frames = reader.events_after("s1", 0).unwrap();
    assert_eq!(frames.len(), 128);
    for (seq, frame) in (1..).zip(frames) {
        assert_eq!(frame.seq, seq);
    }
}
