//! Observe-only native nodes in the agent tree: open/close lifecycles
//! reported by the turn stream, cap exclusion, orphan-on-exit, adoption
//! orphaning, and the observe-only rejections on every driving surface.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ctx::harness::HarnessConfig;
use ctx::server::EventHub;
use ctx::session::{LocalProcessRunner, ManagerConfig, SessionError, SessionManager};
use ctx::store::{AgentMeta, FsStore, NativeMeta, SessionMeta, Store};
use ctx::wire::{
    AgentFinished, AgentSource, AgentStarted, AgentStatus, Caps, EngineDeathPolicy, Event,
    Policies, SessionState, TaskUsage,
};
use serde_json::{Value, json};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;

use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, long_turn, rig, rig_with,
    sleep_line, spawn_spec, wait_state, wait_until, with_context_budget,
};
use common_helper::{call, request};

#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
fn native_open(fields: Value) -> String {
    json!({ "native_open": fields }).to_string()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
fn native_update(fields: Value) -> String {
    json!({ "native_update": fields }).to_string()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
fn native_close(fields: Value) -> String {
    json!({ "native_close": fields }).to_string()
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed caps field"
)]
fn caps(f: impl FnOnce(&mut Caps)) -> Option<Caps> {
    let mut caps = Caps::default();
    f(&mut caps);
    Some(caps)
}

fn started<'a>(events: &'a [Event], id: &str) -> &'a AgentStarted {
    events
        .iter()
        .find_map(|e| match e {
            Event::AgentStarted(s) if s.agent_id == id => Some(s),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no agent.started for {id}: {events:#?}"))
}

fn finished<'a>(events: &'a [Event], id: &str) -> &'a AgentFinished {
    events
        .iter()
        .find_map(|e| match e {
            Event::AgentFinished(f) if f.agent_id == id => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no agent.finished for {id}: {events:#?}"))
}

async fn wait_started(rig: &Rig, sid: &str, id: &str) -> Vec<Event> {
    wait_until(&rig.store, sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == id))
    })
    .await
}

#[tokio::test]
async fn native_nodes_open_and_close_with_reported_statuses() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "w1", "name": "research-run", "model": "m-x"})),
        native_open(
            json!({"key": "w1.1", "parent": "w1", "phase_index": 1, "phase_title": "Explore"}),
        ),
        native_close(json!({"key": "w1.1", "status": "completed", "message": "explored"})),
        native_close(json!({"key": "w1", "status": "failed", "message": "run aborted"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let mut spec = create_spec("observe");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    assert_eq!(started(&events, "a1").effort.as_deref(), Some("high"));
    let run = started(&events, "a2");
    assert_eq!(run.source, AgentSource::Native);
    assert_eq!(run.parent_id.as_deref(), Some("a1"));
    assert_eq!(run.depth, 1);
    assert_eq!(run.engine, "fake");
    assert_eq!(run.name.as_deref(), Some("research-run"));
    assert_eq!(run.model.as_deref(), Some("m-x"));
    // The session's effort pin never reaches an observe-only node.
    assert_eq!(run.effort, None);
    let child = started(&events, "a3");
    assert_eq!(child.source, AgentSource::Native);
    assert_eq!(child.parent_id.as_deref(), Some("a2"));
    assert_eq!(child.depth, 2);
    assert_eq!(child.model, None);
    assert_eq!(child.effort, None);
    assert_eq!(child.phase_index, Some(1));
    assert_eq!(child.phase_title.as_deref(), Some("Explore"));

    let child_end = finished(&events, "a3");
    assert_eq!(child_end.status, AgentStatus::Completed);
    assert_eq!(child_end.message.as_deref(), Some("explored"));
    let run_end = finished(&events, "a2");
    assert_eq!(run_end.status, AgentStatus::Failed);
    assert_eq!(run_end.message.as_deref(), Some("run aborted"));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::Orphaned)),
        "both nodes closed by report, none orphaned"
    );
    // Observe-only: node closes queue nothing toward the reporter.
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.agent_id != "a1")),
        "got {events:#?}"
    );

    // The nodes ride the meta agent table like any agent. The meta
    // projection trails the event log; wait for the statuses to land
    // before asserting on them.
    wait_until(&rig.store, &sid, |_| {
        let meta = rig.store.read_meta(&sid).unwrap();
        ["a2", "a3"]
            .into_iter()
            .all(|id| meta.agents.get(id).is_some_and(|a| a.status.is_some()))
    })
    .await;
    let meta = rig.store.read_meta(&sid).unwrap();
    let run_row = &meta.agents["a2"];
    assert_eq!(
        run_row.native.as_ref().unwrap().name.as_deref(),
        Some("research-run")
    );
    assert_eq!(run_row.status, Some(AgentStatus::Failed));
    assert_eq!(run_row.model, "m-x");
    let child_row = &meta.agents["a3"];
    assert_eq!(child_row.parent_id.as_deref(), Some("a2"));
    assert_eq!(child_row.native.as_ref().unwrap().phase_index, Some(1));
    assert_eq!(child_row.status, Some(AgentStatus::Completed));

    // And they list.
    let agents = rig.manager.list_agents(&sid).await.unwrap();
    let row = |id: &str| agents.iter().find(|a| a.id == id).unwrap();
    assert_eq!(row("a2").state, "failed");
    assert_eq!(row("a2").parent.as_deref(), Some("a1"));
    assert_eq!(row("a3").state, "completed");
}

#[tokio::test]
async fn task_updates_for_a_backed_task_attribute_to_the_node() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "t1", "name": "bg-agent"})),
        native_update(
            json!({"key": "t1", "update": {"task_id": "t1", "phase": "updated", "status": "running"}}),
        ),
        // An update whose key no node is open under falls back to the
        // reporting agent.
        native_update(json!({"key": "unopened", "update": {"task_id": "t2", "phase": "updated"}})),
        native_close(json!({"key": "t1", "status": "completed"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("attributed"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let update = |task_id: &str| {
        events
            .iter()
            .find_map(|e| match e {
                Event::TaskUpdate(u) if u.task_id == task_id => Some(u),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no task.update for {task_id}: {events:#?}"))
    };
    let attributed = update("t1");
    assert_eq!(
        attributed.agent_id, "a2",
        "the update carries the node's agent id"
    );
    assert_eq!(attributed.status.as_deref(), Some("running"));
    assert_eq!(update("t2").agent_id, "a1");
    // The node's lifecycle stands around the update.
    assert_eq!(started(&events, "a2").name.as_deref(), Some("bg-agent"));
    assert_eq!(finished(&events, "a2").status, AgentStatus::Completed);
}

#[tokio::test]
async fn transcript_lines_stream_to_the_open_node_and_precede_its_close() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "tailed", "transcript": "tails/n1.jsonl"})),
        sleep_line(3000),
        native_close(json!({"key": "n1", "status": "completed"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("tail me"))
        .await
        .unwrap();
    wait_started(&rig, &sid, "a2").await;

    // The transcript file appears and grows while the node is open.
    let dir = rig
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("tails");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("n1.jsonl");
    std::fs::write(
        &file,
        "{\"input\":\"do the sub-task\"}\n{\"text\":\"working\"}\n",
    )
    .unwrap();

    // The tail streams mid-run: both events land, node-attributed,
    // before the node closes.
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a2" && t.text == "working"))
    })
    .await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.text == "do the sub-task")),
        "the first transcript input rides the node: {events:#?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2")),
        "the tail streamed while the node was still open"
    );

    // A line landing near the close is still emitted ahead of the
    // node's finish - live when a poll catches it, backfilled at close
    // otherwise - and exactly once either way.
    let mut grown = std::fs::read(&file).unwrap();
    grown.extend_from_slice(b"{\"text\":\"late\"}\n");
    std::fs::write(&file, grown).unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let late_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a2" && t.text == "late"))
        .expect("the late line was emitted");
    let finished_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
        .expect("the node finished");
    assert!(late_at < finished_at, "transcript lines precede the close");
    for text in ["working", "late"] {
        let count = events
            .iter()
            .filter(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a2" && t.text == text))
            .count();
        assert_eq!(count, 1, "{text} emitted exactly once");
    }
}

#[tokio::test]
async fn lines_unread_at_close_backfill_before_the_node_finishes() {
    // The whole transcript exists before the node opens, and the close
    // follows the open on the next stream line: nothing is left for a
    // live poll, so the lines land through the close-time backfill. The
    // final line has no trailing newline; the close reads it whole.
    let rig = rig(&[lines(&[
        sleep_line(1500),
        native_open(json!({"key": "n1", "name": "backfilled", "transcript": "tails/n1.jsonl"})),
        native_close(json!({"key": "n1", "status": "completed"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("backfill"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let dir = rig
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("tails");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("n1.jsonl"),
        "{\"input\":\"seeded\"}\n{\"text\":\"one\"}\n{\"text\":\"tail\"}",
    )
    .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let finished_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
        .expect("the node finished");
    let input_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.text == "seeded"))
        .expect("the prompt input was backfilled");
    assert!(input_at < finished_at);
    for text in ["one", "tail"] {
        let at = events
            .iter()
            .position(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a2" && t.text == text))
            .unwrap_or_else(|| panic!("{text} was not backfilled: {events:#?}"));
        assert!(at < finished_at, "{text} lands before the node's finish");
    }
}

#[tokio::test]
async fn a_silent_turn_with_an_open_transcript_stalls() {
    let engine = ScriptEngine::new(&[lines(&[
        native_open(json!({"key": "n1", "name": "silent", "transcript": "tails/n1.jsonl"})),
        sleep_line(30_000),
    ])]);
    let config = ManagerConfig {
        stall_timeout: Duration::from_millis(600),
        ..ManagerConfig::default()
    };
    let rig = rig_with(engine, config, HarnessConfig::default());
    let mut spec = create_spec("go quiet");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::EngineDied(d) if d.detail.contains("no output for"))),
        "got {events:#?}"
    );
}

#[tokio::test]
async fn an_absent_transcript_leaves_the_node_at_the_lifecycle_floor() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "floored", "transcript": "tails/never.jsonl"})),
        native_update(
            json!({"key": "n1", "update": {"task_id": "n1", "phase": "updated", "status": "running"}}),
        ),
        native_close(json!({"key": "n1", "status": "completed"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("no file"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The floor stands - started, task.update, finished - and the
    // absent file fails nothing.
    assert_eq!(started(&events, "a2").name.as_deref(), Some("floored"));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::TaskUpdate(u) if u.agent_id == "a2")),
        "got {events:#?}"
    );
    assert_eq!(finished(&events, "a2").status, AgentStatus::Completed);
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::AgentText(t) if t.agent_id == "a2"
        ) || matches!(e, Event::AgentInput(i) if i.agent_id == "a2")),
        "no transcript events for the node: {events:#?}"
    );
    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);
}

#[tokio::test]
async fn native_nodes_bypass_every_spawn_cap() {
    let mut spec = create_spec("capped");
    spec.caps = caps(|c| {
        c.max_depth = 1;
        c.max_live_agents = 1;
        c.max_total_spawns = 0;
    });
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1"})),
        native_open(json!({"key": "n2", "parent": "n1"})),
        sleep_line(1500),
        native_close(json!({"key": "n2", "status": "completed"})),
        native_close(json!({"key": "n1", "status": "completed"})),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_started(&rig, &sid, "a3").await;
    // The session sits at every cap, yet both nodes opened; the nested
    // one sits past max_depth.
    assert_eq!(started(&events, "a2").depth, 1);
    assert_eq!(started(&events, "a3").depth, 2);

    // The caps still bind ctx spawns: the root alone fills the live
    // slots, the open nodes counting for nothing.
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("one ctx child"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::LiveAgentsExceeded { max: 1 }),
        "got {err:?}"
    );

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::CapExceeded)),
        "no cap attaches to a native node"
    );
}

#[tokio::test]
async fn native_nodes_consume_no_live_agent_slot() {
    let mut spec = create_spec("busy");
    spec.caps = caps(|c| c.max_live_agents = 2);
    let rig = rig(&[
        lines(&[
            native_open(json!({"key": "n1"})),
            sleep_line(2000),
            EXIT_OK.to_owned(),
        ]),
        long_turn(),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_started(&rig, &sid, "a2").await;

    // With the open node counted, the second live slot would be gone.
    let id = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("ctx child"))
        .await
        .unwrap();
    assert_eq!(id, "a3");
}

#[tokio::test]
async fn completion_orphans_a_native_node_left_open() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "background"})),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("finish over it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The open node never held completion; it closed orphaned with the
    // turn's process.
    assert_eq!(finished(&events, "a2").status, AgentStatus::Orphaned);
    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);
    // The meta projection trails the event log; wait for the status
    // and state to land before asserting on them.
    wait_until(&rig.store, &sid, |_| {
        let meta = rig.store.read_meta(&sid).unwrap();
        meta.state == SessionState::Completed
            && meta.agents.get("a2").is_some_and(|a| a.status.is_some())
    })
    .await;
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Orphaned));
    assert_eq!(meta.state, SessionState::Completed);
}

#[tokio::test]
async fn exhausted_result_retries_orphan_open_native_nodes() {
    let mut spec = create_spec("hopeless");
    spec.result_schema = Some(json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false,
    }));
    spec.caps = caps(|c| c.max_result_retries = 1);
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "background"})),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])]);
    let (sid, socket, token) = rig.start(spec).await;
    wait_started(&rig, &sid, "a2").await;

    // The single invalid submit spends the whole retry budget.
    let response = call(
        socket,
        request("result", &token, json!({"payload": {"nope": 1}})),
    )
    .await;
    assert_eq!(response["ok"], Value::Bool(false), "got {response}");
    assert_eq!(response["error"]["code"], "invalid", "got {response}");

    // Failing the root mid-turn closes the node it opened as orphaned.
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert_eq!(finished(&events, "a2").status, AgentStatus::Orphaned);
    let root = finished(&events, "a1");
    assert_eq!(root.status, AgentStatus::Failed);
    assert_eq!(root.message.as_deref(), Some("result retries exhausted"));
    // The meta projection trails the event log; wait for the status to
    // land before asserting on it.
    wait_until(&rig.store, &sid, |_| {
        rig.store
            .read_meta(&sid)
            .unwrap()
            .agents
            .get("a2")
            .is_some_and(|a| a.status.is_some())
    })
    .await;
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Orphaned));
}

#[tokio::test]
async fn an_interrupt_orphans_the_open_node_without_transcript_backfill() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "cut short", "transcript": "tails/n1.jsonl"})),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("interrupt me"))
        .await
        .unwrap();
    wait_started(&rig, &sid, "a2").await;

    // A transcript line with no trailing newline: a live poll never
    // consumes it, so it is deterministically unread when the interrupt
    // cuts the turn.
    let dir = rig
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("tails");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("n1.jsonl"), "{\"text\":\"unread\"}").unwrap();

    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::TurnInterrupted(t) if t.agent_id == "a1"))
    })
    .await;
    // The node closed orphaned with its process; the interrupted agent
    // stays live on its turn.interrupted.
    assert_eq!(finished(&events, "a2").status, AgentStatus::Orphaned);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1")),
        "the interrupted agent stays live: {events:#?}"
    );
    // The unread line dies with the node: an orphan close backfills no
    // transcript.
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::AgentText(t) if t.agent_id == "a2"
        ) || matches!(e, Event::AgentInput(i) if i.agent_id == "a2")),
        "got {events:#?}"
    );
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed)),
        "the session survives the interrupt"
    );
}

#[tokio::test]
async fn a_crash_orphans_the_open_node_and_the_resume_opens_a_fresh_one() {
    let mut spec = create_spec("crashy");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 1 }),
        ..Policies::default()
    });
    let rig = rig(&[
        lines(&[
            native_open(json!({"key": "n1", "name": "first run"})),
            "#exit 1".to_owned(),
        ]),
        lines(&[
            native_open(json!({"key": "n1", "name": "second run"})),
            native_update(json!({"key": "n1", "update": {"task_id": "t1", "phase": "updated"}})),
            native_close(json!({"key": "n1", "status": "completed"})),
            final_line("done"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The crash closed the node orphaned, and the death resumed.
    assert_eq!(finished(&events, "a2").status, AgentStatus::Orphaned);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::EngineDied(a) if a.agent_id == "a1")),
        "the crash surfaced as an engine death: {events:#?}"
    );
    // The resume's traffic for the same engine-side key opens a fresh
    // node with its own lifecycle; nothing re-attaches to the orphan.
    let fresh = started(&events, "a3");
    assert_eq!(fresh.source, AgentSource::Native);
    assert_eq!(fresh.parent_id.as_deref(), Some("a1"));
    assert_eq!(fresh.name.as_deref(), Some("second run"));
    assert_eq!(finished(&events, "a3").status, AgentStatus::Completed);
    let update = events
        .iter()
        .find_map(|e| match e {
            Event::TaskUpdate(u) if u.task_id == "t1" => Some(u),
            _ => None,
        })
        .unwrap();
    assert_eq!(update.agent_id, "a3", "the update rides the fresh node");
    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);

    // The orphaned node is terminal: exactly one finish, and no later
    // event attributes to its id.
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let closes: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.r#type == "agent.finished" && f.data["agent_id"] == "a2")
        .map(|(at, _)| at)
        .collect();
    let [orphan_at] = closes[..] else {
        panic!("expected one close for a2, got {closes:?}");
    };
    assert!(
        frames[orphan_at + 1..]
            .iter()
            .all(|f| f.data["agent_id"] != "a2"),
        "no event follows the orphaned node's close"
    );
    // The meta projection trails the event log; wait for the statuses
    // to land before asserting on them.
    wait_until(&rig.store, &sid, |_| {
        let meta = rig.store.read_meta(&sid).unwrap();
        ["a2", "a3"]
            .into_iter()
            .all(|id| meta.agents.get(id).is_some_and(|a| a.status.is_some()))
    })
    .await;
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Orphaned));
    assert_eq!(meta.agents["a3"].status, Some(AgentStatus::Completed));
}

#[tokio::test]
async fn adoption_orphans_surviving_open_native_nodes() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let row = |parent: Option<&str>, depth: u32, native: Option<NativeMeta>| AgentMeta {
        parent_id: parent.map(str::to_owned),
        engine: "fake".to_owned(),
        model: String::new(),
        effort: None,
        definition: None,
        tools: None,
        max_turns: None,
        system_prompt_extra: None,
        depth,
        status: None,
        handoff_triggered: false,
        stop_cause: None,
        engine_sessions: BTreeMap::new(),
        engine_marks: BTreeMap::new(),
        turns_used: 0,
        spent_usd: 0.0,
        native,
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
        config: create_spec("recover"),
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([
            ("a1".to_owned(), row(None, 0, None)),
            (
                "a2".to_owned(),
                row(
                    Some("a1"),
                    1,
                    Some(NativeMeta {
                        name: Some("bg-task".to_owned()),
                        phase_index: None,
                        phase_title: None,
                    }),
                ),
            ),
        ]),
        pins: BTreeMap::new(),
        kit: None,
    };
    store
        .create_session("s-nat", &meta, &BTreeMap::new())
        .unwrap();

    let engine = common_fake::ScriptEngine::new(&[]);
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::new()),
        ManagerConfig::default(),
    );
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);
    manager.adopt_session("s-nat").await.unwrap();

    let events = wait_until(&store, "s-nat", |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a2" && f.status == AgentStatus::Orphaned)
        })
    })
    .await;
    assert_eq!(finished(&events, "a2").message, None);
    // The meta projection trails the event log; wait for the status to
    // land before asserting on it.
    wait_until(&store, "s-nat", |_| {
        store.read_meta("s-nat").unwrap().agents["a2"]
            .status
            .is_some()
    })
    .await;
    let meta = store.read_meta("s-nat").unwrap();
    assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Orphaned));
    assert!(meta.agents["a2"].native.is_some(), "the row stays native");
    assert_eq!(
        meta.agents["a1"].status, None,
        "the live agent is untouched"
    );
    let agents = manager.list_agents("s-nat").await.unwrap();
    let node = agents.iter().find(|a| a.id == "a2").unwrap();
    assert_eq!(node.state, "orphaned");
}

#[tokio::test]
async fn wire_requests_naming_a_native_node_fail_invalid() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1"})),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("hands off"))
        .await
        .unwrap();
    wait_started(&rig, &sid, "a2").await;

    let err = rig
        .manager
        .send(&sid, Some("a2"), "hello", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
    assert!(err.to_string().contains("observe-only"), "got {err}");
    let err = rig
        .manager
        .run(
            &sid,
            Some("a2"),
            vec!["hello".to_owned()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
    let err = rig.manager.interrupt(&sid, Some("a2")).await.unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );

    // An agent-omitted interrupt is untouched by the node's presence,
    // and cutting the reporting turn orphans the open node.
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a2" && f.status == AgentStatus::Orphaned)
        })
    })
    .await;
}

#[tokio::test]
async fn helper_ops_against_a_native_node_fail_observe_only() {
    let rig = rig(&[
        lines(&[
            native_open(json!({"key": "n1"})),
            sleep_line(5000),
            EXIT_OK.to_owned(),
        ]),
        long_turn(),
    ]);
    let (sid, socket, token) = rig.start(create_spec("hands off")).await;
    wait_started(&rig, &sid, "a2").await;
    // A ctx child, so the multi-id wait below carries one valid id.
    let child = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("ctx child"))
        .await
        .unwrap();
    assert_eq!(child, "a3");

    let expect_observe_only = |response: &Value| {
        assert_eq!(response["ok"], Value::Bool(false), "got {response}");
        assert_eq!(response["error"]["code"], "invalid", "got {response}");
        assert_eq!(
            response["error"]["message"], "agent a2 is an observe-only native node",
            "got {response}"
        );
    };

    let response = call(
        socket.clone(),
        request("send", &token, json!({"agent": "a2", "text": "hi"})),
    )
    .await;
    expect_observe_only(&response);
    let response = call(
        socket.clone(),
        request("stop", &token, json!({"agent": "a2"})),
    )
    .await;
    expect_observe_only(&response);
    let response = call(
        socket.clone(),
        request("wait", &token, json!({"ids": ["a2"], "timeout_s": 1})),
    )
    .await;
    expect_observe_only(&response);
    // A native id anywhere in a multi-id wait fails the same way.
    let response = call(
        socket,
        request("wait", &token, json!({"ids": ["a3", "a2"], "timeout_s": 1})),
    )
    .await;
    expect_observe_only(&response);
}

// Codex-opened child nodes: the real app-server drive replayed through
// the fake CLI, proving the engine-agnostic native machinery covers
// codex's collaboration children end to end.

/// A rig whose watched turns run the real codex app-server drive over
/// the given scripts.
fn app_rig(scripts: &[String]) -> Rig {
    rig_with(
        ScriptEngine::app_server(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

/// The contents of a captured codex app-server stream, replayed as a
/// fake engine script.
fn codex_fixture(name: &str) -> String {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/codex")
            .join(name),
    )
    .unwrap()
}

#[tokio::test]
async fn a_codex_child_thread_maps_to_a_native_node_end_to_end() {
    let rig = app_rig(&[codex_fixture("native-child.jsonl")]);
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("collab")))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let node = started(&events, "a2");
    assert_eq!(node.source, AgentSource::Native);
    assert_eq!(node.parent_id.as_deref(), Some("a1"));
    assert_eq!(node.depth, 1);
    assert_eq!(
        node.name.as_deref(),
        Some("Reply with the single word: pong")
    );
    assert_eq!(node.model.as_deref(), Some("gpt-5.4-mini"));

    let done = finished(&events, "a2");
    assert_eq!(done.status, AgentStatus::Completed);
    assert_eq!(done.message.as_deref(), Some("pong"));
    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);

    // The child's spend rides node-attributed task updates, visible but
    // outside the session's usage accounting.
    assert!(
        events.iter().any(|e| matches!(e, Event::TaskUpdate(u)
            if u.agent_id == "a2"
                && u.usage == Some(TaskUsage { tokens: 10719, tool_uses: 0, duration_ms: 0 }))),
        "no node-attributed spend update: {events:#?}"
    );

    // The occupancy gauge keys the main thread's tokenUsage alone.
    let tokens: Vec<u64> = events
        .iter()
        .filter_map(|e| match e {
            Event::ContextUsage(u) if u.agent_id == "a1" => Some(u.tokens),
            _ => None,
        })
        .collect();
    assert!(!tokens.is_empty(), "the runtime window feeds the gauge");
    assert!(
        !tokens.contains(&10719),
        "a child snapshot reached the gauge: {tokens:?}"
    );
}

#[tokio::test]
async fn a_codex_child_open_at_parent_turn_end_orphans() {
    // The fixture holds 24 lines up through the parent's turn/completed
    // while the child is still live; holding the stream open past the
    // turn ceiling completes the turn with the parent's answer and
    // orphans the still-running child.
    let prefix: String = codex_fixture("native-child-orphan.jsonl")
        .lines()
        .take(24)
        .collect::<Vec<_>>()
        .join("\n");
    let rig = app_rig(&[format!("{prefix}\n{}\n", sleep_line(30_000))]);
    let mut spec = create_spec("spawn and bail");
    spec.policies = Some(ctx::wire::Policies {
        turn_max_s: 1,
        ..ctx::wire::Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let node = started(&events, "a2");
    assert_eq!(node.source, AgentSource::Native);
    assert_eq!(
        node.name.as_deref(),
        Some("Reply with the single word: done.")
    );
    assert_eq!(
        finished(&events, "a2").status,
        AgentStatus::Orphaned,
        "a child still open when the turn ceiling ends the wait closes orphaned"
    );
    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);
}

#[tokio::test]
async fn driving_a_codex_opened_child_node_fails_observe_only() {
    let rig = app_rig(&[lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call_1","tool":"spawnAgent","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-1"],"prompt":"Reply with the single word: pong","model":"gpt-5.4-mini","reasoningEffort":"low","agentsStates":{"ch-1":{"status":"pendingInit","message":null}}},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        sleep_line(5000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("hands off"))
        .await
        .unwrap();
    wait_started(&rig, &sid, "a2").await;

    let err = rig
        .manager
        .send(&sid, Some("a2"), "hello", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
    let err = rig
        .manager
        .run(
            &sid,
            Some("a2"),
            vec!["hello".to_owned()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
    let err = rig.manager.interrupt(&sid, Some("a2")).await.unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );

    // Cutting the reporting turn orphans the open node.
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a2" && f.status == AgentStatus::Orphaned)
        })
    })
    .await;
}

#[tokio::test]
async fn a_re_driven_codex_child_reopens_a_fresh_node() {
    let rig = app_rig(&[codex_fixture("native-child-multiturn.jsonl")]);
    let sid = rig
        .manager
        .create_session(create_spec("re-drive"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let first = started(&events, "a2");
    assert_eq!(first.source, AgentSource::Native);
    assert_eq!(first.parent_id.as_deref(), Some("a1"));
    assert_eq!(
        first.name.as_deref(),
        Some("reply with the single word red")
    );
    assert_eq!(first.model.as_deref(), Some("gpt-5.4-mini"));
    let first_done = finished(&events, "a2");
    assert_eq!(first_done.status, AgentStatus::Completed);
    assert_eq!(first_done.message.as_deref(), Some("red"));

    // The re-driven turn opens a fresh node under a fresh agent id;
    // the first node's id never comes back.
    let second = started(&events, "a3");
    assert_eq!(second.source, AgentSource::Native);
    assert_eq!(second.parent_id.as_deref(), Some("a1"));
    assert_eq!(second.name, None);
    assert_eq!(second.model, None);
    let second_done = finished(&events, "a3");
    assert_eq!(second_done.status, AgentStatus::Completed);
    assert_eq!(second_done.message.as_deref(), Some("blue"));

    let closed = events
        .iter()
        .position(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
        .unwrap();
    let reopened = events
        .iter()
        .position(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a3"))
        .unwrap();
    assert!(closed < reopened, "the fresh node opens after the close");
    assert!(
        !events[closed + 1..]
            .iter()
            .any(|e| e.to_data().unwrap().to_string().contains("\"a2\"")),
        "no event references the closed node's id after its finish"
    );

    // The second turn's spend attributes to the fresh node.
    assert!(
        events.iter().any(|e| matches!(e, Event::TaskUpdate(u)
            if u.agent_id == "a3"
                && u.usage == Some(TaskUsage { tokens: 21411, tool_uses: 0, duration_ms: 0 }))),
        "no node-attributed spend update for the re-driven turn: {events:#?}"
    );

    assert_eq!(finished(&events, "a1").status, AgentStatus::Completed);
}

#[tokio::test]
async fn a_native_nodes_question_attributes_to_the_node_and_answers_route_back() {
    let rig = rig(&[lines(&[
        native_open(json!({"key": "n1", "name": "child", "turn_live": true})),
        json!({"ask": {"id": "nq-n1", "prompt": "Continue?", "options": ["Yes"], "node": "n1"}})
            .to_string(),
        sleep_line(4_000),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();

    // The node's question attributes to the node's agent id, never the
    // reporting root.
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    let asked = events
        .iter()
        .find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q),
            _ => None,
        })
        .unwrap();
    assert_eq!(asked.agent_id, "a2", "the child's node carries the ask");
    assert_eq!(asked.question_id, "nq-n1");

    // Answering it is protocol plumbing through the reporting turn's
    // parser, not a ctx surface driving the observe-only node.
    rig.harness
        .answer_question("nq-n1", json!({"Continue?": {"selected": ["Yes"]}}))
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while rig.engine.question_resolutions().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the answer never reached the parser"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        rig.engine.question_resolutions()[0].starts_with("nq-n1="),
        "got {:?}",
        rig.engine.question_resolutions()
    );
    wait_state(&rig.store, &sid, SessionState::Completed).await;
}

#[tokio::test]
async fn codex_child_failure_cause_survives_adoption() {
    use ctx::wire::StopCause;
    for (status, cause) in [
        ("unexpected", StopCause::Unknown),
        ("interrupted", StopCause::Interrupted),
    ] {
        let rig = tokio::task::spawn_blocking(move || {
            let fixture = codex_fixture("native-child.jsonl");
            let (prefix, turns) = fixture.split_once(r#""method":"turn/completed""#).unwrap();
            let turns = turns.replacen(
                r#""status":"completed""#,
                &format!(r#""status":"{status}""#),
                1,
            );
            app_rig(&[format!(r#"{prefix}"method":"turn/completed"{turns}"#)])
        })
        .await
        .unwrap();
        let sid = rig
            .manager
            .create_session(create_spec("collab"))
            .await
            .unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
        let child = finished(&events, "a2");
        assert_eq!(
            (child.status, child.stop_cause),
            (AgentStatus::Failed, Some(cause))
        );
        assert_eq!(
            finished(&events, "a1").stop_cause,
            Some(StopCause::Completed)
        );
        drop(rig.manager);
        drop(rig.harness);
        let manager = SessionManager::new(
            rig.store.clone(),
            Arc::new(EventHub::default()),
            Arc::new(LocalProcessRunner::new()),
            ManagerConfig::default(),
        );
        manager.register_engine(rig.engine);
        manager.adopt_session(&sid).await.unwrap();
        tokio::task::spawn_blocking(move || {
            let meta = rig.store.read_meta(&sid).unwrap();
            assert_eq!(meta.agents["a2"].stop_cause, Some(cause));
            assert_eq!(meta.stop_cause, Some(StopCause::Completed));
        })
        .await
        .unwrap();
    }
}
