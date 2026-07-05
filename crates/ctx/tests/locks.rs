//! The advisory lock observer against the fake engine: conflict
//! detection over canonical paths, both-side warning injections at turn
//! boundaries, and the cases that must stay silent.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::wire::{Event, LockConflict, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, create_spec, final_line, lines, rig, sleep_line, spawn_spec, wait_state, wait_until,
};

/// A scripted tool.started event carrying a file path argument.
fn tool_line(tool: &str, call: &str, path: &str) -> String {
    format!(
        r#"{{"emit":{{"type":"tool.started","data":{{"agent_id":"engine","call_id":"{call}","tool":"{tool}","args":{{"file_path":"{path}"}}}}}}}}"#
    )
}

fn conflicts(events: &[Event]) -> Vec<LockConflict> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::LockConflict(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_second_agents_write_conflicts_and_warns_both_sides() {
    let rig = rig(&[
        // Root turn 1: writes early (relative spelling), keeps running
        // while the child writes the same canonical path.
        lines(&[
            sleep_line(100),
            tool_line("write", "t1", "notes/../shared.txt"),
            sleep_line(1200),
            final_line("root phase one"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 1: writes the absolute spelling, then ends.
        lines(&[
            sleep_line(500),
            tool_line("edit", "t2", "/workspace/shared.txt"),
            final_line("child wrote"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 2: the injected warning.
        lines(&[final_line("child acknowledged"), EXIT_OK.to_owned()]),
        // Root turn 2: the injected warning (batched with the child
        // summary).
        lines(&[final_line("root done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("share a file"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("also touch shared.txt"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        conflicts(&events),
        vec![LockConflict {
            agent_id: "a2".to_owned(),
            path: "/workspace/shared.txt".to_owned(),
            holder_agent: "a1".to_owned(),
        }],
        "one conflict, keyed by the canonical path"
    );

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4);
    let child_warning = &specs[2].prompt;
    assert!(
        child_warning.contains("/workspace/shared.txt") && child_warning.contains("agent a1"),
        "the writer's warning names the path and the holder: {child_warning}"
    );
    let root_warning = &specs[3].prompt;
    assert!(
        root_warning.contains("/workspace/shared.txt") && root_warning.contains("agent a2"),
        "the holder's warning names the path and the writer: {root_warning}"
    );
}

#[tokio::test]
async fn the_conflicting_writer_becomes_the_last_writer() {
    let rig = rig(&[
        // Root turn 1: writes, then writes again after the child's write
        // has landed.
        lines(&[
            sleep_line(100),
            tool_line("write", "t1", "contested.txt"),
            sleep_line(900),
            tool_line("write", "t2", "contested.txt"),
            final_line("root"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 1: writes between the root's two writes.
        lines(&[
            sleep_line(400),
            tool_line("write", "t3", "contested.txt"),
            final_line("child"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 2: the first warning; long enough that the child is
        // still live when the root writes again.
        lines(&[
            sleep_line(1500),
            final_line("child ack"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the root's warnings.
        lines(&[final_line("root ack"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("contest a file"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("contest it too"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let seen: Vec<(String, String)> = conflicts(&events)
        .into_iter()
        .map(|c| {
            assert_eq!(c.path, "/workspace/contested.txt");
            (c.agent_id, c.holder_agent)
        })
        .collect();
    assert_eq!(
        seen,
        vec![
            ("a2".to_owned(), "a1".to_owned()),
            ("a1".to_owned(), "a2".to_owned()),
        ],
        "after the first conflict the child holds the path"
    );
}

#[tokio::test]
async fn a_rewrite_by_the_same_agent_does_not_conflict() {
    let rig = rig(&[lines(&[
        tool_line("write", "t1", "own.txt"),
        tool_line("edit", "t2", "own.txt"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("rework a file"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(conflicts(&events).is_empty());
    assert_eq!(rig.engine.specs().len(), 1, "no warning turns ran");
}

#[tokio::test]
async fn a_dead_holders_paths_do_not_conflict() {
    let rig = rig(&[
        // Root turn 1: writes the path only after the child has finished.
        lines(&[
            sleep_line(700),
            tool_line("write", "t1", "handoff.txt"),
            final_line("root"),
            EXIT_OK.to_owned(),
        ]),
        // Child: writes and completes immediately.
        lines(&[
            tool_line("write", "t2", "handoff.txt"),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the child's completion summary.
        lines(&[final_line("wrapped"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("hand a file off"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("write then finish"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        conflicts(&events).is_empty(),
        "a finished holder never conflicts"
    );
}

#[tokio::test]
async fn read_only_and_bash_tools_do_not_count_as_writes() {
    let rig = rig(&[
        // Root turn 1: touches the path with everything but a write tool.
        lines(&[
            sleep_line(100),
            tool_line("read", "t1", "watched.txt"),
            tool_line("glob", "t2", "watched.txt"),
            r#"{"emit":{"type":"tool.started","data":{"agent_id":"engine","call_id":"t3","tool":"bash","args":{"command":"echo x > watched.txt"}}}}"#.to_owned(),
            sleep_line(800),
            final_line("root"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 1: genuinely writes the same path.
        lines(&[
            sleep_line(400),
            tool_line("write", "t4", "watched.txt"),
            final_line("child"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the child's completion summary.
        lines(&[final_line("wrapped"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("observe a file"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("write it"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        conflicts(&events).is_empty(),
        "reads and bash never take the lock"
    );
}
