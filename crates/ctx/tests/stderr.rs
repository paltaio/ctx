//! The stderr seam through the session layer: every stderr line reaches
//! the raw turn log, parsers overriding the default stderr feed
//! normalize meaningful lines into events, and a codex lost-thread
//! failure on a resume clears the stored engine session so the next
//! attempt starts a fresh conversation.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, rig, wait_state, wait_until,
};

/// The codex lost-thread failure as it rides stderr: exit 1 follows,
/// with no terminal event on stdout.
const LOST_STDERR: &str = "#stderr Error: thread/resume: thread/resume failed: no rollout found \
                           for thread id th-1 (code -32600)";

fn codex_rig(scripts: &[String]) -> Rig {
    common_fake::rig_with(
        ScriptEngine::codex_parsed(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

// Codex-shaped stream lines for the codex-parsed engine.

fn thread_line(id: &str) -> String {
    format!(r#"{{"type":"thread.started","thread_id":"{id}"}}"#)
}

fn message_line(text: &str) -> String {
    format!(
        r#"{{"type":"item.completed","item":{{"id":"m1","type":"agent_message","text":"{text}"}}}}"#
    )
}

const TURN_COMPLETED: &str =
    r#"{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}"#;

fn completed_turn(thread: &str, text: &str) -> String {
    lines(&[
        thread_line(thread),
        message_line(text),
        TURN_COMPLETED.to_owned(),
    ])
}

/// The verbatim raw log of one turn.
fn raw_log(rig: &Rig, sid: &str, turn: &str) -> String {
    std::fs::read_to_string(
        rig.state_dir()
            .join("sessions")
            .join(sid)
            .join("raw")
            .join(turn),
    )
    .unwrap()
}

fn logs(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) => Some(l.message.clone()),
            _ => None,
        })
        .collect()
}

fn died(events: &[Event]) -> Vec<(u32, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(d) => Some((d.attempt, d.detail.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn stderr_lines_reach_the_raw_log_and_the_default_feed_stays_silent() {
    let rig = rig(&[lines(&[
        "#stderr oops from the engine",
        &final_line("done"),
        EXIT_OK,
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(
        raw.contains("oops from the engine"),
        "stderr must be in the raw log, got:\n{raw}"
    );
    assert!(raw.contains(r#"{"final":"done"}"#), "stdout stays recorded");
    // The fake parser keeps the default no-op stderr feed, so the line
    // yields no event.
    assert!(
        !logs(&events).iter().any(|m| m.contains("oops")),
        "the default stderr feed must yield no events"
    );
}

#[tokio::test]
async fn an_overriding_parser_normalizes_stderr_into_events() {
    let rig = codex_rig(&[lines(&[
        thread_line("th-1"),
        "#stderr Reading prompt from stdin...".to_owned(),
        "#stderr something went sideways".to_owned(),
        message_line("done"),
        TURN_COMPLETED.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let logs = logs(&events);
    assert!(
        logs.iter()
            .any(|m| m == "codex stderr: something went sideways"),
        "meaningful stderr must surface as a log event, got {logs:?}"
    );
    assert!(
        !logs.iter().any(|m| m.contains("Reading prompt")),
        "benign stderr stays suppressed, got {logs:?}"
    );
    // Both lines are forensically recorded whatever normalization drops.
    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(raw.contains("Reading prompt from stdin..."));
    assert!(raw.contains("something went sideways"));
}

/// Waits until the session has completed `n` times.
async fn wait_completions(rig: &Rig, sid: &str, n: usize) -> Vec<Event> {
    wait_until(&rig.store, sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            >= n
    })
    .await
}

#[tokio::test]
async fn a_lost_thread_on_a_resume_clears_the_session_and_retries_fresh() {
    // Turn 1 completes on thread th-1; turn 2 resumes it and dies with
    // the lost-thread stderr line and exit 1 (no terminal event); turn 3
    // is the engine-death resume, which must start a fresh conversation.
    let rig = codex_rig(&[
        completed_turn("th-1", "first"),
        lines(&[LOST_STDERR, "#exit 1"]),
        completed_turn("th-2", "second"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "pick it back up", None, true)
        .await
        .unwrap();
    let events = wait_completions(&rig, &sid, 2).await;

    // The resume carried the stored thread; the retry after the lost
    // signal did not.
    let sessions: Vec<Option<String>> = rig
        .engine
        .specs()
        .into_iter()
        .map(|s| s.engine_session)
        .collect();
    assert_eq!(
        sessions,
        vec![None, Some("th-1".to_owned()), None],
        "the retry must start a fresh conversation"
    );

    // The death counted once, against the normal budget.
    assert_eq!(
        died(&events),
        vec![(1, "engine process exited with failure".to_owned())]
    );
    // The discontinuity is logged.
    assert!(
        logs(&events)
            .iter()
            .any(|m| m.contains("engine session th-1 no longer exists engine-side")),
        "the discontinuity must be logged, got {:?}",
        logs(&events)
    );
    // The fresh conversation's id is the stored reference now.
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine_session.as_deref(), Some("th-2"));
    // The failure line is forensically recorded.
    assert!(raw_log(&rig, &sid, "t0002-a1").contains("no rollout found"));
}

#[tokio::test]
async fn a_lost_thread_reported_on_stdout_with_a_clean_exit_also_clears() {
    // The engine-reported form: `turn.failed` on stdout naming the lost
    // thread, exit 0.
    let rig = codex_rig(&[
        completed_turn("th-1", "first"),
        lines(&[
            r#"{"type":"turn.failed","error":{"message":"no rollout found for thread id th-1 (code -32600)"}}"#,
        ]),
        completed_turn("th-2", "second"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "pick it back up", None, true)
        .await
        .unwrap();
    let events = wait_completions(&rig, &sid, 2).await;

    let sessions: Vec<Option<String>> = rig
        .engine
        .specs()
        .into_iter()
        .map(|s| s.engine_session)
        .collect();
    assert_eq!(sessions, vec![None, Some("th-1".to_owned()), None]);
    assert_eq!(
        died(&events),
        vec![(1, "engine reported a failed turn".to_owned())]
    );
    assert!(
        logs(&events)
            .iter()
            .any(|m| m.contains("engine session th-1 no longer exists engine-side"))
    );
}

#[tokio::test]
async fn a_lost_signal_on_a_first_turn_changes_nothing() {
    // A first turn has no engine session to lose; the lost signal is
    // ignored and the death is handled as any other.
    let rig = codex_rig(&[
        lines(&[LOST_STDERR, "#exit 1"]),
        completed_turn("th-1", "done"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    assert_eq!(
        died(&events),
        vec![(1, "engine process exited with failure".to_owned())]
    );
    assert!(
        !logs(&events)
            .iter()
            .any(|m| m.contains("no longer exists engine-side")),
        "no discontinuity may be logged for a first turn"
    );
}
