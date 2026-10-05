//! The ask mode's `native_tool` approvals against fake-engine sessions:
//! the held mode on the turn spec and the settings file, the harness op
//! as the permission hook drives it over a raw socket, the approval
//! window, its lapse and stale answers, the cancel on a dropped hook
//! connection, the stall-timer hold, and the refusals outside the mode.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

use ctx::harness::{AnswerError, HarnessConfig};
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{
    ApprovalPolicy, ApprovalRequested, ApprovalTimeout, EngineDeathPolicy, Event, Policies,
    RateLimitAction, RateLimitPolicy, SessionState,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;
use common_fake::{
    BLOCK_UNIT, EXIT_FAILED, EXIT_OK, Rig, ScriptEngine, create_spec, decode, final_line, lines,
    long_turn, rate_limit_line, session_line, sleep_line, unix_now, wait_root_row, wait_state,
    wait_until,
};
use common_helper::{call, request};

/// A rig whose `fake` engine runs under the ask mode.
fn ask_rig(scripts: &[String], stall_timeout: Duration) -> Rig {
    common_fake::rig_with(
        ScriptEngine::new(scripts),
        ManagerConfig {
            ask_engines: BTreeSet::from(["fake".to_owned()]),
            stall_timeout,
            ..ManagerConfig::default()
        },
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    )
}

/// The same rig with the engine in its default mode.
fn default_rig(scripts: &[String]) -> Rig {
    common_fake::rig_with(
        ScriptEngine::new(scripts),
        ManagerConfig::default(),
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    )
}

fn approval_window(block_s: u64, on_timeout: ApprovalTimeout) -> Policies {
    Policies {
        approval: Some(ApprovalPolicy {
            block_s,
            on_timeout,
            ..ApprovalPolicy::default()
        }),
        ..Policies::default()
    }
}

fn hook_args() -> Value {
    json!({
        "tool": "bash",
        "command": "rm -rf /workspace/*",
        "cwd": "/workspace",
        "description": "Clear the workspace",
    })
}

/// Opens a hook connection and sends its `native_tool` request; the
/// connection stays open until the returned stream is read or dropped.
async fn raise(socket: &Path, token: &str) -> UnixStream {
    let mut stream = UnixStream::connect(socket).await.unwrap();
    stream
        .write_all(format!("{}\n", request("native_tool", token, hook_args())).as_bytes())
        .await
        .unwrap();
    stream
}

async fn response(mut stream: UnixStream) -> Value {
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await.unwrap();
    serde_json::from_str(buf.trim_end()).unwrap()
}

fn approvals(events: &[Event]) -> Vec<ApprovalRequested> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ApprovalRequested(a) => Some(a.clone()),
            _ => None,
        })
        .collect()
}

/// Waits for the `n`th `approval.requested` and returns its id.
async fn nth_approval(rig: &Rig, sid: &str, n: usize) -> ApprovalRequested {
    let events = wait_until(&rig.store, sid, |e| approvals(e).len() >= n).await;
    approvals(&events).swap_remove(n - 1)
}

fn last_state(events: &[Event]) -> Option<SessionState> {
    events.iter().rev().find_map(|e| match e {
        Event::SessionState(s) => Some(s.state),
        _ => None,
    })
}

async fn wait_last_state(rig: &Rig, sid: &str, state: SessionState) {
    wait_until(&rig.store, sid, |e| last_state(e) == Some(state)).await;
}

#[tokio::test]
async fn an_ask_mode_turn_runs_native_ask_with_a_hook_past_the_window() {
    let mut spec = create_spec("ask mode");
    spec.policies = Some(approval_window(7, ApprovalTimeout::Deny));
    let rig = ask_rig(
        &[lines(&[final_line("done"), EXIT_OK.to_owned()])],
        Duration::from_mins(5),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let turn = &rig.engine.specs()[0];
    assert!(turn.native_ask);
    assert_eq!(turn.settings.as_deref(), Some("/ctx/sock/settings-a1.json"));
    let content =
        std::fs::read_to_string(rig.store.run_dir(&sid).unwrap().join("settings-a1.json")).unwrap();
    assert_eq!(content, r#"{"permission_hook_timeout_s":37}"#);
}

#[tokio::test]
async fn a_default_mode_turn_carries_neither_native_ask_nor_a_hook() {
    let rig = default_rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("default mode"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let turn = &rig.engine.specs()[0];
    assert!(!turn.native_ask);
    assert_eq!(turn.settings, None);
}

#[tokio::test]
async fn an_allow_answers_the_hook_while_the_session_waits_for_input() {
    let rig = ask_rig(&[long_turn()], Duration::from_mins(5));
    let (sid, socket, token) = rig.start(create_spec("allow")).await;

    let hook = raise(&socket, &token).await;
    let approval = nth_approval(&rig, &sid, 1).await;
    assert_eq!(approval.agent_id, "a1");
    assert_eq!(approval.op, "native_tool");
    assert_eq!(approval.args, hook_args());
    wait_last_state(&rig, &sid, SessionState::WaitingInput).await;

    rig.harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap();
    let answered = response(hook).await;
    assert_eq!(answered["ok"], true, "{answered}");
    assert_eq!(answered["data"], json!({"allow": true}));
    wait_last_state(&rig, &sid, SessionState::Running).await;
}

#[tokio::test]
async fn a_deny_carries_the_operator_reason() {
    let rig = ask_rig(&[long_turn()], Duration::from_mins(5));
    let (sid, socket, token) = rig.start(create_spec("deny")).await;

    let first = raise(&socket, &token).await;
    let second = raise(&socket, &token).await;
    let a = nth_approval(&rig, &sid, 1).await;
    let b = nth_approval(&rig, &sid, 2).await;
    assert_ne!(a.approval_id, b.approval_id, "one approval per ask");

    rig.harness
        .answer_approval(&a.approval_id, false, Some("not today"))
        .unwrap();
    rig.harness
        .answer_approval(&b.approval_id, false, None)
        .unwrap();
    let mut messages = vec![response(first).await, response(second).await]
        .into_iter()
        .map(|r| {
            assert_eq!(r["data"]["allow"], false, "{r}");
            r["data"]["message"].as_str().unwrap().to_owned()
        })
        .collect::<Vec<_>>();
    messages.sort();
    assert_eq!(
        messages,
        [
            "the operator denied this command",
            "the operator denied this command: not today",
        ]
    );
}

#[tokio::test]
async fn a_lapsed_window_denies_and_never_detaches() {
    let mut spec = create_spec("lapse");
    // `on_timeout: wait` governs detached waits, which a native approval
    // never has.
    spec.policies = Some(approval_window(2, ApprovalTimeout::Wait));
    let rig = ask_rig(&[long_turn()], Duration::from_mins(5));
    let (sid, socket, token) = rig.start(spec).await;

    let hook = raise(&socket, &token).await;
    let approval = nth_approval(&rig, &sid, 1).await;
    let lapsed = response(hook).await;
    assert_eq!(
        lapsed["data"],
        json!({"allow": false, "message": "no approval within 2s; the command was not run"})
    );
    wait_last_state(&rig, &sid, SessionState::Running).await;

    let err = rig
        .harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Suspended)),
        "the approval never detaches: {events:#?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.text.contains("approval"))),
        "nothing is injected: {events:#?}"
    );
}

#[tokio::test]
async fn a_dropped_hook_connection_cancels_the_approval_silently() {
    let rig = ask_rig(&[long_turn()], Duration::from_mins(5));
    let (sid, socket, token) = rig.start(create_spec("disconnect")).await;

    let hook = raise(&socket, &token).await;
    let approval = nth_approval(&rig, &sid, 1).await;
    wait_last_state(&rig, &sid, SessionState::WaitingInput).await;
    let before = rig.store.events_after(&sid, 0).unwrap().len();
    drop(hook);
    wait_last_state(&rig, &sid, SessionState::Running).await;

    let err = rig
        .harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        events[before..]
            .iter()
            .all(|e| matches!(e, Event::SessionState(_))),
        "only the state returns to running: {:#?}",
        &events[before..]
    );
}

#[tokio::test]
async fn the_stall_timer_is_suspended_while_a_native_approval_is_pending() {
    let mut spec = create_spec("silent while asking");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..approval_window(1000, ApprovalTimeout::Deny)
    });
    let stall = Duration::from_millis(500);
    let rig = ask_rig(
        &[lines(&[session_line("es-quiet"), sleep_line(30_000)])],
        stall,
    );
    let (sid, socket, token) = rig.start(spec).await;

    let hook = raise(&socket, &token).await;
    let approval = nth_approval(&rig, &sid, 1).await;
    tokio::time::sleep(stall * 3).await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "no stall while the approval is pending: {events:#?}"
    );

    let answered_at = tokio::time::Instant::now();
    rig.harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap();
    assert_eq!(response(hook).await["data"]["allow"], true);
    let events = wait_until(&rig.store, &sid, |e| {
        e.iter().any(|e| matches!(e, Event::EngineDied(_)))
    })
    .await;
    assert!(
        answered_at.elapsed() >= stall.mul_f64(0.9),
        "the stall timer re-arms in full when the approval resolves"
    );
    let died = events
        .iter()
        .find_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.clone()),
            _ => None,
        })
        .unwrap();
    assert!(died.contains("no output for"), "got {died}");
}

#[tokio::test]
async fn native_tool_is_denied_outside_the_ask_mode() {
    let rig = default_rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("default mode")).await;

    let answered = call(socket, request("native_tool", &token, hook_args())).await;
    assert_eq!(answered["ok"], false);
    assert_eq!(answered["error"]["code"], "denied");
    assert_eq!(
        answered["error"]["message"],
        "agent a1 does not route native command asks to approvals"
    );
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(approvals(&events).is_empty());
}

#[tokio::test]
async fn native_tool_is_denied_without_a_running_turn() {
    let mut spec = create_spec("between turns");
    spec.policies = Some(Policies {
        rate_limit: Some(RateLimitPolicy::All(RateLimitAction::Wait)),
        ..Policies::default()
    });
    let rig = ask_rig(
        &[lines(&[
            session_line("es-limited"),
            rate_limit_line(Some(unix_now() + 3600), "limit reached"),
            EXIT_FAILED.to_owned(),
        ])],
        Duration::from_mins(5),
    );
    let (sid, socket, token) = rig.start(spec).await;
    // The retry is recorded once the limited turn has ended.
    wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;

    let answered = call(socket, request("native_tool", &token, hook_args())).await;
    assert_eq!(answered["error"]["code"], "denied", "{answered}");
    assert_eq!(answered["error"]["message"], "agent a1 has no running turn");
}

#[tokio::test]
async fn a_turn_end_cancels_its_native_approvals() {
    let mut spec = create_spec("interrupted while asking");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..approval_window(1000, ApprovalTimeout::Deny)
    });
    let stall = Duration::from_millis(500);
    let rig = ask_rig(
        &[
            lines(&[session_line("es-asking"), sleep_line(30_000)]),
            lines(&[sleep_line(30_000)]),
        ],
        stall,
    );
    let (sid, socket, token) = rig.start(spec).await;

    let hook = raise(&socket, &token).await;
    let approval = nth_approval(&rig, &sid, 1).await;
    let interrupted_at = tokio::time::Instant::now();
    rig.manager.interrupt(&sid, None).await.unwrap();
    // The hook is answered at once, well inside the 20 s window.
    let answered = response(hook).await;
    assert!(
        interrupted_at.elapsed() < Duration::from_secs(5),
        "the window is not waited out"
    );
    assert_eq!(
        answered["data"],
        json!({
            "allow": false,
            "message": "the turn ended before an answer; the command was not run",
        })
    );
    let err = rig
        .harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");

    // The follow-up turn inherits no stall hold: it stalls on schedule.
    rig.manager
        .send(&sid, None, "go on", None, None, None, true, false)
        .await
        .unwrap();
    let sent_at = tokio::time::Instant::now();
    let events = wait_until(&rig.store, &sid, |e| {
        e.iter().any(|e| matches!(e, Event::EngineDied(_)))
    })
    .await;
    assert!(
        sent_at.elapsed() < stall * 6,
        "the follow-up turn stalls on schedule"
    );
    let died = events
        .iter()
        .find_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.clone()),
            _ => None,
        })
        .unwrap();
    assert!(died.contains("no output for"), "got {died}");
}
