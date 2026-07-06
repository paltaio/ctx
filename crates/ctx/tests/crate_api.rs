//! The crate embedding surface driven end to end through the public API:
//! builder assembly over an injected engine and driver, the typed event
//! stream with its backfill, question answering, send-reopen of a
//! completed session, and callback tools served by async closures.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::ExecSpec;
use ctx::engine::fake::FakeEngine;
use ctx::harness::AnswerError;
use ctx::sandbox::SandboxDriver;
use ctx::wire::{Event, SessionState, ToolSpec};
use ctx::{Ctx, CtxError, EventStream, SessionSpec};
use serde_json::{Value, json};

#[path = "common/core.rs"]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/helper.rs"]
mod common_helper;
use common_core::{SLOW_SCRIPT, harness_socket, root_token};
use common_driver::FakeDriver;
use common_helper::{call, request};

fn config(dir: &Path) -> Config {
    Config {
        state_dir: dir.to_owned(),
        ..Config::default()
    }
}

fn spec(prompt: &str) -> SessionSpec {
    SessionSpec {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("fake".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

async fn build_ctx(dir: &Path, driver: &Arc<FakeDriver>) -> Ctx {
    Ctx::builder()
        .config(config(dir))
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap()
}

/// Reads events until one matches, with a deadline.
async fn wait_event<T>(events: &mut EventStream, pick: impl Fn(Event) -> Option<T>) -> T {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let remaining = deadline
            .checked_duration_since(tokio::time::Instant::now())
            .expect("timed out waiting for an event");
        let event = tokio::time::timeout(remaining, events.next())
            .await
            .expect("timed out waiting for an event")
            .expect("the event stream ended");
        if let Some(value) = pick(event) {
            return value;
        }
    }
}

async fn wait_state(events: &mut EventStream, state: SessionState) {
    wait_event(events, |e| match e {
        Event::SessionState(s) if s.state == state => Some(()),
        _ => None,
    })
    .await;
}

#[tokio::test]
async fn the_public_api_drives_a_session_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("do the thing")).await.unwrap();
    let mut events = sess.events();
    wait_event(&mut events, |e| match e {
        Event::AgentStarted(a) if a.agent_id == "a1" => Some(()),
        _ => None,
    })
    .await;

    // The agent side asks a question through its helper protocol while
    // the turn idles; the embedder sees it on the stream and answers.
    let token = root_token(&ctx, sess.id()).await;
    let ask = tokio::spawn(call(
        harness_socket(&ctx, sess.id()),
        request(
            "ask",
            &token,
            json!({"prompt": "Continue?", "options": ["yes", "no"]}),
        ),
    ));
    let question = wait_event(&mut events, |e| match e {
        Event::QuestionAsked(q) => Some(q),
        _ => None,
    })
    .await;
    assert_eq!(question.prompt, "Continue?");
    assert_eq!(question.agent_id, "a1");
    sess.answer(&question.question_id, "yes").await.unwrap();
    let response = ask.await.unwrap();
    assert_eq!(response["ok"], json!(true));
    assert_eq!(response["data"]["answer"], json!("yes"));

    // Answering again is stale, not a mutation.
    let err = sess.answer(&question.question_id, "no").await.unwrap_err();
    assert!(matches!(err, CtxError::Answer(AnswerError::Stale { .. })));

    // The turn ends and the session completes with the final text as its
    // result.
    let result = wait_event(&mut events, |e| match e {
        Event::SessionResult(r) => Some(r),
        _ => None,
    })
    .await;
    assert_eq!(result.text, "done");
    wait_state(&mut events, SessionState::Completed).await;

    // The turn execed in a sandbox the installed provisioner created.
    assert_eq!(driver.created.lock().unwrap().len(), 1);

    // A send reopens the completed session and a fresh turn completes it
    // again, superseding the result.
    sess.send("go again").await.unwrap();
    wait_state(&mut events, SessionState::Running).await;
    let result = wait_event(&mut events, |e| match e {
        Event::SessionResult(r) => Some(r),
        _ => None,
    })
    .await;
    assert_eq!(result.text, "done");
    wait_state(&mut events, SessionState::Completed).await;

    // A fresh stream backfills the whole history from the log: both
    // results arrive again, in order, without waiting on live events.
    let mut replay = sess.events();
    for _ in 0..2 {
        wait_event(&mut replay, |e| match e {
            Event::SessionResult(r) => Some(r),
            _ => None,
        })
        .await;
    }
    assert!(replay.last_seq() > 0);

    // Reattach by seq: a stream from the last delivered seq replays
    // nothing old (the next event would be live).
    let seq = replay.last_seq();
    let reattached = sess.events_after(seq);
    assert_eq!(reattached.last_seq(), seq);
}

#[tokio::test]
async fn an_external_workspace_rides_the_mount_table() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let mut with_workspace = spec("work in my checkout");
    with_workspace.workspace = Some(workspace.path().to_string_lossy().into_owned());
    let sess = ctx.create_session(with_workspace).await.unwrap();
    let mut events = sess.events();
    wait_state(&mut events, SessionState::Completed).await;

    {
        let created = driver.created.lock().unwrap();
        let mount = created[0]
            .mounts
            .iter()
            .find(|m| m.container == "/workspace")
            .unwrap();
        assert_eq!(mount.host, workspace.path());
    }
    assert!(
        !dir.path()
            .join("sessions")
            .join(sess.id())
            .join("workspace")
            .exists()
    );
}

#[tokio::test]
async fn the_store_tail_exposes_a_diverged_reattach_seq() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("diverge")).await.unwrap();
    let mut events = sess.events();
    wait_state(&mut events, SessionState::Completed).await;

    let tail = sess.last_seq().await.unwrap();
    assert!(tail >= events.last_seq());
    assert!(tail > 0);

    // A seq cached before a crash truncated the log's torn final record
    // can exceed the tail once appends reuse the dropped seq numbers. An
    // attach at the stale seq starts there and would skip everything, but
    // the exposed tail reveals the divergence, so the caller can discard
    // its cache and attach lower.
    let cached = tail + 100;
    let stale = sess.events_after(cached);
    assert_eq!(stale.last_seq(), cached);
    assert!(sess.last_seq().await.unwrap() < cached);
}

#[tokio::test]
async fn adopting_a_live_session_leaves_its_running_turn_alone() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("adopt me")).await.unwrap();
    let mut events = sess.events();
    wait_event(&mut events, |e| match e {
        Event::AgentStarted(a) if a.agent_id == "a1" => Some(()),
        _ => None,
    })
    .await;

    // Adopting a session this core already runs only ensures its
    // sockets; the slow turn keeps running and completes.
    ctx.adopt_session(sess.id()).await.unwrap();
    wait_state(&mut events, SessionState::Completed).await;
    let quiesced = driver.execs.lock().unwrap().iter().any(
        |(_, e)| matches!(e, ExecSpec::Sandbox { argv, .. } if argv.first().is_some_and(|a| a == "sh")),
    );
    assert!(!quiesced, "adoption quiesced a live session's sandbox");
}

#[tokio::test]
async fn a_crate_callback_tool_answers_the_helper_invocation() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("use the tool")).await.unwrap();
    sess.register_tool(
        ToolSpec {
            name: "lookup".to_owned(),
            description: "echoes its arguments".to_owned(),
            json_schema: json!({"type": "object"}),
            ask_first: None,
        },
        |args: Value| async move { Ok(json!({ "echo": args })) },
    )
    .await
    .unwrap();

    let token = root_token(&ctx, sess.id()).await;
    let response = call(
        harness_socket(&ctx, sess.id()),
        request("tool", &token, json!({"name": "lookup", "args": {"q": 1}})),
    )
    .await;
    assert_eq!(response["ok"], json!(true), "got {response}");
    assert_eq!(response["data"]["result"]["echo"]["q"], json!(1));
}

#[tokio::test]
async fn kill_drops_crate_registered_tool_handlers() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("kill the tool")).await.unwrap();
    let marker = Arc::new(());
    let held = Arc::clone(&marker);
    sess.register_tool(
        ToolSpec {
            name: "lookup".to_owned(),
            description: "echoes its arguments".to_owned(),
            json_schema: json!({"type": "object"}),
            ask_first: None,
        },
        move |args: Value| {
            let held = Arc::clone(&held);
            async move {
                drop(held);
                Ok(args)
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(Arc::strong_count(&marker), 2, "the handler holds a clone");

    // Kill discards the session's handlers, so the closure's capture is
    // released as soon as the call returns.
    sess.kill().await.unwrap();
    assert_eq!(Arc::strong_count(&marker), 1);
}
