//! The crate embedding surface driven end to end through the public API:
//! builder assembly over an injected engine and driver, the typed event
//! stream with its backfill, question answering, send-reopen of a
//! completed session, and callback tools served by async closures.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::assert_matches;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ctx::config::{Config, DangerousCommands, EngineConfig, EngineSettingsConfig};
use ctx::engine::fake::FakeEngine;
use ctx::engine::{ExecSpec, now_unix_ms};
use ctx::harness::AnswerError;
use ctx::image::cache::{ANTIGRAVITY_PIN, FetchError};
use ctx::sandbox::{SandboxDriver, SandboxId, SandboxInfo};
use ctx::session::{IdleReaper, ReaperConfig, SessionError};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{
    ContextBudget, ContextBudgetPolicy, DenialKind, ErrorCode, Event, Log, SessionState, ToolSpec,
    error_chain,
};
use ctx::{Ctx, CtxError, EventStream, SessionSpec};
use serde_json::{Value, json};

#[path = "common/core.rs"]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;
#[path = "common/release_state.rs"]
#[expect(dead_code, reason = "this binary uses only the stored layout")]
mod common_release_state;
use common_core::{SLOW_SCRIPT, harness_socket, root_token};
use common_driver::FakeDriver;
use common_helper::{call, request};
use common_release_state::{ENGINE_SESSIONS, layout};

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
        effort: None,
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
            json!({"questions": [
                {"id": "go", "prompt": "Continue?", "options": [{"label": "yes"}, {"label": "no"}]},
            ]}),
        ),
    ));
    let question = wait_event(&mut events, |e| match e {
        Event::QuestionAsked(q) => Some(q),
        _ => None,
    })
    .await;
    assert_eq!(question.questions[0].prompt, "Continue?");
    assert_eq!(question.agent_id, "a1");
    sess.answer(&question.question_id, json!({"go": {"selected": ["yes"]}}))
        .await
        .unwrap();
    let response = ask.await.unwrap();
    assert_eq!(response["ok"], json!(true));
    assert_eq!(
        response["data"]["answers"],
        json!({"go": {"selected": ["yes"], "source": "operator"}})
    );

    // Answering again is stale, not a mutation.
    let err = sess
        .answer(&question.question_id, json!({"go": {"selected": ["no"]}}))
        .await
        .unwrap_err();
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

/// Seeds a valid cache entry for an engine version: sidecar plus a fake
/// binary and the named companions, each sized as the record says, so
/// no real fetch runs.
fn seed_engine_cache(state: &Path, engine: &str, version: &str, companions: &[&str]) {
    let dir = state.join("image/bin").join(engine).join(version);
    std::fs::create_dir_all(&dir).unwrap();
    let binary = format!("#!/bin/sh\necho {version}\n");
    std::fs::write(dir.join(engine), &binary).unwrap();
    let companions: Vec<Value> = companions
        .iter()
        .map(|name| {
            let body = format!("#!/bin/sh\necho {name}\n");
            std::fs::write(dir.join(name), &body).unwrap();
            json!({"name": name, "size": body.len(), "checksum": "seeded"})
        })
        .collect();
    let record = json!({
        "version": version,
        "size": binary.len(),
        "checksum": "seeded",
        "companions": companions,
    });
    std::fs::write(dir.join("meta.json"), record.to_string()).unwrap();
}

fn seed_cache_entry(state: &Path, version: &str) {
    seed_engine_cache(state, "claude", version, &[]);
}

/// A spec on the fake engine whose profiles also name claude, so the
/// session records claude's pin and mounts its binary.
fn spec_with_claude_profile(prompt: &str) -> SessionSpec {
    let mut spec = spec(prompt);
    spec.profiles
        .insert("claude".to_owned(), "default".to_owned());
    spec
}

fn engine_bin_mount(created: &ctx::sandbox::SandboxSpec) -> &ctx::sandbox::BindMount {
    created
        .mounts
        .iter()
        .find(|m| m.container == "/ctx/engine-bin/claude")
        .expect("the claude engine-bin mount")
}

#[tokio::test]
async fn a_pinned_engine_binary_rides_the_mount_table_read_only() {
    let dir = tempfile::tempdir().unwrap();
    seed_cache_entry(dir.path(), "9.9.9");
    let mut config = config(dir.path());
    config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("9.9.9".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    let sess = ctx
        .create_session(spec_with_claude_profile("mount the binary"))
        .await
        .unwrap();
    let mut events = sess.events();
    wait_state(&mut events, SessionState::Completed).await;

    {
        let created = driver.created.lock().unwrap();
        let mount = engine_bin_mount(&created[0]);
        assert_eq!(mount.host, dir.path().join("image/bin/claude/9.9.9"));
        assert_eq!(mount.mode, ctx::sandbox::MountMode::ReadOnly);
    }

    // Recreation after the sandbox is gone mounts the same recorded pin.
    ctx.registry().destroy_session(sess.id()).await.unwrap();
    sess.send("go again").await.unwrap();
    wait_state(&mut events, SessionState::Running).await;
    wait_state(&mut events, SessionState::Completed).await;
    {
        let created = driver.created.lock().unwrap();
        assert_eq!(created.len(), 2);
        let mount = engine_bin_mount(&created[1]);
        assert_eq!(mount.host, dir.path().join("image/bin/claude/9.9.9"));
    }
}

#[tokio::test]
async fn a_pin_change_reaches_new_sessions_but_never_existing_ones() {
    let dir = tempfile::tempdir().unwrap();
    seed_cache_entry(dir.path(), "9.9.9");
    seed_cache_entry(dir.path(), "8.8.8");
    let mut old_config = config(dir.path());
    old_config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("9.9.9".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );

    // A session created under the old pin, whose core then goes away.
    let sid = {
        let driver = Arc::new(FakeDriver::new());
        let ctx = Ctx::builder()
            .config(old_config)
            .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
            .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
            .build()
            .await
            .unwrap();
        let sess = ctx
            .create_session(spec_with_claude_profile("pin me"))
            .await
            .unwrap();
        let mut events = sess.events();
        wait_state(&mut events, SessionState::Completed).await;
        sess.id().to_owned()
    };

    // A fresh core over the same state dir with a moved pin.
    let mut new_config = config(dir.path());
    new_config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("8.8.8".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(new_config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    // Resuming the stored session mounts its recorded pin, not the new
    // one. The stream starts past the stored history, so the completion
    // seen is the resumed turn's.
    let sess = ctx.session(&sid).await.unwrap();
    let tail = sess.last_seq().await.unwrap();
    let mut events = sess.events_after(tail);
    ctx.adopt_session(&sid).await.unwrap();
    sess.send("resume under the old pin").await.unwrap();
    wait_state(&mut events, SessionState::Completed).await;
    {
        let created = driver.created.lock().unwrap();
        let mount = engine_bin_mount(&created[0]);
        assert_eq!(mount.host, dir.path().join("image/bin/claude/9.9.9"));
    }

    // A new session picks up the moved pin.
    let fresh = ctx
        .create_session(spec_with_claude_profile("new pin"))
        .await
        .unwrap();
    let mut events = fresh.events();
    wait_state(&mut events, SessionState::Completed).await;
    {
        let created = driver.created.lock().unwrap();
        let mount = engine_bin_mount(created.last().unwrap());
        assert_eq!(mount.host, dir.path().join("image/bin/claude/8.8.8"));
    }
}

#[tokio::test]
async fn a_failed_binary_fetch_fails_the_created_session() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("9.9.9".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    // An ensurer that fails every fetch, capturing the session it served.
    let seen = Arc::new(Mutex::new(None::<String>));
    let captured = Arc::clone(&seen);
    ctx.manager()
        .set_binary_ensurer(Box::new(move |sid, _engine, version| {
            *captured.lock().unwrap() = Some(sid.to_owned());
            let path = PathBuf::from("/nowhere").join(version);
            Box::pin(async move {
                Err(SessionError::BinaryFetch(FetchError::Download {
                    path,
                    detail: "connection reset".to_owned(),
                }))
            })
        }));

    let err = ctx
        .create_session(spec_with_claude_profile("fetch the binary"))
        .await
        .err()
        .unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::BinaryFetch(fetch))
                if fetch.wire_code() == ErrorCode::Engine
        ),
        "got {err}"
    );

    // The failed create was recorded: the stored meta reads failed and
    // carries the pin resolved before the fetch ran.
    let sid = seen.lock().unwrap().clone().unwrap();
    let meta = ctx.store().read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Failed);
    assert_eq!(meta.pins.get("claude"), Some(&"9.9.9".to_owned()));

    // No sandbox was provisioned for the failed create.
    assert!(driver.created.lock().unwrap().is_empty());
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
async fn the_event_stream_skips_a_stored_flat_question_asked_without_ending() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;

    // A question.asked frame stored before the event carried a questions
    // array uses the flat shape; it fails typed decode, so the stream drops
    // it and keeps delivering what follows.
    let store = ctx.store();
    store
        .create_session(
            "s-old",
            &SessionMeta {
                owner: None,
                lineage: None,
                ending: None,
                config: spec("old log"),
                state: SessionState::Completed,
                applied_seq: 0,
                stop_cause: None,
                agents: BTreeMap::new(),
                pins: BTreeMap::new(),
                kit: None,
            },
            &BTreeMap::new(),
        )
        .unwrap();
    let line = serde_json::to_string(&json!({
        "v": 1,
        "sid": "s-old",
        "seq": 1,
        "type": "question.asked",
        "data": {
            "question_id": "q-1",
            "agent_id": "root",
            "prompt": "pick a color",
            "options": ["red", "blue"],
            "multi": false,
            "allow_other": true,
        },
    }))
    .unwrap();
    std::fs::write(
        dir.path()
            .join("sessions")
            .join("s-old")
            .join("events.jsonl"),
        format!("{line}\n"),
    )
    .unwrap();
    store
        .append_event(
            "s-old",
            &Event::Log(Log {
                level: "info".to_owned(),
                message: "still readable".to_owned(),
            }),
        )
        .unwrap();

    let sess = ctx.session("s-old").await.unwrap();
    let mut events = sess.events();
    let event = events.next().await.expect("stream ended on the old frame");
    assert!(
        matches!(&event, Event::Log(log) if log.message == "still readable"),
        "expected the log event, got {event:?}"
    );
    assert_eq!(events.last_seq(), 2);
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
async fn a_reserved_tool_name_fails_crate_registration() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let sess = ctx.create_session(spec("reserved tool")).await.unwrap();
    let err = sess
        .register_tool(
            ToolSpec {
                name: "ask_user".to_owned(),
                description: "shadows a harness tool".to_owned(),
                json_schema: json!({"type": "object"}),
                ask_first: None,
            },
            |args: Value| async move { Ok(args) },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::ReservedToolName { index: 0, name })
                if name == "ask_user"
        ),
        "got {err:?}"
    );
}

/// A turn that hits a rate limit resetting at `reset`, unix seconds.
fn limited_script(reset: i64) -> String {
    format!(
        "{{\"session\":\"es-wait\"}}\n\
         {{\"rate_limit\":{{\"reset_unix\":{reset},\"detail\":\"limit reached\"}}}}\n\
         {{\"exit\":\"failed\"}}\n"
    )
}

/// A core whose `[defaults]` set the rate-limit wait budget and whose
/// fake turns hit a rate limit resetting in an hour.
async fn wait_budget_ctx(dir: &Path, driver: &Arc<FakeDriver>, budget_s: u64) -> Ctx {
    let mut config = config(dir);
    config.defaults.policies.rate_limit_wait_max_s = budget_s;
    Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(limited_script(
            now_unix_ms() / 1000 + 3600,
        ))))
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap()
}

#[tokio::test]
async fn the_defaults_wait_budget_bounds_a_session_created_without_policies() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = wait_budget_ctx(dir.path(), &driver, 5).await;
    let sess = ctx.create_session(spec("wait it out")).await.unwrap();
    let mut events = sess.events();
    let message = wait_event(&mut events, |e| match e {
        Event::AgentFinished(f) => Some(f.message),
        _ => None,
    })
    .await;
    assert!(
        message
            .as_deref()
            .is_some_and(|m| m.contains("wait budget of 5s exhausted")),
        "got {message:?}"
    );
}

#[tokio::test]
async fn an_out_of_range_defaults_wait_budget_fails_creation() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = wait_budget_ctx(dir.path(), &driver, 0).await;
    let created = ctx.create_session(spec("wait it out")).await;
    assert!(
        matches!(
            &created,
            Err(CtxError::Session(SessionError::InvalidPolicy { detail }))
                if detail.starts_with("rate_limit_wait_max_s")
        ),
        "got {:?}",
        created.err()
    );
}

const RESUMED_SCRIPT: &str = "{\"final\":\"resumed\"}\n{\"exit\":\"completed\"}\n";

async fn script_ctx(dir: &Path, driver: &Arc<FakeDriver>, script: &str) -> Ctx {
    Ctx::builder()
        .config(config(dir))
        .engine(Arc::new(FakeEngine::new(script)))
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap()
}

/// Polls the stored root row until it records a pending retry, and
/// returns the session meta.
async fn wait_recorded_retry(ctx: &Ctx, sid: &str) -> SessionMeta {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let meta = ctx.store().read_meta(sid).unwrap();
        if meta.agents.get("a1").is_some_and(|a| a.retry.is_some()) {
            return meta;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the retry was never recorded"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_pending_retry_survives_a_restart_and_fires_into_a_fresh_sandbox() {
    let dir = tempfile::tempdir().unwrap();
    let before = Arc::new(FakeDriver::new());
    let script = limited_script(now_unix_ms() / 1000 + 3);
    let ctx = script_ctx(dir.path(), &before, &script).await;
    let sid = ctx
        .create_session(spec("wait it out"))
        .await
        .unwrap()
        .id()
        .to_owned();
    let due_ms = wait_recorded_retry(&ctx, &sid).await.agents["a1"]
        .retry
        .as_ref()
        .unwrap()
        .due_ms;
    // The idle reaper may take the sandbox during the wait.
    ctx.registry().destroy_session(&sid).await.unwrap();
    drop(ctx);

    let after = Arc::new(FakeDriver::new());
    let ctx = script_ctx(dir.path(), &after, RESUMED_SCRIPT).await;
    assert_eq!(
        ctx.adopt_pending_retries().await.unwrap(),
        vec![sid.clone()]
    );
    let early = due_ms - 300 - now_unix_ms();
    if early > 0 {
        tokio::time::sleep(Duration::from_millis(u64::try_from(early).unwrap())).await;
        assert_eq!(
            after.engine_execs(),
            0,
            "the retry fired before its due time"
        );
    }
    let mut events = ctx.session(&sid).await.unwrap().events();
    wait_event(&mut events, |e| match e {
        Event::TurnStarted(t) if t.nudge => Some(()),
        _ => None,
    })
    .await;
    assert!(now_unix_ms() >= due_ms);
    wait_state(&mut events, SessionState::Completed).await;
    assert_eq!(
        after.created.lock().unwrap().len(),
        1,
        "the retry turn provisioned a fresh sandbox"
    );
    assert_eq!(after.engine_execs(), 1);
    assert_eq!(before.engine_execs(), 1, "the old core never retried");
    assert_eq!(
        ctx.store().read_meta(&sid).unwrap().agents["a1"].retry,
        None
    );
}

#[tokio::test]
async fn the_start_sweep_adopts_only_sessions_holding_a_pending_retry() {
    let dir = tempfile::tempdir().unwrap();
    let before = Arc::new(FakeDriver::new());
    let script = limited_script(now_unix_ms() / 1000 + 3600);
    let ctx = script_ctx(dir.path(), &before, &script).await;
    let sid = ctx
        .create_session(spec("wait it out"))
        .await
        .unwrap()
        .id()
        .to_owned();
    let waiting = wait_recorded_retry(&ctx, &sid).await;
    drop(ctx);

    // A killed session, one whose engine is no longer registered, and
    // one with nothing pending sit beside it.
    let store = FsStore::open(dir.path()).unwrap();
    let mut killed = waiting.clone();
    killed.state = SessionState::Killed;
    store
        .create_session("s-killed", &killed, &BTreeMap::new())
        .unwrap();
    let mut ghost = waiting.clone();
    ghost.agents.get_mut("a1").unwrap().engine = "ghost".to_owned();
    store
        .create_session("s-ghost", &ghost, &BTreeMap::new())
        .unwrap();
    let mut idle = waiting.clone();
    idle.agents.get_mut("a1").unwrap().retry = None;
    store
        .create_session("s-idle", &idle, &BTreeMap::new())
        .unwrap();

    // The waiting session's container outlived the old core, so the
    // reconcile pass marks it orphaned first.
    let after = Arc::new(FakeDriver::new());
    let ctx = script_ctx(dir.path(), &after, RESUMED_SCRIPT).await;
    *after.listing.lock().unwrap() = vec![SandboxInfo {
        id: SandboxId::new("c1"),
        session: Some(sid.clone()),
        state_dir: Some(ctx.registry().scope().digest.clone()),
        mounts: Vec::new(),
        running: true,
    }];
    let orphaned = ctx
        .manager()
        .reconcile_orphans(&ctx.registry())
        .await
        .unwrap();
    assert_eq!(orphaned, vec![sid.clone()]);

    assert_eq!(
        ctx.adopt_pending_retries().await.unwrap(),
        vec![sid.clone()]
    );
    for other in ["s-killed", "s-ghost", "s-idle"] {
        assert!(!ctx.manager().has_session(other), "{other} was adopted");
    }
    assert!(
        ctx.store().read_meta("s-ghost").unwrap().agents["a1"]
            .retry
            .is_some(),
        "a failed adoption leaves the record for a later one"
    );
    assert_eq!(
        after.exec_argvs("c1")[0][0],
        "sh",
        "the container was quiesced"
    );

    // Re-armed, the orphan reads running again.
    let sess = ctx.session(&sid).await.unwrap();
    let mut events = sess.events();
    wait_event(&mut events, |e| match e {
        Event::SessionState(s)
            if s.state == SessionState::Running
                && s.reason.as_deref() == Some("retry re-armed after daemon restart") =>
        {
            Some(())
        }
        _ => None,
    })
    .await;
    assert_eq!(after.engine_execs(), 0);
    sess.kill().await.unwrap();
}

#[tokio::test]
async fn an_empty_prompt_fails_crate_creation_before_anything_is_created() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let created = ctx.create_session(spec("")).await;
    assert!(
        matches!(created, Err(CtxError::Session(SessionError::EmptyPrompt))),
        "an empty prompt is refused"
    );
    assert!(ctx.store().list_sessions().unwrap().sessions.is_empty());
    assert!(
        !dir.path().join("profiles").exists(),
        "no profile directory was created"
    );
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

/// A spec on the built-in codex engine.
fn codex_spec(prompt: &str, model: Option<&str>) -> SessionSpec {
    SessionSpec {
        engine: "codex".to_owned(),
        model: model.map(str::to_owned),
        effort: None,
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

/// A config pinning codex to a seeded cache entry, with an optional
/// default model.
fn codex_config(dir: &Path, default_model: Option<&str>) -> Config {
    seed_engine_cache(dir, "codex", "7.7.7", &["codex-code-mode-host"]);
    let mut config = config(dir);
    config.engines.insert(
        "codex".to_owned(),
        ctx::config::EngineConfig {
            default_model: default_model.map(str::to_owned),
            version: Some("7.7.7".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    config
}

/// A spec on the built-in opencode engine.
fn opencode_spec(prompt: &str, model: Option<&str>) -> SessionSpec {
    SessionSpec {
        engine: "opencode".to_owned(),
        model: model.map(str::to_owned),
        effort: None,
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("opencode".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

/// A config pinning opencode to a seeded cache entry, with an optional
/// default model.
fn opencode_config(dir: &Path, default_model: Option<&str>) -> Config {
    seed_engine_cache(dir, "opencode", "8.8.8", &[]);
    let mut config = config(dir);
    config.engines.insert(
        "opencode".to_owned(),
        ctx::config::EngineConfig {
            default_model: default_model.map(str::to_owned),
            version: Some("8.8.8".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    config
}

/// A spec on the built-in grok engine.
fn grok_spec(prompt: &str, model: Option<&str>) -> SessionSpec {
    SessionSpec {
        engine: "grok".to_owned(),
        model: model.map(str::to_owned),
        effort: None,
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

/// A config pinning grok to a seeded cache entry, with an optional
/// default model.
fn grok_config(dir: &Path, default_model: Option<&str>) -> Config {
    seed_engine_cache(dir, "grok", "6.6.6", &[]);
    let mut config = config(dir);
    config.engines.insert(
        "grok".to_owned(),
        ctx::config::EngineConfig {
            default_model: default_model.map(str::to_owned),
            version: Some("6.6.6".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    config
}

/// A spec on the built-in antigravity engine.
fn antigravity_spec(prompt: &str, model: Option<&str>) -> SessionSpec {
    SessionSpec {
        engine: "antigravity".to_owned(),
        model: model.map(str::to_owned),
        effort: None,
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("antigravity".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

/// A config with the built-in antigravity pin in the cache, an optional
/// default model and an optional version override.
fn antigravity_config(dir: &Path, default_model: Option<&str>, version: Option<&str>) -> Config {
    seed_engine_cache(dir, "antigravity", ANTIGRAVITY_PIN, &[]);
    let mut config = config(dir);
    config.engines.insert(
        "antigravity".to_owned(),
        ctx::config::EngineConfig {
            default_model: default_model.map(str::to_owned),
            version: version.map(str::to_owned),
            ..ctx::config::EngineConfig::default()
        },
    );
    config
}

async fn build_engine_ctx(config: Config, driver: &Arc<FakeDriver>) -> Ctx {
    Ctx::builder()
        .config(config)
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap()
}

/// The root `agent.started` event, carrying the resolved engine and
/// model.
async fn root_started(sess: &ctx::Session) -> ctx::wire::AgentStarted {
    let mut events = sess.events();
    wait_event(&mut events, |e| match e {
        Event::AgentStarted(a) if a.agent_id == "a1" => Some(a),
        _ => None,
    })
    .await
}

#[tokio::test]
async fn codex_sessions_resolve_the_configured_default_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(codex_config(dir.path(), Some("gpt-5.5-codex")), &driver).await;

    let sess = ctx
        .create_session(codex_spec("use the default", None))
        .await
        .unwrap();
    let started = root_started(&sess).await;
    assert_eq!(started.engine, "codex");
    assert_eq!(started.model.as_deref(), Some("gpt-5.5-codex"));

    // An explicit model beats the configured default.
    let sess = ctx
        .create_session(codex_spec("override the model", Some("gpt-6-codex")))
        .await
        .unwrap();
    assert_eq!(
        root_started(&sess).await.model.as_deref(),
        Some("gpt-6-codex")
    );
}

#[tokio::test]
async fn a_codex_session_without_any_model_fails_as_no_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    // No [engines.codex] table: nothing configures a default model.
    let ctx = build_engine_ctx(config(dir.path()), &driver).await;

    let err = ctx
        .create_session(codex_spec("no model anywhere", None))
        .await
        .err()
        .unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::NoModel { engine }) if engine == "codex"
        ),
        "got {err}"
    );

    // The same clean refusal claude produces.
    let claude = SessionSpec {
        engine: "claude".to_owned(),
        model: None,
        effort: None,
        prompt: "no model anywhere".to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };
    let err = ctx.create_session(claude).await.err().unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::NoModel { engine }) if engine == "claude"
        ),
        "got {err}"
    );
}

#[tokio::test]
async fn opencode_sessions_resolve_the_configured_default_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(
        opencode_config(dir.path(), Some("openrouter/openai/gpt-6")),
        &driver,
    )
    .await;

    let sess = ctx
        .create_session(opencode_spec("use the default", None))
        .await
        .unwrap();
    let started = root_started(&sess).await;
    assert_eq!(started.engine, "opencode");
    assert_eq!(started.model.as_deref(), Some("openrouter/openai/gpt-6"));

    // An explicit model beats the configured default.
    let sess = ctx
        .create_session(opencode_spec(
            "override the model",
            Some("openrouter/deepseek/deepseek-v4"),
        ))
        .await
        .unwrap();
    assert_eq!(
        root_started(&sess).await.model.as_deref(),
        Some("openrouter/deepseek/deepseek-v4")
    );
}

#[tokio::test]
async fn an_opencode_session_without_any_model_fails_as_no_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    // No [engines.opencode] table: nothing configures a default model.
    let ctx = build_engine_ctx(config(dir.path()), &driver).await;

    let err = ctx
        .create_session(opencode_spec("no model anywhere", None))
        .await
        .err()
        .unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::NoModel { engine }) if engine == "opencode"
        ),
        "got {err}"
    );
}

#[tokio::test]
async fn grok_sessions_resolve_the_configured_default_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(grok_config(dir.path(), Some("grok-4.5")), &driver).await;

    let sess = ctx
        .create_session(grok_spec("use the default", None))
        .await
        .unwrap();
    let started = root_started(&sess).await;
    assert_eq!(started.engine, "grok");
    assert_eq!(started.model.as_deref(), Some("grok-4.5"));

    // An explicit model beats the configured default.
    let sess = ctx
        .create_session(grok_spec("override the model", Some("grok-4.6")))
        .await
        .unwrap();
    assert_eq!(root_started(&sess).await.model.as_deref(), Some("grok-4.6"));
}

#[tokio::test]
async fn a_grok_session_without_any_model_fails_as_no_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    // No [engines.grok] table: nothing configures a default model.
    let ctx = build_engine_ctx(config(dir.path()), &driver).await;

    let err = ctx
        .create_session(grok_spec("no model anywhere", None))
        .await
        .err()
        .unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::NoModel { engine }) if engine == "grok"
        ),
        "got {err}"
    );
}

#[tokio::test]
async fn antigravity_sessions_resolve_the_configured_default_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let config = antigravity_config(dir.path(), Some("gemini-3.6-flash"), Some(ANTIGRAVITY_PIN));
    let ctx = build_engine_ctx(config, &driver).await;

    let sess = ctx
        .create_session(antigravity_spec("use the default", None))
        .await
        .unwrap();
    let started = root_started(&sess).await;
    assert_eq!(started.engine, "antigravity");
    assert_eq!(started.model.as_deref(), Some("gemini-3.6-flash"));

    // An explicit model beats the configured default.
    let sess = ctx
        .create_session(antigravity_spec("override the model", Some("gemini-4")))
        .await
        .unwrap();
    assert_eq!(root_started(&sess).await.model.as_deref(), Some("gemini-4"));
}

#[tokio::test]
async fn an_antigravity_session_without_any_model_fails_as_no_model() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(config(dir.path()), &driver).await;

    let err = ctx
        .create_session(antigravity_spec("no model anywhere", None))
        .await
        .err()
        .unwrap();
    assert_matches!(
        &err,
        CtxError::Session(SessionError::NoModel { engine }) if engine == "antigravity"
    );
}

#[tokio::test]
async fn an_antigravity_version_other_than_the_pin_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());

    // Below the pin the config is refused, above it the session create.
    let old = antigravity_config(dir.path(), None, Some("1.6.2"));
    let err = Ctx::builder()
        .config(old)
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .err()
        .unwrap();
    assert_matches!(
        &err,
        CtxError::Config { detail }
            if detail.contains("1.6.2") && detail.contains(ANTIGRAVITY_PIN)
    );

    // A complete cache entry does not get the version past the check.
    seed_engine_cache(dir.path(), "antigravity", "99.0.0", &[]);
    let newer = antigravity_config(dir.path(), None, Some("99.0.0"));
    let ctx = build_engine_ctx(newer, &driver).await;
    let err = ctx
        .create_session(antigravity_spec("start", Some("gemini-3.6-flash")))
        .await
        .err()
        .unwrap();
    assert_eq!(
        error_chain(&err),
        format!(
            "session operation failed: engine binary fetch failed: engine antigravity 99.0.0 cannot be verified: \
             only the pinned version {ANTIGRAVITY_PIN} can be"
        )
    );
}

/// A config whose only engine entry sets `engine` to `mode`.
fn mode_config(dir: &Path, engine: &str, mode: DangerousCommands) -> Config {
    let mut config = config(dir);
    config.engines.insert(
        engine.to_owned(),
        EngineConfig {
            dangerous_commands: mode,
            ..EngineConfig::default()
        },
    );
    config
}

#[tokio::test]
async fn guard_and_ask_are_accepted_only_for_an_engine_declaring_them_verified() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let build = |config: Config, engine: FakeEngine| {
        Ctx::builder()
            .config(config)
            .engine(Arc::new(engine))
            .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
            .build()
    };
    for (engine, mode, fake) in [
        (
            "fake",
            DangerousCommands::Guard,
            FakeEngine::new(SLOW_SCRIPT),
        ),
        (
            "fake",
            DangerousCommands::Guard,
            FakeEngine::new(SLOW_SCRIPT).with_ask_verified(),
        ),
        (
            "fake",
            DangerousCommands::Ask,
            FakeEngine::new(SLOW_SCRIPT).with_guard_verified(),
        ),
        (
            "absent",
            DangerousCommands::Guard,
            FakeEngine::new(SLOW_SCRIPT).with_guard_verified(),
        ),
        (
            "codex",
            DangerousCommands::Ask,
            FakeEngine::new(SLOW_SCRIPT),
        ),
        (
            "opencode",
            DangerousCommands::Ask,
            FakeEngine::new(SLOW_SCRIPT),
        ),
        ("grok", DangerousCommands::Ask, FakeEngine::new(SLOW_SCRIPT)),
        (
            "antigravity",
            DangerousCommands::Ask,
            FakeEngine::new(SLOW_SCRIPT),
        ),
    ] {
        let err = build(mode_config(dir.path(), engine, mode), fake)
            .await
            .err()
            .unwrap();
        let expected = format!(
            "[engines.{engine}] dangerous_commands = {:?} is not supported on {engine}",
            mode.as_str()
        );
        assert!(
            matches!(&err, CtxError::Config { detail } if *detail == expected),
            "{engine} {mode:?}: {err}"
        );
    }
    for (mode, fake) in [
        (
            DangerousCommands::Guard,
            FakeEngine::new(SLOW_SCRIPT).with_guard_verified(),
        ),
        (
            DangerousCommands::Ask,
            FakeEngine::new(SLOW_SCRIPT).with_ask_verified(),
        ),
    ] {
        build(mode_config(dir.path(), "fake", mode), fake)
            .await
            .unwrap();
    }
    for engine in ["claude", "codex", "opencode", "grok", "antigravity"] {
        let config = mode_config(dir.path(), engine, DangerousCommands::Guard);
        build(config, FakeEngine::new(SLOW_SCRIPT)).await.unwrap();
    }
}

#[tokio::test]
async fn a_guarded_engine_surfaces_guard_refusals() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(mode_config(dir.path(), "fake", DangerousCommands::Guard))
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT).with_guard_verified()))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(spec("guarded")).await.unwrap();
    let mut events = sess.events();

    let token = root_token(&ctx, sess.id()).await;
    let response = call(
        harness_socket(&ctx, sess.id()),
        request(
            "guard",
            &token,
            json!({
                "command": "rm -rf /workspace",
                "reason": "refused rm of /workspace: a top-level directory",
            }),
        ),
    )
    .await;
    assert_eq!(response["ok"], json!(true), "got {response}");
    let denied = wait_event(&mut events, |e| match e {
        Event::ToolDenied(d) => Some(d),
        _ => None,
    })
    .await;
    assert_eq!(denied.agent_id, "a1");
    assert_eq!(denied.kind, DenialKind::Guard);
    assert_eq!(denied.call_id, None);
    assert_eq!(denied.tool, None);
    assert_eq!(denied.command.as_deref(), Some("rm -rf /workspace"));
    assert_eq!(
        denied.reason,
        "refused rm of /workspace: a top-level directory"
    );
}

#[tokio::test]
async fn the_default_mode_refuses_guard_reports() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config(dir.path()))
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT).with_guard_verified()))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(spec("unguarded")).await.unwrap();

    let token = root_token(&ctx, sess.id()).await;
    let response = call(
        harness_socket(&ctx, sess.id()),
        request(
            "guard",
            &token,
            json!({"command": "rm -rf /", "reason": "refused rm of /: the root directory"}),
        ),
    )
    .await;
    assert_eq!(response["ok"], json!(false), "got {response}");
    assert_eq!(response["error"]["code"], json!("denied"));
    assert_eq!(
        response["error"]["message"],
        json!("agent a1 does not run under the command guard")
    );
    let frames = ctx.store().events_after(sess.id(), 0).unwrap();
    assert!(
        frames.iter().all(|f| f.r#type != "tool.denied"),
        "no tool.denied is emitted"
    );
}

#[tokio::test]
async fn a_grok_settings_key_fails_config_load() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    // grok has no settings surface: every key is foreign.
    for settings in [
        EngineSettingsConfig {
            deny: Some(vec!["SendMessage".to_owned()]),
            ..EngineSettingsConfig::default()
        },
        EngineSettingsConfig {
            disable_workflows: true,
            ..EngineSettingsConfig::default()
        },
        EngineSettingsConfig {
            output_style: Some("Concise".to_owned()),
            ..EngineSettingsConfig::default()
        },
    ] {
        let key = *settings.set_keys().first().unwrap();
        let mut config = grok_config(dir.path(), Some("grok-4.5"));
        config.engines.get_mut("grok").unwrap().settings = settings;
        let err = Ctx::builder()
            .config(config)
            .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
            .build()
            .await
            .err()
            .unwrap();
        assert!(
            matches!(
                &err,
                CtxError::Config { detail }
                    if detail.contains("not a grok settings key") && detail.contains(key)
            ),
            "the foreign key is named: {err}"
        );
    }
}

#[tokio::test]
async fn antigravity_settings_take_deny_and_refuse_every_other_key() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let build = |settings: EngineSettingsConfig| {
        let mut config = antigravity_config(dir.path(), None, None);
        config.engines.get_mut("antigravity").unwrap().settings = settings;
        Ctx::builder()
            .config(config)
            .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
            .build()
    };
    let deny = |name: &str| EngineSettingsConfig {
        deny: Some(vec![name.to_owned()]),
        ..EngineSettingsConfig::default()
    };
    build(deny("search_web")).await.unwrap();
    for (settings, named) in [
        (deny("*"), "\"*\" is not a bare tool name"),
        (
            EngineSettingsConfig {
                disable_workflows: true,
                ..EngineSettingsConfig::default()
            },
            "\"disable_workflows\" is not an antigravity settings key",
        ),
        (
            EngineSettingsConfig {
                web_search: Some("live".to_owned()),
                ..EngineSettingsConfig::default()
            },
            "\"web_search\" is not an antigravity settings key",
        ),
    ] {
        let err = build(settings).await.err().unwrap();
        assert_matches!(
            &err,
            CtxError::Config { detail } if detail.contains(named),
            "{named}"
        );
    }
}

const CLAUDE_DONE: &str = r#"{"type":"result","subtype":"success","is_error":false,"result":"ok"}"#;

async fn claude_settings_ctx(minimal: bool, driver: &Arc<FakeDriver>) -> (tempfile::TempDir, Ctx) {
    let (dir, config) = tokio::task::spawn_blocking(move || {
        let dir = tempfile::tempdir().unwrap();
        seed_cache_entry(dir.path(), "9.9.9");
        let mut config = config(dir.path());
        let mut engine = EngineConfig {
            version: Some("9.9.9".to_owned()),
            windows: BTreeMap::from([("opus".to_owned(), 1000)]),
            ..EngineConfig::default()
        };
        if minimal {
            engine.settings.deny = Some(Vec::new());
            engine.settings.disable_remote_control = Some(false);
        }
        config.engines.insert("claude".to_owned(), engine);
        (dir, config)
    })
    .await
    .unwrap();
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(r#"{"exit":"completed"}"#)))
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    (dir, ctx)
}

fn claude_settings_session(budget: Option<ContextBudgetPolicy>) -> SessionSpec {
    let mut session = SessionSpec {
        engine: "claude".to_owned(),
        model: Some("opus".to_owned()),
        prompt: "start".to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };
    if let Some(budget) = budget {
        session.policies.get_or_insert_default().context_budget = Some(budget);
    }
    session
}

async fn session_run_dir(ctx: &Ctx, session: &ctx::Session) -> PathBuf {
    let store = ctx.store();
    let sid = session.id().to_owned();
    tokio::task::spawn_blocking(move || store.run_dir(&sid).unwrap())
        .await
        .unwrap()
}

async fn check_claude_settings(run: &Path, driver: &FakeDriver, minimal: bool, armed: bool) {
    let path = run.join("settings-a1.json");
    let settings = {
        let execs = driver.execs.lock().unwrap();
        let (_, ExecSpec::Sandbox { argv, .. }) = execs.last().unwrap() else {
            unreachable!()
        };
        assert!(argv[0].ends_with("/claude"));
        argv.array_windows::<2>()
            .find_map(|[flag, value]| (flag == "--settings").then(|| value.clone()))
    };
    if minimal && !armed {
        assert!(settings.is_none());
        assert!(!tokio::fs::try_exists(path).await.unwrap());
        return;
    }
    assert_eq!(settings.unwrap(), "/ctx/sock/settings-a1.json");
    let file: Value = serde_json::from_slice(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(
        file.get("autoCompactWindow"),
        armed.then_some(&json!(1_000_000))
    );
    assert!(file.get("hooks").is_none());
    assert_eq!(file.get("permissions").is_some(), !minimal);
}

// The writer clears ordinary directories before retrying the rename.
async fn block_steer_write(path: &Path) {
    tokio::fs::create_dir(path).await.unwrap();
    tokio::fs::write(path.join("keep"), b"").await.unwrap();
    tokio::fs::set_permissions(path, std::fs::Permissions::from_mode(0o555))
        .await
        .unwrap();
}

#[tokio::test]
async fn claude_settings_survive_a_failed_steer_ack_write() {
    if nix::unistd::Uid::effective().is_root() {
        return;
    }
    for minimal in [false, true] {
        let driver = Arc::new(FakeDriver::new());
        driver.set_login_script(CLAUDE_DONE);
        let (_dir, ctx) = claude_settings_ctx(minimal, &driver).await;
        // Switch into Claude with the ack path already occupied.
        let mut session = spec_with_claude_profile("start");
        session.policies.get_or_insert_default().context_budget =
            Some(ContextBudgetPolicy::On(ContextBudget::default()));
        let sess = ctx.create_session(session).await.unwrap();
        let mut events = sess.events();
        wait_state(&mut events, SessionState::Completed).await;
        let run = session_run_dir(&ctx, &sess).await;
        let ack = run.join("ladder-a1.ack.json");
        block_steer_write(&ack).await;
        sess.send_with_engine("continue", "claude", Some("opus"), None)
            .await
            .unwrap();
        wait_event(&mut events, |e| match e {
            Event::Log(log) if log.message.contains("steer files not authored") => Some(()),
            _ => None,
        })
        .await;
        tokio::fs::set_permissions(&ack, std::fs::Permissions::from_mode(0o755))
            .await
            .unwrap();
        wait_state(&mut events, SessionState::Completed).await;
        check_claude_settings(&run, &driver, minimal, true).await;
    }
}

#[tokio::test]
async fn claude_settings_survive_a_mid_turn_steer_write_failure() {
    if nix::unistd::Uid::effective().is_root() {
        return;
    }
    for minimal in [false, true] {
        let driver = Arc::new(FakeDriver::new());
        let gate = driver.gate_creates();
        let snapshot = r#"{"type":"assistant","message":{"usage":{"input_tokens":430}}}"#;
        driver.queue_engine_scripts([format!("{snapshot}\n{CLAUDE_DONE}"), CLAUDE_DONE.to_owned()]);
        let (_dir, ctx) = claude_settings_ctx(minimal, &driver).await;
        let budget = ContextBudgetPolicy::On(ContextBudget::default());
        let sess = ctx
            .create_session(claude_settings_session(Some(budget)))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), driver.create_held())
            .await
            .unwrap();
        let run = session_run_dir(&ctx, &sess).await;
        let state = run.join("ladder-a1.state.json");
        tokio::fs::remove_file(&state).await.unwrap();
        block_steer_write(&state).await;
        gate.close();
        let mut events = sess.events();
        wait_event(&mut events, |e| match e {
            Event::Log(log) if log.message.contains("steer state write failed") => Some(()),
            _ => None,
        })
        .await;
        tokio::fs::set_permissions(&state, std::fs::Permissions::from_mode(0o755))
            .await
            .unwrap();
        wait_state(&mut events, SessionState::Completed).await;
        let sandbox = ctx.registry().binding(sess.id()).unwrap();
        let execs = driver.exec_argvs(sandbox.as_str());
        let turns = execs.iter().filter(|argv| argv[0].ends_with("/claude"));
        assert_eq!(turns.count(), 2);
        check_claude_settings(&run, &driver, minimal, true).await;
    }
}

#[tokio::test]
async fn claude_settings_omit_the_window_without_a_budget() {
    for minimal in [false, true] {
        let driver = Arc::new(FakeDriver::new());
        driver.set_login_script(CLAUDE_DONE);
        let (_dir, ctx) = claude_settings_ctx(minimal, &driver).await;
        for budget in [None, Some(ContextBudgetPolicy::Off)] {
            let sess = ctx
                .create_session(claude_settings_session(budget))
                .await
                .unwrap();
            wait_state(&mut sess.events(), SessionState::Completed).await;
            let run = session_run_dir(&ctx, &sess).await;
            check_claude_settings(&run, &driver, minimal, false).await;
        }
    }
}

#[tokio::test]
async fn an_opencode_turn_reports_context_usage_from_the_configured_window() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    // A scripted opencode stream: the step_finish carries the
    // whole-conversation `tokens.total` snapshot the ladder reads.
    driver.set_login_script(concat!(
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_w","part":{"type":"step-start"}}"#,
        "\n",
        r#"{"type":"text","timestamp":2,"sessionID":"ses_w","part":{"type":"text","text":"done"}}"#,
        "\n",
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_w","part":{"type":"step-finish","reason":"stop","tokens":{"total":300,"input":250,"output":20,"reasoning":0,"cache":{"write":0,"read":30}},"cost":0.01}}"#,
        "\n",
    ));
    let mut config = opencode_config(dir.path(), Some("openrouter/openai/gpt-6"));
    config
        .engines
        .get_mut("opencode")
        .unwrap()
        .windows
        .insert("openrouter/openai/gpt-6".to_owned(), 1000);
    let ctx = build_engine_ctx(config, &driver).await;

    let mut spec = opencode_spec("/fill the window", None);
    spec.policies.get_or_insert_default().context_budget =
        Some(ContextBudgetPolicy::On(ContextBudget::default()));
    let sess = ctx.create_session(spec).await.unwrap();
    let mut events = sess.events();
    let usage = wait_event(&mut events, |e| match e {
        Event::ContextUsage(u) => Some(u),
        _ => None,
    })
    .await;
    assert_eq!(usage.agent_id, "a1");
    assert_eq!(
        (usage.tokens, usage.window, usage.ceiling),
        (300, 1000, 500),
        "the configured window arms the ladder at the default 0.5 ceiling"
    );
}

#[tokio::test]
async fn an_opencode_acp_turn_reports_context_usage_from_the_runtime_window() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    driver.set_login_script(concat!(
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_w_acp"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_w_acp","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_w_acp","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"done"}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_w_acp","update":{"sessionUpdate":"usage_update","used":300,"size":1000,"cost":{"amount":0.01,"currency":"USD"}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":280,"outputTokens":20,"totalTokens":300}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        "\n",
    ));
    let config = opencode_config(dir.path(), Some("openrouter/openai/gpt-6"));
    let ctx = build_engine_ctx(config, &driver).await;

    let mut spec = opencode_spec("fill the window", None);
    spec.policies.get_or_insert_default().context_budget =
        Some(ContextBudgetPolicy::On(ContextBudget::default()));
    let sess = ctx.create_session(spec).await.unwrap();
    let mut events = sess.events();
    let usage = wait_event(&mut events, |e| match e {
        Event::ContextUsage(u) => Some(u),
        _ => None,
    })
    .await;
    assert_eq!(usage.agent_id, "a1");
    assert_eq!(
        (usage.tokens, usage.window, usage.ceiling),
        (300, 1000, 500),
        "the runtime usage_update window scales the ladder at the default 0.5 ceiling"
    );
}

/// The `config.toml` of a codex session without settings, a kit, or an
/// env-kind profile.
const CODEX_CONFIG: &str = "web_search = \"cached\"\n\
    model_reasoning_summary = \"detailed\"\n\
    allow_login_shell = false\n\
    \n\
    [features]\n\
    unbounded_connection_retries = false\n\
    instant_interrupt = false\n\
    goals = false\n\
    omit_skill_descriptions = false\n\
    plugins = false\n";

#[tokio::test]
async fn codex_session_files_land_at_creation_and_rewrite_on_tool_register() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(codex_config(dir.path(), Some("gpt-5.5-codex")), &driver).await;

    let mut spec = codex_spec("write your home files", None);
    spec.caps = Some(ctx::wire::Caps {
        max_depth: 2,
        max_live_agents: 4,
        max_total_spawns: 7,
        ..ctx::wire::Caps::default()
    });
    spec.result_schema = Some(json!({"type": "object"}));
    let sess = ctx.create_session(spec).await.unwrap();
    root_started(&sess).await;

    let engine_dir = dir
        .path()
        .join("sessions")
        .join(sess.id())
        .join("engine/codex");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        CODEX_CONFIG
    );
    let agents = std::fs::read_to_string(engine_dir.join("AGENTS.md")).unwrap();
    assert!(
        agents.contains("Session caps: 7 total spawns, 4 live agent slots, max depth 2"),
        "the static prologue carries the configured caps, got:\n{agents}"
    );
    assert!(agents.contains("engines available: codex"));
    assert!(
        agents.contains("Only the root agent's `ctx result` is accepted."),
        "the result contract is scoped to the root agent, got:\n{agents}"
    );
    assert!(
        !agents.contains("Remaining caps"),
        "no per-agent counters may leak into the static prologue"
    );

    // Registering a tool replaces the session's callback tool list, a
    // session-level prologue input: the files rewrite in place.
    sess.register_tool(
        ToolSpec {
            name: "lookup".to_owned(),
            description: "echoes its arguments".to_owned(),
            json_schema: json!({"type": "object"}),
            ask_first: None,
        },
        |args: Value| async move { Ok(args) },
    )
    .await
    .unwrap();
    let agents = std::fs::read_to_string(engine_dir.join("AGENTS.md")).unwrap();
    assert!(
        agents.contains("- lookup: echoes its arguments"),
        "the rewrite must list the registered tool, got:\n{agents}"
    );
    // The rewrite is atomic: no temp file remains.
    let leftovers: Vec<PathBuf> = std::fs::read_dir(&engine_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "tmp"))
        .collect();
    assert_eq!(leftovers, Vec::<PathBuf>::new());
    // A kit-less session materializes nothing into the pre-created
    // skills shadow target.
    assert_eq!(
        std::fs::read_dir(engine_dir.join("skills"))
            .unwrap()
            .count(),
        0
    );

    // The fake engine's instant exits burn the root's resume attempts
    // until the session fails; once it settles, no further turn start
    // rewrites the session files underneath the adopt below.
    let mut events = sess.events();
    wait_state(&mut events, SessionState::Failed).await;

    // Tool registrations live only in the running process; a fresh core
    // adopting the stored session rewrites the files from its empty
    // tool list, so the on-disk prologue never advertises tools that no
    // longer resolve.
    let sid = sess.id().to_owned();
    drop(sess);
    drop(ctx);
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_engine_ctx(codex_config(dir.path(), Some("gpt-5.5-codex")), &driver).await;
    ctx.adopt_session(&sid).await.unwrap();
    // Any task round-trip orders the read after the adopt's startup
    // rewrite.
    ctx.manager().session_idle(&sid).await.unwrap();
    let agents = std::fs::read_to_string(engine_dir.join("AGENTS.md")).unwrap();
    assert!(
        !agents.contains("- lookup: echoes its arguments"),
        "the adopt rewrite must drop the previous process's tools, got:\n{agents}"
    );
    assert!(
        agents.contains("Session caps: 7 total spawns, 4 live agent slots, max depth 2"),
        "the adopt rewrite keeps the session-static prologue, got:\n{agents}"
    );
}

#[tokio::test]
async fn codex_kit_sessions_author_mcp_servers_and_matching_skills() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());

    // The kit on disk: one stdio server, one http server, and three
    // skills - one for every skills engine, one pinned to codex, one
    // pinned to claude.
    let kit_dir = dir.path().join("kits/tools");
    std::fs::create_dir_all(kit_dir.join("skills/notes/references")).unwrap();
    std::fs::write(kit_dir.join("skills/notes/SKILL.md"), "# notes\n").unwrap();
    std::fs::write(kit_dir.join("skills/notes/references/deep.md"), "deep\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/codex-only")).unwrap();
    std::fs::write(kit_dir.join("skills/codex-only/SKILL.md"), "# codex\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/webdev")).unwrap();
    std::fs::write(kit_dir.join("skills/webdev/SKILL.md"), "# claude\n").unwrap();
    std::fs::write(
        kit_dir.join("kit.toml"),
        r#"[[skills]]
name = "notes"

[[skills]]
name = "codex-only"
engines = ["codex"]

[[skills]]
name = "webdev"
engines = ["claude"]

[[mcp]]
name = "context7"
transport = "stdio"
command = "npx"
args = ["-y", "@upstash/context7-mcp"]
env = { API_KEY = "ctx7-key" }

[[mcp]]
name = "search"
transport = "http"
url = "https://mcp.example.com/mcp"
headers = { Authorization = "Bearer mcp-token" }
"#,
    )
    .unwrap();

    // Env values in the profile and session layers must never reach the
    // authored config; the byte-exact assertion below proves it.
    ctx::profiles::save_env(
        dir.path(),
        "codex",
        "default",
        &ctx::profiles::ProfileEnv {
            env: BTreeMap::from([("APP_PROFILE_TOKEN".to_owned(), "profile-secret".to_owned())]),
            ..ctx::profiles::ProfileEnv::default()
        },
    )
    .unwrap();

    let ctx = build_engine_ctx(codex_config(dir.path(), Some("gpt-5.5-codex")), &driver).await;
    let mut spec = codex_spec("use the kit", None);
    spec.kit = Some("tools".to_owned());
    spec.env = BTreeMap::from([("APP_SESSION_TOKEN".to_owned(), "session-secret".to_owned())]);
    let sess = ctx.create_session(spec).await.unwrap();
    root_started(&sess).await;
    // Every turn attempt on this fake driver dies instantly and each
    // watched retry re-authors the session files; wait for the session
    // to settle so no authoring pass races the reads below.
    let mut events = sess.events();
    wait_state(&mut events, SessionState::Failed).await;

    let engine_dir = dir
        .path()
        .join("sessions")
        .join(sess.id())
        .join("engine/codex");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        format!(
            "{CODEX_CONFIG}\n\
             [mcp_servers.context7]\n\
             command = \"npx\"\n\
             args = [\"-y\", \"@upstash/context7-mcp\"]\n\
             \n\
             [mcp_servers.context7.env]\n\
             API_KEY = \"ctx7-key\"\n\
             \n\
             [mcp_servers.search]\n\
             url = \"https://mcp.example.com/mcp\"\n\
             \n\
             [mcp_servers.search.http_headers]\n\
             Authorization = \"Bearer mcp-token\"\n"
        )
    );
    let skills = engine_dir.join("skills");
    assert_eq!(
        std::fs::read_to_string(skills.join("notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert_eq!(
        std::fs::read_to_string(skills.join("notes/references/deep.md")).unwrap(),
        "deep\n"
    );
    assert_eq!(
        std::fs::read_to_string(skills.join("codex-only/SKILL.md")).unwrap(),
        "# codex\n"
    );
    assert!(
        !skills.join("webdev").exists(),
        "a claude-only skill must not materialize for codex"
    );
    assert!(!skills.join(".stage-notes.env.json").exists());
}

#[tokio::test]
async fn claude_kit_sessions_author_the_mcp_config_and_plugin() {
    let dir = tempfile::tempdir().unwrap();
    seed_cache_entry(dir.path(), "9.9.9");

    // The kit on disk: one stdio server, one http server, and three
    // skills - one for every skills engine, one pinned to claude, one
    // pinned to codex.
    let kit_dir = dir.path().join("kits/tools");
    std::fs::create_dir_all(kit_dir.join("skills/notes/references")).unwrap();
    std::fs::write(kit_dir.join("skills/notes/SKILL.md"), "# notes\n").unwrap();
    std::fs::write(kit_dir.join("skills/notes/references/deep.md"), "deep\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/webdev")).unwrap();
    std::fs::write(kit_dir.join("skills/webdev/SKILL.md"), "# claude\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/codex-only")).unwrap();
    std::fs::write(kit_dir.join("skills/codex-only/SKILL.md"), "# codex\n").unwrap();
    std::fs::write(
        kit_dir.join("kit.toml"),
        r#"[[skills]]
name = "notes"

[[skills]]
name = "webdev"
engines = ["claude"]

[[skills]]
name = "codex-only"
engines = ["codex"]

[[mcp]]
name = "context7"
transport = "stdio"
command = "npx"
args = ["-y", "@upstash/context7-mcp"]
env = { API_KEY = "ctx7-key" }

[[mcp]]
name = "search"
transport = "http"
url = "https://mcp.example.com/mcp"
headers = { Authorization = "Bearer mcp-token" }
"#,
    )
    .unwrap();

    // Env values in the profile and session layers must never reach the
    // authored config; the byte-exact assertion below proves it.
    ctx::profiles::save_env(
        dir.path(),
        "claude",
        "default",
        &ctx::profiles::ProfileEnv {
            env: BTreeMap::from([("ANTHROPIC_API_KEY".to_owned(), "sk-secret".to_owned())]),
            ..ctx::profiles::ProfileEnv::default()
        },
    )
    .unwrap();

    let mut config = config(dir.path());
    config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("9.9.9".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    let mut spec = spec_with_claude_profile("use the kit");
    spec.kit = Some("tools".to_owned());
    spec.env = BTreeMap::from([("APP_SESSION_TOKEN".to_owned(), "session-secret".to_owned())]);
    let sess = ctx.create_session(spec).await.unwrap();
    root_started(&sess).await;

    let engine_dir = dir
        .path()
        .join("sessions")
        .join(sess.id())
        .join("engine/claude");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("mcp.json")).unwrap(),
        "{\"mcpServers\":{\
         \"context7\":{\"args\":[\"-y\",\"@upstash/context7-mcp\"],\
         \"command\":\"npx\",\"env\":{\"API_KEY\":\"ctx7-key\"}},\
         \"search\":{\"headers\":{\"Authorization\":\"Bearer mcp-token\"},\
         \"type\":\"http\",\"url\":\"https://mcp.example.com/mcp\"}}}\n"
    );
    let plugin = engine_dir.join("kit-plugins/tools");
    assert_eq!(
        std::fs::read_to_string(plugin.join(".claude-plugin/plugin.json")).unwrap(),
        "{\"name\":\"tools\"}\n"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/notes/references/deep.md")).unwrap(),
        "deep\n"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/webdev/SKILL.md")).unwrap(),
        "# claude\n"
    );
    assert!(
        !plugin.join("skills/codex-only").exists(),
        "a codex-only skill must not materialize into the claude plugin"
    );
}

#[tokio::test]
async fn claude_sessions_write_no_session_files() {
    let dir = tempfile::tempdir().unwrap();
    seed_cache_entry(dir.path(), "9.9.9");
    let mut config = config(dir.path());
    config.engines.insert(
        "claude".to_owned(),
        ctx::config::EngineConfig {
            default_model: None,
            version: Some("9.9.9".to_owned()),
            ..ctx::config::EngineConfig::default()
        },
    );
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    let sess = ctx
        .create_session(spec_with_claude_profile("write nothing"))
        .await
        .unwrap();
    root_started(&sess).await;

    // The engine-state dirs hold only the pre-created shadow targets;
    // neither claude nor the fake engine authors session files.
    for engine in ["claude", "fake"] {
        let engine_dir = dir
            .path()
            .join("sessions")
            .join(sess.id())
            .join("engine")
            .join(engine);
        let mut files: Vec<String> = std::fs::read_dir(&engine_dir)
            .unwrap()
            .map(|e| e.unwrap())
            .filter(|e| !e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        let mut expected: Vec<String> = ctx
            .manager()
            .engine(engine)
            .unwrap()
            .shadow_entries()
            .iter()
            .filter(|e| e.kind == ctx::engine::ShadowKind::File)
            .map(|e| e.name.to_owned())
            .collect();
        expected.sort();
        assert_eq!(files, expected, "engine {engine}");
    }
}

/// A directory or file with its mode, or a symlink with its target.
#[derive(Debug, PartialEq)]
enum Node {
    Dir(String),
    File(String),
    Link(PathBuf),
}

/// Adds `path` and everything below it, keyed by the path below `root`.
fn tree(root: &Path, path: &Path, into: &mut BTreeMap<PathBuf, Node>) {
    let meta = std::fs::symlink_metadata(path).unwrap();
    let mode = format!("{:04o}", meta.permissions().mode() & 0o7777);
    let node = if meta.is_symlink() {
        Node::Link(std::fs::read_link(path).unwrap())
    } else if meta.is_dir() {
        for entry in std::fs::read_dir(path).unwrap() {
            tree(root, &entry.unwrap().path(), into);
        }
        Node::Dir(mode)
    } else {
        Node::File(mode)
    };
    into.insert(path.strip_prefix(root).unwrap().to_owned(), node);
}

/// The entries an engine shadows beyond those of the release state.
const SHADOWED_SINCE: [(&str, ctx::engine::ShadowEntry); 10] = [
    ("claude", ctx::engine::ShadowEntry::dir("debug")),
    ("claude", ctx::engine::ShadowEntry::dir("plans")),
    ("claude", ctx::engine::ShadowEntry::dir("plugins")),
    ("claude", ctx::engine::ShadowEntry::dir("rm-guard")),
    (
        "codex",
        ctx::engine::ShadowEntry::file("turn_metadata_1.sqlite"),
    ),
    (
        "opencode",
        ctx::engine::ShadowEntry::dir(".local/share/opencode/shell"),
    ),
    (
        "opencode",
        ctx::engine::ShadowEntry::dir(".local/share/opencode/blobs"),
    ),
    (
        "opencode",
        ctx::engine::ShadowEntry::dir(".local/share/opencode/artifacts"),
    ),
    (
        "opencode",
        ctx::engine::ShadowEntry::dir(".local/share/opencode/scratch"),
    ),
    (
        "opencode",
        ctx::engine::ShadowEntry::dir(".local/share/opencode/files"),
    ),
];

#[tokio::test]
async fn new_profiles_and_sessions_have_the_release_layout() {
    // The stored modes are the ones this umask leaves.
    nix::sys::stat::umask(nix::sys::stat::Mode::from_bits_truncate(0o022));
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    let mut spec = spec("lay out the directories");
    for (_, engine, _) in ENGINE_SESSIONS {
        spec.profiles
            .insert(engine.to_owned(), "default".to_owned());
    }
    // No channel serves the fake engine's pin, so the create stops right
    // after the store laid the session out and no engine file lands in it.
    seed_engine_cache(dir.path(), "claude", "9.9.9", &[]);
    seed_engine_cache(dir.path(), "codex", "9.9.9", &["codex-code-mode-host"]);
    for engine in ["claude", "codex", "fake"] {
        config.engines.insert(
            engine.to_owned(),
            EngineConfig {
                version: Some("9.9.9".to_owned()),
                ..EngineConfig::default()
            },
        );
    }
    let ctx = Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(SLOW_SCRIPT)))
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    ctx.create_session(spec).await.err().unwrap();

    let release = layout();
    for (sid, engine, _) in ENGINE_SESSIONS {
        let profile = Path::new("profiles").join(engine).join("default");
        let stored = Path::new("sessions").join(sid).join("engine").join(engine);
        let mut planted: BTreeMap<PathBuf, Node> = release
            .dirs
            .iter()
            .filter_map(|(path, mode)| {
                let name = path.strip_prefix(&profile).ok()?;
                Some((name.to_owned(), Node::Dir(mode.clone())))
            })
            .collect();
        let mut targets = BTreeMap::new();
        let added = SHADOWED_SINCE
            .iter()
            .filter(|(owner, _)| *owner == engine)
            .map(|(_, entry)| {
                let target = Path::new("/ctx/engine").join(engine).join(entry.name);
                (profile.join(entry.name), target, Some(entry.kind))
            });
        for (link, target, added_kind) in release
            .links
            .clone()
            .into_iter()
            .map(|(link, target)| (link, target, None))
            .chain(added)
        {
            let Ok(name) = link.strip_prefix(&profile) else {
                continue;
            };
            planted.insert(name.to_owned(), Node::Link(target));
            // The release state leaves out the empty file targets, and two
            // engines tightened their `sessions` directory as they ran.
            let node = match (added_kind, release.dirs.get(&stored.join(name))) {
                (Some(ctx::engine::ShadowKind::Dir), _) => Node::Dir("0755".to_owned()),
                (Some(ctx::engine::ShadowKind::File), _) | (None, None) => {
                    Node::File("0644".to_owned())
                }
                (None, Some(_)) if name == Path::new("sessions") => Node::Dir("0755".to_owned()),
                (None, Some(mode)) => Node::Dir(mode.clone()),
            };
            targets.insert(name.to_owned(), node);
            for parent in name.ancestors().skip(1) {
                targets.insert(parent.to_owned(), Node::Dir("0755".to_owned()));
            }
        }

        let mut found = BTreeMap::new();
        let root = dir.path().join(&profile);
        tree(&root, &root, &mut found);
        assert_eq!(found, planted, "{engine} profile");
        let mut found = BTreeMap::new();
        let root = dir.path().join("sessions/s1/engine").join(engine);
        tree(&root, &root, &mut found);
        assert_eq!(found, targets, "{engine} session state");
    }
}

#[tokio::test]
async fn an_unregistered_engine_gets_a_bare_profile_and_the_unknown_engine_error() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;
    let mut spec = spec("run nowhere");
    spec.profiles
        .insert("nope".to_owned(), "default".to_owned());

    // Beside a registered engine it is only a profile and a state dir.
    let sess = ctx.create_session(spec.clone()).await.unwrap();
    let state = dir.path().join("sessions").join(sess.id());
    for bare in [
        dir.path().join("profiles/nope/default"),
        state.join("engine/nope"),
    ] {
        assert_eq!(std::fs::read_dir(bare).unwrap().count(), 0);
    }

    spec.engine = "nope".to_owned();
    let err = ctx.create_session(spec).await.err().unwrap();
    assert!(
        matches!(
            &err,
            CtxError::Session(SessionError::UnknownEngine { engine }) if engine == "nope"
        ),
        "got {err}"
    );
}

#[tokio::test]
async fn engine_usage_answers_through_the_registered_adapter() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = build_ctx(dir.path(), &driver).await;

    // The fake engine reports an empty, unnormalized detail payload.
    let usage = ctx.engine_usage("fake", "default").await.unwrap();
    assert_eq!(usage.detail, Value::Null);

    let err = ctx.engine_usage("nope", "default").await.unwrap_err();
    assert!(
        matches!(
            err,
            CtxError::Session(SessionError::UnknownEngine { ref engine }) if engine == "nope"
        ),
        "unexpected error {err:?}"
    );
}

/// Runs a scene, then a day with the clock running ahead whenever nothing
/// else is to do, and returns how often timers woke the runtime in it, with
/// wakeups less than 100 ms apart counted once. The timer wheel also wakes
/// it on the way to a timer that is far ahead, so the number only means
/// something beside that of another scene. Timers that fire together share
/// a wakeup, so the number of tasks alive at the end comes with it.
fn idle_day<T>(scene: impl AsyncFnOnce() -> T) -> (usize, usize) {
    let wakeups = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&wakeups);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_unpark(move || seen.lock().unwrap().push(tokio::time::Instant::now()))
        .build()
        .unwrap();
    runtime.block_on(async {
        let _running = scene().await;
        tokio::time::pause();
        let started = tokio::time::Instant::now();
        tokio::time::sleep(Duration::from_hours(24)).await;
        let mut seen = wakeups.lock().unwrap().clone();
        seen.retain(|at| *at > started);
        seen.dedup_by(|at, last| *at - *last < Duration::from_millis(100));
        let tasks = tokio::runtime::Handle::current().metrics();
        (seen.len(), tasks.num_alive_tasks())
    })
}

#[test]
fn idle_daemon_adds_no_timers() {
    // The usage poll.
    let (known, _) = idle_day(async || {
        tokio::spawn(async {
            loop {
                tokio::time::sleep(Duration::from_mins(5)).await;
            }
        });
    });
    let (daemon, tasks) = idle_day(async || {
        let dir = tempfile::tempdir().unwrap();
        let driver = Arc::new(FakeDriver::new());
        let ctx = build_ctx(dir.path(), &driver).await;
        // The reaper's own wakeups would hide others.
        assert_eq!(ReaperConfig::default().poll, Duration::from_secs(30));
        let config = ReaperConfig {
            poll: Duration::from_hours(48),
            ..ReaperConfig::default()
        };
        // Timers from here on are out of step with the usage poll.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let reaper = IdleReaper::spawn(ctx.manager(), ctx.registry(), config);
        let session = ctx.create_session(spec("one turn")).await.unwrap();
        let mut events = session.events();
        wait_event(&mut events, |event| match event {
            Event::SessionState(s) if s.state == SessionState::Completed => Some(()),
            _ => None,
        })
        .await;
        (dir, ctx, reaper, session, events)
    });
    // An hourly timer would add at least 24. The wheel's share depends a
    // little on when each timer started.
    assert!(
        known > 288 && daemon.abs_diff(known) < 10,
        "{daemon} wakeups, {known} known"
    );
    // The usage poll, the reaper, the session, its helper socket and its
    // egress proxy.
    assert_eq!(tasks, 5);
}
