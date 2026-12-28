//! Live opencode adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real opencode turns in
//! a sandbox on an env-kind profile, the parser normalizes the streams,
//! a second turn resumes the harvested engine session, a turn on a
//! reasoning-capable model streams reasoning, a mid-turn kill leaves
//! the stream unclassified for the truncation machinery without
//! wedging the session, and the command guard refuses a protected `rm`
//! from the engine's own shell tool. Two sessions driven through the
//! crate API cover an engine killed mid-turn, whose retry keeps the
//! history, and a background command that ends with its turn. One test
//! is not ignored and needs neither a daemon nor a key: the guard check
//! can start.
//!
//! Run explicitly (needs `OPENROUTER_API_KEY` in the test process env
//! and the sandbox image build context):
//! `OPENROUTER_API_KEY=... \
//!  cargo test -p ctx --test opencode_live -- --ignored --test-threads 1`
//! With `OPENROUTER_BASE_URL` set as well, opencode turns go to that URL.
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails. The
//! key value lands only in the profile's host-side env file and the
//! exec env; it is never printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::assert_matches;
use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::fake::FakeEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd, TurnSpec};
use ctx::sandbox::{DockerDriver, ExecStream, SandboxDriver, SandboxId};
use ctx::store::FsStore;
use ctx::wire::{Event, SessionState};
use ctx::{Ctx, CtxError, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/guard.rs"]
mod common_guard;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary reads only part of the scaffold's state"
)]
mod common_live;
#[path = "common/opencode.rs"]
mod common_opencode;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_ctx_live::{live_ctx, session_over};
use common_events::completions;
use common_live::{
    LiveEngine, LiveSession, RECALL_PROMPT, build_test_image, profile_env, run_turn_env,
    seed_state, wait_until, with_live_session,
};
use common_opencode::{
    assert_no_leftover, assert_no_leftover_processes, author_session_files, container_processes,
    sh, turn_spec,
};

const MARKER_PROMPT: &str = "Use your write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const SLEEP_PROMPT: &str = "Use your shell tool to run exactly this single command: \
    touch /workspace/started && sleep 30\nThen reply with exactly: done";

const REASONING_PROMPT: &str = "Reply with the single word OK. Do not use any tools.";

/// The pin model emits no reasoning parts and takes no effort, so the
/// reasoning test's single tool-free turn runs on this model.
const REASONING_MODEL: &str = "openrouter/openai/gpt-oss-120b";

/// Asserts the marker file landed in the host workspace and the
/// engine's sqlite store traveled the profile's shadow symlinks into
/// session-owned state.
fn assert_state_landed(live: &LiveSession) {
    let session = live.state.path().join("sessions").join(&live.sid);
    let content = fs::read_to_string(session.join("workspace/marker.txt"))
        .expect("the file lands in the host workspace");
    assert_eq!(content.trim(), "ctx-live-check");

    let db = session.join("engine/opencode/.local/share/opencode/opencode.db");
    assert!(
        fs::metadata(&db).unwrap().len() > 0,
        "the engine's sqlite store lands in session-owned state"
    );
    let link =
        fs::symlink_metadata(live.profile_dir.join(".local/share/opencode/opencode.db")).unwrap();
    assert!(
        link.file_type().is_symlink(),
        "the profile's db entry should still be a symlink"
    );
}

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn adapter_turns_run_tools_and_resume_in_the_sandbox() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), MARKER_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let (events, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(None, MARKER_PROMPT),
            &auth,
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = outcome
            .engine_session
            .expect("the stream should carry the engine session id");
        let usage = outcome.usage.expect("step_finish should settle the usage");
        assert!(
            usage.input_tokens > 0,
            "input tokens are counted: {usage:?}"
        );
        assert!(
            usage.output_tokens > 0,
            "output tokens are counted: {usage:?}"
        );
        let cost = usage.cost_usd.expect("opencode reports cost");
        assert!(cost > 0.0, "a paid turn costs money: {usage:?}");

        let text = events.iter().any(
            |e| matches!(e, Event::AgentText(t) if t.r#final == Some(true) && !t.text.is_empty()),
        );
        assert!(text, "a final agent.text arrives; events: {events:?}");

        let started: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::ToolStarted(t) => Some(t),
                _ => None,
            })
            .collect();
        assert!(
            !started.is_empty(),
            "the turn should run a native tool; events: {events:?}"
        );
        let normalized = ["write", "edit", "bash", "read"];
        for tool in &started {
            assert!(
                normalized.contains(&tool.tool.as_str()),
                "tool names normalize: {}",
                tool.tool
            );
        }
        let paired = started.iter().any(|start| {
            events.iter().any(|e| match e {
                Event::ToolFinished(finish) => finish.call_id == start.call_id && finish.ok,
                _ => false,
            })
        });
        assert!(paired, "a tool.started pairs with an ok tool.finished");

        assert_state_landed(live);

        eprintln!(
            "turn 1 ok: session {session}, {} tool calls, {} in / {} out tokens, {cost} USD",
            started.len(),
            usage.input_tokens,
            usage.output_tokens
        );

        let recall = format!("{RECALL_PROMPT} Do not use any tools.");
        let (_, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(Some(&session), &recall),
            &auth,
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 2 succeeds");
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn re-emits the same engine session id"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains("marker.txt"),
            "the resumed turn remembers the file: {answer}"
        );
        eprintln!("turn 2 ok: answer {answer:?}");
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A turn on a reasoning model at a named effort, which `run` carries in
/// the model argument, completes and streams its reasoning.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_reasoning_model_turn_streams_reasoning_events() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), REASONING_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let spec = TurnSpec {
            model: REASONING_MODEL.to_owned(),
            effort: Some("low".to_owned()),
            ..turn_spec(None, REASONING_PROMPT)
        };
        let (events, outcome) =
            run_turn_env(&live.driver, &live.sandbox, &engine, &spec, &auth).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "the turn succeeds");
        let summaries: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentReasoning(r) => Some(r.summary.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !summaries.is_empty(),
            "the default exec carries --thinking, so a reasoning model streams \
             agent.reasoning; events: {events:?}"
        );
        let usage = outcome.usage.expect("step_finish should settle the usage");
        assert!(
            usage.output_tokens > 0,
            "output tokens carry the reasoning fold: {usage:?}"
        );
        eprintln!(
            "reasoning ok: {} summaries, {} in / {} out tokens",
            summaries.len(),
            usage.input_tokens,
            usage.output_tokens
        );
    })
    .await;
    assert_no_leftover(&sid).await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_kill_mid_turn_leaves_truncation_and_the_session_resumes() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), SLEEP_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let mut exec = engine.turn_command(&turn_spec(None, SLEEP_PROMPT));
        if let ExecSpec::Sandbox { env, .. } = &mut exec {
            env.extend(auth.iter().cloned());
        }
        let mut handle = live
            .driver
            .exec(&live.sandbox, &exec)
            .await
            .expect("the turn exec should start");

        // A tool_use line appears only after the tool finished, so the
        // stream cannot announce the running command; the command's own
        // touch in the host-mounted workspace proves the kill lands
        // mid-sleep.
        let started = live
            .state
            .path()
            .join("sessions")
            .join(&live.sid)
            .join("workspace/started");
        let deadline = tokio::time::Instant::now() + Duration::from_mins(5);
        while !started.exists() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the turn never announced the command through the workspace"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        handle.kill().await;
        let mut stdout = Vec::new();
        while let Ok(Some(chunk)) = handle.next_chunk().await {
            if chunk.stream == ExecStream::Stdout {
                stdout.extend(chunk.bytes);
            }
        }
        let code = handle.wait().await.expect("the exit code should report");
        assert_ne!(code, 0, "a killed turn does not exit clean");

        let stdout = String::from_utf8_lossy(&stdout);
        let mut parser = engine.parser();
        for line in stdout.lines() {
            parser.feed_line(line);
        }
        let outcome = parser.finish();
        assert_eq!(
            outcome.end, None,
            "a stream truncated mid-turn stays unclassified for the \
             interrupt and engine-death machinery; stdout: {stdout}"
        );
        let session = outcome
            .engine_session
            .expect("the first stream line harvested the engine session id before the kill");
        eprintln!("kill ok: exit {code}, session {session}");

        // The killed session resumes: the sqlite state survived, so the
        // turn settles by truncation without wedging the session.
        let (_, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(
                Some(&session),
                "Do not use any tools. Reply with exactly: ok",
            ),
            &auth,
        )
        .await;
        assert_eq!(
            outcome.end,
            Some(TurnEnd::Completed),
            "a turn on the killed session completes"
        );
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn keeps the engine session"
        );
        eprintln!(
            "resume after kill ok: answer {:?}",
            outcome.final_text.unwrap_or_default()
        );
    })
    .await;
    assert_no_leftover(&sid).await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn the_guard_refuses_a_protected_rm_live() {
    common_guard::assert_guard_refuses_live(&LiveEngine::opencode(), None).await;
}

/// The builder refuses the guard on an engine that does not declare it
/// verified, and the live check of that engine gets its ctx all the same.
#[tokio::test]
async fn the_live_guard_check_starts_on_an_engine_the_builder_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let unverified: Arc<dyn Engine> = Arc::new(FakeEngine::new(""));
    let refused = Ctx::builder()
        .config(common_guard::guard_config(dir.path(), "fake"))
        .engine(Arc::clone(&unverified))
        .build()
        .await
        .err()
        .unwrap();
    let expected = "[engines.fake] dangerous_commands = \"guard\" is not supported on fake";
    assert_matches!(refused, CtxError::Config { detail } if detail == expected);
    common_guard::guarded_ctx(dir.path(), unverified).await;
}

/// How long one stage of a crate-driven session may take; every stage is
/// at most two cheap-model turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const CRASH_NAME: &str = "amber-falcon-9";

/// Asks for a project name: the content filter in front of the pin model
/// blocks a prompt to remember a codeword.
const CRASH_SETUP_PROMPT: &str = "The project in this session is named amber-falcon-9. Keep \
    the name in mind.\nDo not use any tools. Reply with exactly: noted";

const CRASH_SLEEP_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 60\n\
    After it finishes or is cut short, end this task with a reply that is only the project's \
    name from earlier in this session.";

const BG_DEV_SERVER_PROMPT: &str = "Use your shell tool exactly once, with background set to \
    true, to run exactly this command: touch /workspace/bg-started && sleep 60\nDo not wait \
    for it to finish and do not stop it. Immediately reply with exactly: ready";

/// The pid of the engine process ctx started, once `sleep 60` runs under
/// it. The engine's own server and terminal helper are its children.
async fn engine_pid_with_sleep(driver: &DockerDriver, sandbox: &SandboxId) -> u32 {
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    loop {
        let processes = container_processes(driver, sandbox).await;
        let sleeping = processes.iter().any(|(_, cmd)| cmd.contains("sleep 60"));
        let engine = processes.iter().find(|(_, cmd)| {
            let mut words = cmd.split_whitespace();
            words.next().is_some_and(|bin| bin.ends_with("/opencode"))
                && matches!(words.next(), Some("acp" | "run"))
        });
        if let (true, Some((pid, _))) = (sleeping, engine) {
            return *pid;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "sleep 60 never ran under the engine; saw: {processes:?}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Copies the session's raw turn files into `CTX_LIVE_CAPTURE_DIR` under
/// `prefix`, when set.
fn capture_all_raw(state_dir: &Path, sid: &str, prefix: &str) {
    let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR").map(PathBuf::from) else {
        return;
    };
    fs::create_dir_all(&capture).unwrap();
    let raw = state_dir.join("sessions").join(sid).join("raw");
    for entry in fs::read_dir(raw).unwrap() {
        let entry = entry.unwrap();
        let name = format!("{prefix}-{}", entry.file_name().to_string_lossy());
        fs::copy(entry.path(), capture.join(name)).unwrap();
    }
}

/// Runs the body on a session of the pin model, driven through the crate
/// API, then captures its raw streams and destroys its sandbox, even when
/// the body panics.
async fn with_crate_session(
    prompt: &str,
    capture: &str,
    body: impl AsyncFnOnce(&ctx::Session, &FsStore, &DockerDriver, &SandboxId),
) {
    build_test_image().await;
    let engine = LiveEngine::opencode();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let ctx = live_ctx(&state_dir, None).await;
    let sess = ctx
        .create_session(SessionSpec {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            prompt: prompt.to_owned(),
            profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live opencode session {sid} created for {capture}");
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completions(events) >= 1 || session_over(events)
        })
        .await;
        let sandbox = ctx
            .registry()
            .binding(&sid)
            .expect("the session holds its sandbox until it is killed");
        body(&sess, &reads, &driver, &sandbox).await;
    })
    .catch_unwind()
    .await;
    let killed = sess.kill().await;
    capture_all_raw(&state_dir, &sid, capture);
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// The latest `session.result` text.
fn last_result(events: &[Event]) -> &str {
    events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.as_str()),
            _ => None,
        })
        .expect("the completed session leaves a session.result")
}

/// The number of engine deaths on the log.
fn deaths(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::EngineDied(_)))
        .count()
}

/// The first turn leaves a name in the conversation. The second runs
/// `sleep 60` and has its engine process killed with SIGKILL: ctx records
/// one death, retries with one continuation nudge, and the answer recalls
/// the name. Nothing of the killed turn runs on.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_killed_opencode_turn_retries_with_nudge_and_keeps_history() {
    with_crate_session(
        CRASH_SETUP_PROMPT,
        "crash-retry",
        async |sess, reads, driver, sandbox| {
            sess.send(CRASH_SLEEP_PROMPT).await.unwrap();
            let pid = engine_pid_with_sleep(driver, sandbox).await;
            let kill = sh(&format!("kill -9 {pid}"));
            let (code, _, stderr) = common_exec::run(driver, sandbox, &kill).await;
            assert_eq!(code, 0, "kill -9 {pid} failed: {stderr}");
            eprintln!("killed engine pid {pid} mid-turn");

            let events = wait_until(reads, sess.id(), STAGE_WAIT, |events| {
                completions(events) >= 2
                    || events.iter().any(
                        |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed),
                    )
            })
            .await;
            assert_eq!(completions(&events), 2, "the retry completes: {events:#?}");
            assert_eq!(deaths(&events), 1, "one death: {events:#?}");
            let nudges: Vec<bool> = events
                .iter()
                .filter_map(|e| match e {
                    Event::TurnStarted(t) => Some(t.nudge),
                    _ => None,
                })
                .collect();
            assert_eq!(
                nudges,
                [false, false, true],
                "the setup turn, the killed turn, one nudge"
            );
            let answer = last_result(&events);
            assert!(
                answer.contains(CRASH_NAME),
                "the retry recalls the name: {answer:?}"
            );
            assert_no_leftover_processes(driver, sandbox).await;
            eprintln!("crash retry ok: answer {answer:?}");
        },
    )
    .await;
}

/// The number of commands the turn-end log says were stopped.
fn stopped_commands(events: &[Event]) -> Option<usize> {
    events.iter().find_map(|e| match e {
        Event::Log(log) if log.level == "info" => {
            let (_, count) = log.message.split_once("commands stopped with it: ")?;
            count.trim().parse().ok()
        }
        _ => None,
    })
}

/// A turn that starts a `background: true` command and answers completes
/// after the grace. The log counts the stopped command, no death is
/// recorded, and neither the command nor the engine runs on.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_opencode_background_dev_server_dies_at_turn_end_live() {
    with_crate_session(
        BG_DEV_SERVER_PROMPT,
        "bg-dev-server",
        async |sess, reads, driver, sandbox| {
            let events = wait_until(reads, sess.id(), STAGE_WAIT, session_over).await;
            assert_eq!(completions(&events), 1, "the turn completes: {events:#?}");
            assert_eq!(deaths(&events), 0, "no death: {events:#?}");
            let started = sh("test -e /workspace/bg-started");
            let (code, _, _) = common_exec::run(driver, sandbox, &started).await;
            assert_eq!(code, 0, "the background command started: {events:#?}");
            let stopped = stopped_commands(&events);
            assert!(
                stopped.is_some_and(|count| count >= 1),
                "the log counts the stopped command: {events:#?}"
            );
            assert_no_leftover_processes(driver, sandbox).await;
            eprintln!(
                "bg dev server ok: stopped {stopped:?}, answer {:?}",
                last_result(&events)
            );
        },
    )
    .await;
}
