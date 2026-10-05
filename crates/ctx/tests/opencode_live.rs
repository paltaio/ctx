//! Live opencode adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real opencode turns in
//! a sandbox on an env-kind profile, the parser normalizes the streams,
//! a second turn resumes the harvested engine session, a turn on a
//! reasoning-capable model streams reasoning, a mid-turn kill leaves
//! the stream unclassified for the truncation machinery without
//! wedging the session, and the command guard refuses a protected `rm`
//! from the engine's own shell tool.
//!
//! Run explicitly (needs `OPENROUTER_API_KEY` in the test process env
//! and the sandbox image build context):
//! `OPENROUTER_API_KEY=... \
//!  cargo test -p ctx --test opencode_live -- --ignored --test-threads 1`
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

use std::fs;
use std::time::Duration;

use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd, TurnSpec};
use ctx::sandbox::{DockerDriver, ExecStream, SESSION_LABEL, SandboxDriver};
use ctx::wire::Event;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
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
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_live::{
    LiveEngine, LiveSession, RECALL_PROMPT, profile_env, run_turn_env, with_live_session,
};

const MARKER_PROMPT: &str = "Use your write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const SLEEP_PROMPT: &str = "Use your bash tool to run exactly this single command: \
    touch /workspace/started && sleep 30\nThen reply with exactly: done";

const REASONING_PROMPT: &str = "Reply with the single word OK. Do not use any tools.";

/// The one model live opencode turns run besides the pin: the pin
/// model emits no reasoning parts, so the reasoning test's single
/// tool-free turn runs on this reasoning-capable one.
const REASONING_MODEL: &str = "openrouter/openai/gpt-oss-120b";

fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    turn_spec_on(LiveEngine::opencode().model, engine_session, prompt)
}

fn turn_spec_on(model: &str, engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: model.to_owned(),
        effort: None,
        max_turns: None,
        max_budget_usd: None,
        tool_timeout_s: 120,
        prologue: None,
        system_prompt_extra: None,
        tools: None,
        settings: None,
        kit: None,
        watched: false,
        carry: None,
        usage_baseline: None,
        native_ask: false,
    }
}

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

/// Asserts no container of the session survives the run.
async fn assert_no_leftover(sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let leftover = driver
        .list(&[format!("{SESSION_LABEL}={sid}")])
        .await
        .expect("the labeled containers should list");
    let ids: Vec<&str> = leftover.iter().map(|info| info.id.as_str()).collect();
    assert!(ids.is_empty(), "containers leaked: {ids:?}");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn adapter_turns_run_tools_and_resume_in_the_sandbox() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), MARKER_PROMPT, async |live| {
        sid = live.sid.clone();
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

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_reasoning_model_turn_streams_reasoning_events() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), REASONING_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let (events, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec_on(REASONING_MODEL, None, REASONING_PROMPT),
            &auth,
        )
        .await;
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
