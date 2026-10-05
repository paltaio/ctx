//! Live grok adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real grok turns in a
//! sandbox on the locked composed argv, the parser normalizes the
//! streams, a second turn resumes the minted session, a mid-turn kill
//! leaves the stream unclassified for the truncation machinery without
//! wedging the session, and an env-kind twin settles cost on the API
//! key alone.
//!
//! Run explicitly (the oauth test needs `GROK_LIVE_AUTH_FILE` naming a
//! dedicated ctx-owned grok `auth.json` - never a user's own login: a
//! grok refresh rotates both tokens, so a copied user credential forks
//! a live token family - the env twin needs `XAI_API_KEY`, and both
//! need the sandbox image build context):
//! `GROK_LIVE_AUTH_FILE=... XAI_API_KEY=... \
//!  cargo test -p ctx --test grok_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus
//! a `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials move as opaque bytes - into the profile before the run
//! and, when a refresh rotated them, back over the env-named source
//! after it - and are never read or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "test progress and observations go to the test log"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::engine::grok::GrokEngine;
use ctx::engine::{Engine, TurnEnd};
use ctx::sandbox::{ExecStream, SandboxDriver};
use ctx::wire::Event;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/grok.rs"]
mod common_grok;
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
use common_grok::{
    MARKER_PROMPT, assert_config_inoculated, assert_marker_landed, assert_no_leftover,
    author_session_files, engine_state, run_grok_turn, turn_spec, write_turn_files,
};
use common_live::{LiveEngine, LiveSession, RECALL_PROMPT, profile_env, with_live_session};

const SLEEP_PROMPT: &str = "Use your terminal tool to run exactly this single command: \
    touch /workspace/started && sleep 30\nThen reply with exactly: done";

/// The `prompt_*.txt` files under a directory tree.
fn spill_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(spill_files(&path));
        } else if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.starts_with("prompt_") && name.ends_with(".txt")
        }) {
            found.push(path);
        }
    }
    found
}

/// Asserts `--verbatim` held the prompt inline: no turn spilled a
/// `prompts/prompt_0.txt` into the engine's session dir.
fn assert_no_prompt_spill(live: &LiveSession) {
    let spills = spill_files(&engine_state(live).join("sessions"));
    assert!(spills.is_empty(), "the prompt spilled: {spills:?}");
}

/// Asserts the turn ran a native tool under normalized names with a
/// paired ok finish, returning the started-call count.
fn assert_tools_ran(events: &[Event]) -> usize {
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
    started.len()
}

/// Runs a resume turn that sleeps in the terminal tool, kills it
/// mid-sleep, and asserts the truncated stream stays unclassified for
/// the interrupt and engine-death machinery.
async fn kill_mid_turn(live: &LiveSession, engine: &GrokEngine, session: &str) {
    let sleep_spec = turn_spec(Some(session), SLEEP_PROMPT);
    write_turn_files(live, engine, &sleep_spec);
    let exec = engine.turn_command(&sleep_spec);
    let mut handle = live
        .driver
        .exec(&live.sandbox, &exec)
        .await
        .expect("the turn exec should start");

    // The command's own touch in the host-mounted workspace proves the
    // kill lands mid-sleep, independent of when the stream announces
    // the tool call.
    let started_file = live
        .state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("workspace/started");
    let deadline = tokio::time::Instant::now() + Duration::from_mins(5);
    while !started_file.exists() {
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
    let mut parser = engine.turn_parser(&sleep_spec);
    for line in stdout.lines() {
        parser.feed_line(line);
    }
    let outcome = parser.finish();
    assert_eq!(
        outcome.end, None,
        "a stream truncated mid-turn stays unclassified for the \
         interrupt and engine-death machinery; stdout: {stdout}"
    );
    eprintln!("kill ok: exit {code}");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and a GROK_LIVE_AUTH_FILE credential"]
async fn oauth_turns_run_tools_resume_and_survive_a_kill() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok(), MARKER_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let (events, occupancy, outcome) =
            run_grok_turn(live, &engine, &turn_spec(None, MARKER_PROMPT), &[]).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = outcome
            .engine_session
            .expect("end.sessionId should settle the engine session");
        let usage = outcome.usage.expect("end.usage should settle the usage");
        assert!(
            usage.input_tokens > 0,
            "input tokens are counted: {usage:?}"
        );
        assert!(
            usage.output_tokens > 0,
            "output tokens are counted: {usage:?}"
        );
        let occupancy = occupancy.expect("a usage line should snapshot occupancy");
        assert!(occupancy > 0, "occupancy counts the conversation");

        assert_marker_landed(live, &events);
        let tool_calls = assert_tools_ran(&events);

        // The locked composed argv held: the stream produced the
        // normalized families asserted above, and the prompt stayed
        // inline and unwrapped instead of spilling to a session-dir
        // file.
        assert_config_inoculated(live, &engine);
        assert_no_prompt_spill(live);

        eprintln!(
            "turn 1 ok: session {session}, {tool_calls} tool calls, \
             {} in / {} out tokens, occupancy {occupancy}",
            usage.input_tokens, usage.output_tokens
        );

        let recall = format!("{RECALL_PROMPT} Do not use any tools.");
        let (_, _, outcome) =
            run_grok_turn(live, &engine, &turn_spec(Some(&session), &recall), &[]).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 2 succeeds");
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn keeps the engine session"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains("marker.txt"),
            "the resumed turn remembers the file: {answer}"
        );
        eprintln!("turn 2 ok: answer {answer:?}");

        kill_mid_turn(live, &engine, &session).await;

        // The killed session resumes on the same minted id: the state
        // survived, so the turn settles by truncation without wedging
        // the session.
        let (_, _, outcome) = run_grok_turn(
            live,
            &engine,
            &turn_spec(
                Some(&session),
                "Do not use any tools. Reply with exactly: ok",
            ),
            &[],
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
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn env_kind_turns_settle_cost_on_the_api_key_alone() {
    if std::env::var_os("XAI_API_KEY").is_none() {
        eprintln!("skipping the env-kind grok test: XAI_API_KEY is not in the test process env");
        return;
    }
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), MARKER_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());
        let (events, occupancy, outcome) =
            run_grok_turn(live, &engine, &turn_spec(None, MARKER_PROMPT), &auth).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = outcome
            .engine_session
            .expect("end.sessionId should settle the engine session");
        let usage = outcome.usage.expect("end.usage should settle the usage");
        assert!(
            usage.input_tokens > 0,
            "input tokens are counted: {usage:?}"
        );
        assert!(
            usage.output_tokens > 0,
            "output tokens are counted: {usage:?}"
        );
        let cost = usage.cost_usd.expect("grok reports cost on the env kind");
        assert!(cost > 0.0, "a paid turn costs money: {usage:?}");
        assert!(
            occupancy.unwrap_or(0) > 0,
            "a usage line should snapshot occupancy"
        );

        assert_marker_landed(live, &events);

        eprintln!(
            "turn 1 ok: session {session}, {} in / {} out tokens, {cost} USD",
            usage.input_tokens, usage.output_tokens
        );

        let recall = format!("{RECALL_PROMPT} Do not use any tools.");
        let (_, _, outcome) =
            run_grok_turn(live, &engine, &turn_spec(Some(&session), &recall), &auth).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 2 succeeds");
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn keeps the engine session"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains("marker.txt"),
            "the resumed turn remembers the file: {answer}"
        );
        let usage = outcome.usage.expect("end.usage should settle the usage");
        assert!(
            usage.cost_usd.is_some_and(|cost| cost > 0.0),
            "the resumed turn settles cost too: {usage:?}"
        );
        eprintln!("turn 2 ok: answer {answer:?}");
    })
    .await;
    assert_no_leftover(&sid).await;
}

#[tokio::test]
#[ignore = "fails at build until the grok adapter declares the guard verified: the replayed \
            shell snapshot puts the guard dir after /usr/bin on PATH"]
async fn the_guard_refuses_a_protected_rm_live() {
    common_guard::assert_guard_refuses_live(&LiveEngine::grok_env(), Some("low")).await;
}
