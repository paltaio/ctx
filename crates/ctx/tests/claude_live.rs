//! Live claude adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real claude turns in a
//! sandbox, the parser normalizes the streams, and a second turn resumes
//! the harvested engine session.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test claude_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials are copied as opaque bytes; their contents are never read
//! or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::fs;
use std::time::Duration;

use ctx::engine::claude::{ClaudeEngine, is_uuid};
use ctx::engine::{Engine, TurnEnd, TurnOutcome, TurnSpec};
use ctx::sandbox::{DockerDriver, SandboxId};
use ctx::wire::Event;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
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
use common_exec::run;
use common_live::{LiveEngine, with_live_session};

const MARKER_PROMPT: &str = "Use your Write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const RECALL_PROMPT: &str = "What is the name of the file you created in /workspace earlier in this session? \
    Reply with just the file name.";

fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        prompt: prompt.to_owned(),
        model: "haiku".to_owned(),
        effort: None,
        max_turns: None,
        max_budget_usd: None,
        prologue: None,
        steer_settings: None,
    }
}

/// Runs one adapter-built turn to completion and feeds its stream
/// through a fresh parser.
async fn run_turn(
    driver: &DockerDriver,
    id: &SandboxId,
    engine: &ClaudeEngine,
    spec: &TurnSpec,
) -> (Vec<Event>, TurnOutcome) {
    let exec = engine.turn_command(spec);
    let (code, stdout, stderr) =
        tokio::time::timeout(Duration::from_mins(5), run(driver, id, &exec))
            .await
            .expect("the claude turn should finish within five minutes");
    assert_eq!(code, 0, "claude should exit 0; stderr: {stderr}");
    let mut parser = engine.parser();
    let mut events = Vec::new();
    for line in stdout.lines() {
        events.extend(parser.feed_line(line));
    }
    (events, parser.finish())
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn adapter_turns_run_tools_and_resume_in_the_sandbox() {
    with_live_session(&LiveEngine::claude(), MARKER_PROMPT, async |live| {
        let engine = ClaudeEngine::new();
        let (events, outcome) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(None, MARKER_PROMPT),
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = outcome
            .engine_session
            .expect("the stream should carry the session id");
        assert!(is_uuid(&session), "the harvested id is a UUID: {session}");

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
        let normalized = ["bash", "read", "write", "edit", "glob", "grep"];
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

        let marker = live
            .state
            .path()
            .join("sessions")
            .join(&live.sid)
            .join("workspace/marker.txt");
        let content = fs::read_to_string(&marker).expect("the file lands in the host workspace");
        assert_eq!(content.trim(), "ctx-live-check");

        eprintln!("turn 1 ok: session {session}, {} tool calls", started.len());

        let (_, outcome) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(Some(&session), RECALL_PROMPT),
        )
        .await;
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
    })
    .await;
}
