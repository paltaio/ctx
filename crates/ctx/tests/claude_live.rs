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

use ctx::engine::claude::{ClaudeEngine, is_uuid};
use ctx::engine::{TurnEnd, TurnSpec, TurnUsage};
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
use common_live::{LiveEngine, RECALL_PROMPT, run_turn, with_live_session};

const MARKER_PROMPT: &str = "Use your Write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const FIRST_PROMPT: &str = "Do not run any tools. Reply with exactly: one";

const SECOND_PROMPT: &str = "Do not run any tools. Reply with exactly: two";

const THINKING_PROMPT: &str = "Think step by step before answering: a bat and a ball cost \
    $1.10 total, the bat costs $1.00 more than the ball, what does the ball cost? \
    Answer with just the number.";

fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: "haiku".to_owned(),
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
        carry: false,
        usage_baseline: None,
    }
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

/// On haiku, whose API `thinking.display` default is already
/// `summarized`, this proves `--thinking-display` is still accepted at
/// the pin and that thinking text reaches `agent.reasoning` end to end;
/// it does not prove text recovery on an omitted-default model.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn thinking_turns_stream_non_empty_reasoning() {
    with_live_session(&LiveEngine::claude(), THINKING_PROMPT, async |live| {
        let engine = ClaudeEngine::new();
        let (events, outcome) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(None, THINKING_PROMPT),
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
            summaries.iter().any(|s| !s.is_empty()),
            "the turn should stream at least one non-empty reasoning summary; events: {events:?}"
        );
        let sample: String = summaries
            .iter()
            .find(|s| !s.is_empty())
            .unwrap()
            .chars()
            .take(80)
            .collect();
        eprintln!(
            "reasoning ok: {} summaries, first non-empty: {sample:?}",
            summaries.len()
        );
    })
    .await;
}

/// The reported session totals of a resumed turn include every earlier
/// invocation of the session; the settled usage is the reported totals
/// minus the totals the previous turn left behind.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_resumed_turn_settles_its_own_usage_out_of_the_session_totals() {
    with_live_session(&LiveEngine::claude(), FIRST_PROMPT, async |live| {
        let engine = ClaudeEngine::new();
        let (_, first) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(None, FIRST_PROMPT),
        )
        .await;
        assert_eq!(first.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = first.engine_session.expect("turn 1 names its session");
        let baseline = first.reported_totals.expect("turn 1 reports totals");
        assert_eq!(
            first.usage.as_ref(),
            Some(&baseline),
            "a fresh turn is whole"
        );

        let (events, second) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &TurnSpec {
                usage_baseline: Some(baseline.clone()),
                ..turn_spec(Some(&session), SECOND_PROMPT)
            },
        )
        .await;
        assert_eq!(second.end, Some(TurnEnd::Completed), "turn 2 succeeds");
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::Log(log) if log.level == "warn")),
            "a resume with a baseline warns about nothing: {events:?}"
        );
        let reported = second.reported_totals.expect("turn 2 reports totals");
        let settled = second.usage.expect("turn 2 settles usage");
        let cost = |u: &TurnUsage| u.cost_usd.expect("claude reports cost");
        eprintln!(
            "turn 1 reported {baseline:?}; turn 2 reported {reported:?}, settled {settled:?}"
        );

        assert!(settled.input_tokens < reported.input_tokens);
        assert!(settled.output_tokens < reported.output_tokens);
        assert!(cost(&settled) < cost(&reported));
        assert_eq!(
            settled.input_tokens,
            reported.input_tokens - baseline.input_tokens
        );
        assert_eq!(
            settled.output_tokens,
            reported.output_tokens - baseline.output_tokens
        );
        let diff = cost(&reported) - cost(&baseline);
        assert!(
            (cost(&settled) - diff).abs() < 1e-12,
            "settled cost {} != {diff}",
            cost(&settled)
        );
    })
    .await;
}
