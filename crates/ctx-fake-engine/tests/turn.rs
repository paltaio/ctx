//! One full turn against the fake engine CLI as a child process: the
//! stream is normalized line by line while the caller preserves every
//! line verbatim, the way a session turn runs.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::process::Stdio;

use ctx::engine::fake::FakeEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd, TurnSpec, TurnUsage};
use ctx::wire::{AgentReasoning, AgentText, Event, ToolFinished, ToolStarted};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

fn turn(engine_session: Option<&str>) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: "do the thing".to_owned(),
        model: "fake-1".to_owned(),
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
        base_url: None,
    }
}

/// Turns the engine's [`ExecSpec`] into a runnable command, substituting
/// the freshly built binary for the in-sandbox name.
fn command_for(engine: &FakeEngine, spec: &TurnSpec) -> Command {
    let ExecSpec::Sandbox { argv, env, .. } = engine.turn_command(spec) else {
        panic!("fake turns exec in the sandbox");
    };
    assert_eq!(argv[0], "ctx-fake-engine");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ctx-fake-engine"));
    command.args(&argv[1..]).envs(env).stdout(Stdio::piped());
    command
}

#[tokio::test]
async fn a_scripted_turn_round_trips_through_the_child_process() {
    let script = concat!(
        r#"{"session":"es-7"}"#,
        "\n",
        r#"{"emit":{"type":"agent.reasoning","data":{"agent_id":"a1","summary":"planning"}}}"#,
        "\n",
        "#sleep 5\n",
        r#"{"emit":{"type":"tool.started","data":{"agent_id":"a1","call_id":"c1","tool":"bash","args":{"command":"ls"}}}}"#,
        "\n",
        r#"{"emit":{"type":"tool.finished","data":{"call_id":"c1","ok":true,"result":"src"}}}"#,
        "\n",
        r#"{"emit":{"type":"shiny.new","data":{}}}"#,
        "\n",
        r#"{"emit":{"type":"agent.text","data":{"agent_id":"a1","text":"all done","final":true}}}"#,
        "\n",
        r#"{"usage":{"input_tokens":12,"output_tokens":3}}"#,
        "\n",
        r#"{"final":"all done"}"#,
        "\n",
        r#"{"exit":"completed"}"#,
        "\n",
    );
    let engine = FakeEngine::new(script);
    let mut child = command_for(&engine, &turn(None)).spawn().unwrap();
    let stdout = child.stdout.take().unwrap();

    let mut parser = engine.parser();
    let mut raw = Vec::new();
    let mut events = Vec::new();
    let mut lines = BufReader::new(stdout).lines();
    while let Some(line) = lines.next_line().await.unwrap() {
        // The caller owns raw persistence: every line is kept verbatim
        // before it is fed to the parser.
        raw.push(line.clone());
        events.extend(parser.feed_line(&line));
    }
    let status = child.wait().await.unwrap();
    assert!(status.success());

    // Rule 2: the preserved lines are the child's verbatim output, which
    // is the script minus its directive lines.
    let stream_lines: Vec<&str> = script.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(raw, stream_lines);

    assert_eq!(events.len(), 5);
    assert_eq!(
        events[0],
        Event::AgentReasoning(AgentReasoning {
            agent_id: "a1".to_owned(),
            summary: "planning".to_owned(),
        })
    );
    assert_eq!(
        events[1],
        Event::ToolStarted(ToolStarted {
            agent_id: "a1".to_owned(),
            call_id: "c1".to_owned(),
            tool: "bash".to_owned(),
            args: serde_json::json!({"command": "ls"}),
            display_name: None,
        })
    );
    assert_eq!(
        events[2],
        Event::ToolFinished(ToolFinished {
            call_id: "c1".to_owned(),
            ok: true,
            result: Some(serde_json::json!("src")),
            error: None,
        })
    );
    // Rule 1: the unknown event type degraded to a log event instead of
    // failing the turn.
    let Event::Log(log) = &events[3] else {
        panic!("expected a log event, got {:?}", events[3]);
    };
    assert!(log.message.contains("shiny.new"));
    assert_eq!(
        events[4],
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "all done".to_owned(),
            r#final: Some(true),
        })
    );

    let outcome = parser.finish();
    assert_eq!(outcome.engine_session.as_deref(), Some("es-7"));
    assert_eq!(
        outcome.usage,
        Some(TurnUsage {
            input_tokens: 12,
            cached_input_tokens: None,
            output_tokens: 3,
            cost_usd: None,
        })
    );
    assert_eq!(outcome.final_text.as_deref(), Some("all done"));
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[tokio::test]
async fn the_scripted_exit_code_becomes_the_process_exit_code() {
    let engine = FakeEngine::new("{\"exit\":\"failed\"}\n#exit 3\n");
    // A resume invocation exercises the CLI's --resume acceptance.
    let mut child = command_for(&engine, &turn(Some("es-7"))).spawn().unwrap();
    let stdout = child.stdout.take().unwrap();

    let mut parser = engine.parser();
    let mut lines = BufReader::new(stdout).lines();
    while let Some(line) = lines.next_line().await.unwrap() {
        parser.feed_line(&line);
    }
    let status = child.wait().await.unwrap();

    assert_eq!(status.code(), Some(3));
    assert_eq!(parser.finish().end, Some(TurnEnd::Failed));
}
