//! The engine adapter seam: the scripted parser's normalization and
//! metadata collection, the fake engine's turn execs, and the exec
//! layer's interactive stdin.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeSet;

use ctx::engine::fake::{FakeEngine, FakeParser, SCRIPT_ENV};
use ctx::engine::{
    Engine, ExecSpec, KNOWN_ENGINE_IDS, TurnEnd, TurnParser, TurnSpec, TurnUsage,
    reserved_env_union,
};
use ctx::sandbox::{SandboxDriver, SandboxError, SandboxSpec};
use ctx::wire::{AgentReasoning, AgentText, Event, ToolFinished, ToolStarted};
use serde_json::json;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
use common_driver::FakeDriver;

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

#[test]
fn the_parser_normalizes_a_scripted_turn() {
    let mut parser = FakeParser::default();
    let mut events = Vec::new();
    for line in [
        r#"{"session":"es-1"}"#,
        r#"{"emit":{"type":"agent.reasoning","data":{"agent_id":"a1","summary":"planning"}}}"#,
        r#"{"emit":{"type":"tool.started","data":{"agent_id":"a1","call_id":"c1","tool":"bash","args":{"command":"ls"}}}}"#,
        r#"{"emit":{"type":"tool.finished","data":{"call_id":"c1","ok":true}}}"#,
        r#"{"emit":{"type":"agent.text","data":{"agent_id":"a1","text":"done","final":true}}}"#,
        r#"{"usage":{"input_tokens":10,"output_tokens":4,"cost_usd":0.01}}"#,
        r#"{"final":"done"}"#,
        r#"{"exit":"completed"}"#,
    ] {
        events.extend(parser.feed_line(line));
    }

    assert_eq!(
        events,
        vec![
            Event::AgentReasoning(AgentReasoning {
                agent_id: "a1".to_owned(),
                summary: "planning".to_owned(),
            }),
            Event::ToolStarted(ToolStarted {
                agent_id: "a1".to_owned(),
                call_id: "c1".to_owned(),
                tool: "bash".to_owned(),
                args: json!({"command": "ls"}),
                display_name: None,
            }),
            Event::ToolFinished(ToolFinished {
                call_id: "c1".to_owned(),
                ok: true,
                result: None,
                error: None,
            }),
            Event::AgentText(AgentText {
                agent_id: "a1".to_owned(),
                text: "done".to_owned(),
                r#final: Some(true),
            }),
        ]
    );

    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.engine_session.as_deref(), Some("es-1"));
    assert_eq!(
        outcome.usage,
        Some(TurnUsage {
            input_tokens: 10,
            cached_input_tokens: None,
            output_tokens: 4,
            cost_usd: Some(0.01),
        })
    );
    assert_eq!(outcome.final_text.as_deref(), Some("done"));
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn unknown_stream_records_degrade_to_log_events() {
    let mut parser = FakeParser::default();
    for line in [
        r#"{"emit":{"type":"totally.new","data":{"x":1}}}"#,
        r#"{"mystery":true}"#,
        "not json at all",
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line), "message names the line");
    }

    // The turn is not failed: later records still count.
    assert!(parser.feed_line(r#"{"exit":"failed"}"#).is_empty());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Failed));
}

#[test]
fn the_occupancy_directive_feeds_the_gauge_latest_wins() {
    let mut parser = FakeParser::default();
    assert_eq!(parser.occupancy(), None);
    assert!(parser.feed_line(r#"{"occupancy":400}"#).is_empty());
    assert_eq!(parser.occupancy(), Some(400));
    assert!(parser.feed_line(r#"{"occupancy":450}"#).is_empty());
    assert_eq!(parser.occupancy(), Some(450));

    let events = parser.feed_line(r#"{"occupancy":"lots"}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("a malformed directive degrades: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(parser.occupancy(), Some(450));
}

#[test]
fn a_resume_spec_produces_the_resume_exec() {
    let engine = FakeEngine::new("{\"exit\":\"completed\"}\n");

    let ExecSpec::Sandbox { argv, env, .. } = engine.turn_command(&turn(None)) else {
        panic!("fake turns exec in the sandbox");
    };
    assert_eq!(argv, vec!["ctx-fake-engine"]);
    assert_eq!(
        env,
        vec![(
            SCRIPT_ENV.to_owned(),
            "{\"exit\":\"completed\"}\n".to_owned()
        )]
    );

    let ExecSpec::Sandbox { argv, env, .. } = engine.turn_command(&turn(Some("es-9"))) else {
        panic!("fake turns exec in the sandbox");
    };
    assert_eq!(argv, vec!["ctx-fake-engine", "--resume", "es-9"]);
    assert_eq!(env.len(), 1);
}

#[test]
fn the_reserved_union_joins_adapter_and_core_keys() {
    let engine = FakeEngine::new("");
    let union = reserved_env_union(&engine);
    let expected: BTreeSet<String> = [
        SCRIPT_ENV,
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "CTX_AGENT",
        "CTX_GUARD",
    ]
    .map(str::to_owned)
    .into_iter()
    .collect();
    assert_eq!(union, expected);
}

#[test]
fn known_engine_ids_list_the_adapter_ids() {
    assert_eq!(
        KNOWN_ENGINE_IDS,
        &[
            ctx::engine::claude::ENGINE_ID,
            ctx::engine::codex::ENGINE_ID,
            ctx::engine::opencode::ENGINE_ID,
            ctx::engine::grok::ENGINE_ID,
            ctx::engine::antigravity::ENGINE_ID,
            ctx::engine::fake::ENGINE_ID,
        ]
    );
}

/// An interactive exec spec playing the given fake-engine script.
fn interactive_exec(script: &str) -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec!["ctx-fake-engine".to_owned()],
        env: vec![(SCRIPT_ENV.to_owned(), script.to_owned())],
        cwd: None,
        stdin: None,
        interactive: true,
        tty: false,
    }
}

#[tokio::test]
async fn an_interactive_exec_echoes_written_stdin() {
    let driver = FakeDriver::new();
    let id = driver
        .create(&SandboxSpec::new("img", "s1", "h"))
        .await
        .unwrap();
    let mut handle = driver
        .exec(&id, &interactive_exec("#stdin\n"))
        .await
        .unwrap();

    handle.write_stdin(b"fed after start\n").await.unwrap();
    let chunk = handle
        .next_chunk()
        .await
        .unwrap()
        .expect("the echoed line should arrive");
    assert_eq!(chunk.bytes, b"fed after start\n");
    assert_eq!(handle.wait().await.unwrap(), 0);
}

#[tokio::test]
async fn write_stdin_errors_on_a_non_interactive_exec() {
    let driver = FakeDriver::new();
    let id = driver
        .create(&SandboxSpec::new("img", "s1", "h"))
        .await
        .unwrap();
    let spec = ExecSpec::Sandbox {
        argv: vec!["ctx-fake-engine".to_owned()],
        env: vec![(SCRIPT_ENV.to_owned(), String::new())],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let mut handle = driver.exec(&id, &spec).await.unwrap();
    assert!(matches!(
        handle.write_stdin(b"nope").await,
        Err(SandboxError::NoStdin)
    ));
    assert_eq!(handle.wait().await.unwrap(), 0);
}
