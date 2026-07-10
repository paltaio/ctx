//! The codex adapter seam: turn exec construction, the session-owned
//! `CODEX_HOME` files, and the skeleton parser's degradation rule.

#![expect(clippy::panic, reason = "tests fail loudly")]

use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, EngineError, TurnOutcome, TurnSpec};
use ctx::wire::Event;

#[path = "common/turn.rs"]
mod common_turn;
use common_turn::{TurnExec, flag_value, sandbox_exec};

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec("gpt-5.1-codex", engine_session)
}

#[test]
fn a_first_turn_builds_the_headless_exec() {
    let TurnExec {
        argv,
        env,
        cwd,
        stdin,
    } = sandbox_exec(CodexEngine::new().turn_command(&spec(None)));

    let expected = [
        "/ctx/engine-bin/codex/codex",
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--cd",
        "/workspace",
        "--dangerously-bypass-approvals-and-sandbox",
        "--model",
        "gpt-5.1-codex",
        "-",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin.as_deref(), Some("do the thing"));
    let expected_env = [
        ("CODEX_HOME", "/ctx/profile/codex"),
        ("HTTP_PROXY", "http://127.0.0.1:18080"),
        ("HTTPS_PROXY", "http://127.0.0.1:18080"),
        ("NO_PROXY", "127.0.0.1,localhost"),
    ];
    assert_eq!(
        env,
        expected_env
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .to_vec()
    );
}

#[test]
fn a_resume_turn_resumes_the_stored_thread_without_cd() {
    let stored = "0f2c1b8e-6d0f-4a4e-9b34-b81c1f0a3a77";
    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(Some(stored))
    };
    let argv = sandbox_exec(CodexEngine::new().turn_command(&turn)).argv;

    let expected = [
        "/ctx/engine-bin/codex/codex",
        "exec",
        "resume",
        stored,
        "--json",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "--model",
        "gpt-5.1-codex",
        "-c",
        "model_reasoning_effort=\"high\"",
        "-",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
    assert!(
        !argv.iter().any(|a| a == "--cd"),
        "`exec resume` rejects --cd; the recorded session carries the cwd"
    );
}

#[test]
fn the_effort_override_appears_only_when_set() {
    let engine = CodexEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(!argv.iter().any(|a| a == "-c"), "-c absent when unset");

    let turn = TurnSpec {
        effort: Some("xhigh".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "-c"),
        Some("model_reasoning_effort=\"xhigh\"")
    );
    assert_eq!(
        argv.last().map(String::as_str),
        Some("-"),
        "the override slots before the stdin marker"
    );
}

#[test]
fn the_prompt_rides_stdin_behind_the_dash() {
    let turn = TurnSpec {
        prompt: "multi\nline prompt with --flags".to_owned(),
        ..spec(None)
    };
    let TurnExec { argv, stdin, .. } = sandbox_exec(CodexEngine::new().turn_command(&turn));
    assert_eq!(stdin.as_deref(), Some("multi\nline prompt with --flags"));
    assert!(!argv.iter().any(|a| a.contains("multi")));
    assert_eq!(argv.last().map(String::as_str), Some("-"));
}

#[test]
fn session_files_pin_settings_and_carry_the_prologue() {
    let engine = CodexEngine::new();
    let files = engine.session_files(Some("harness instructions\nwith lines"));
    let [config, agents] = files.as_slice() else {
        panic!("expected config.toml and AGENTS.md, got {files:?}");
    };
    assert_eq!(config.name, "config.toml");
    assert_eq!(config.content, "web_search = \"cached\"\n");
    assert_eq!(agents.name, "AGENTS.md");
    assert_eq!(agents.content, "harness instructions\nwith lines");
}

#[test]
fn no_prologue_means_no_agents_file() {
    let files = CodexEngine::new().session_files(None);
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(config.name, "config.toml");
}

#[test]
fn every_line_degrades_to_log_without_failing_the_turn() {
    let mut parser = CodexEngine::new().parser();
    for line in [
        "not json at all",
        r#"{"type":"thread.started","thread_id":"0f2c1b8e-6d0f-4a4e-9b34-b81c1f0a3a77"}"#,
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }
    assert_eq!(parser.engine_session(), None, "nothing is harvested yet");
    assert_eq!(parser.finish(), TurnOutcome::default());
}

#[tokio::test]
async fn management_operations_report_unsupported() {
    let engine = CodexEngine::new();
    assert_eq!(engine.id().as_str(), "codex");
    let Err(EngineError::Unsupported { op }) = engine.models().await else {
        panic!("models is not routed yet");
    };
    assert_eq!(op, "models");
}
