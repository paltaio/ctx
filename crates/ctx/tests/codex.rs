//! The codex adapter seam: turn exec construction, the session-owned
//! `CODEX_HOME` files, stream normalization over captured CLI streams,
//! the stderr classification, the profile auth inspection, and the
//! scripted login flows.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::Path;
use std::sync::Arc;

use ctx::engine::codex::{CodexEngine, CodexParser, LoginMethod, run_login_flow, stderr_event};
use ctx::engine::{
    AuthStatus, Engine, EngineError, LoginCtx, LoginInputs, LoginSink, TurnEnd, TurnOutcome,
    TurnParser, TurnSpec,
};
use ctx::sandbox::SandboxDriver;
use ctx::wire::Event;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/login.rs"]
mod common_login;
#[path = "common/turn.rs"]
mod common_turn;
use common_driver::FakeDriver;
use common_login::{LOGIN_WAIT, assert_run_dir_cleaned, login_env, login_rig};
use common_turn::{TurnExec, flag_value, sandbox_exec};

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec("gpt-5.1-codex", engine_session)
}

fn parse_fixture(name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(Box::new(CodexParser::default()), "codex", name)
}

fn parse_lines(lines: &[&str]) -> (Vec<Event>, TurnOutcome) {
    let mut parser = CodexParser::default();
    let mut events = Vec::new();
    for line in lines {
        events.extend(parser.feed_line(line));
    }
    (events, Box::new(parser).finish())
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
fn unknown_stream_shapes_degrade_to_log_without_failing_the_turn() {
    let mut parser = CodexEngine::new().parser();
    for line in [
        "not json at all",
        r#"{"type":"brand.new.thing","data":1}"#,
        r#"{"type":"item.started","item":{"id":"item_9","type":"novel_item"}}"#,
        r#"{"type":"item.completed","payload":"no item object"}"#,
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

#[test]
fn a_basic_turn_normalizes_to_final_text_and_usage() {
    let (events, outcome) = parse_fixture("basic.jsonl");

    let [Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(text.text, "OK");
    assert_eq!(text.r#final, Some(true));

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("019f493f-0396-7b13-8f9b-8aa235ada9ef")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("OK"));
    assert!(!outcome.lost_session);
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (9147, 15));
    assert_eq!(usage.cost_usd, None, "codex reports no cost");
}

#[test]
fn a_command_execution_maps_to_bash_tool_events() {
    let (events, outcome) = parse_fixture("command-execution.jsonl");

    let [
        Event::AgentText(_),
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(last),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.call_id, "item_1");
    assert_eq!(
        started.args["command"],
        "/usr/bin/zsh -c 'echo fixture-cmd-out'"
    );
    assert_eq!(finished.call_id, "item_1");
    assert!(finished.ok, "exit 0 is ok");
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["aggregated_output"], "fixture-cmd-out\n");
    assert_eq!(result["exit_code"], 0);
    assert!(last.text.contains("fixture-cmd-out"));

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some(last.text.as_str()));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("019f493f-55e6-7330-ad46-9fc4a836247a")
    );
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (18956, 91));
}

#[test]
fn a_file_change_maps_to_edit_tool_events_with_the_path() {
    let (events, outcome) = parse_fixture("file-change.jsonl");

    let [
        Event::AgentText(_),
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(_),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "edit");
    assert_eq!(started.call_id, "item_1");
    // The lock observer keys on the claude edit shape: `file_path` in args.
    assert_eq!(
        started.args["file_path"],
        "/home/debian/project/ctx/scratchpad/probe-0.5b/workspace/note.txt"
    );
    assert_eq!(started.args["kind"], "add");
    assert_eq!(finished.call_id, "item_1");
    assert!(finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["status"], "completed");

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (18349, 124));
}

#[test]
fn web_searches_map_to_paired_tool_events_with_queries() {
    let (events, outcome) = parse_fixture("web-search.jsonl");

    let [
        Event::AgentText(_),
        Event::ToolStarted(first),
        Event::ToolFinished(first_done),
        Event::ToolStarted(second),
        Event::ToolFinished(second_done),
        Event::AgentText(last),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    // The item's duplicated `id` key parses last-wins, so the ws_ id is
    // the call id, stable across the started/completed pair.
    assert_eq!(
        first.call_id,
        "ws_0a9dd3b0e85064e1016a50314059648191b16b9fd815e9aa87"
    );
    assert_eq!(first.tool, "web_search");
    assert_eq!(first.args["query"], "", "the started query is empty");
    assert_eq!(first_done.call_id, first.call_id);
    assert!(first_done.ok);
    assert_eq!(
        first_done.result.as_ref().unwrap()["query"],
        "site:github.com/openai/codex Codex CLI version latest release"
    );
    assert_eq!(
        first_done.result.as_ref().unwrap()["action"]["type"],
        "search"
    );
    assert_eq!(
        second.call_id,
        "ws_0a9dd3b0e85064e1016a5031447d1081918f7149e09ac51dc8"
    );
    assert_eq!(
        second_done.result.as_ref().unwrap()["query"],
        "https://github.com/openai/codex/releases"
    );
    assert!(last.text.contains("0.143.0"));

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (18430, 332));
}

#[test]
fn a_resume_re_emits_the_same_thread_id() {
    let (_, first) = parse_fixture("file-change.jsonl");
    let (_, resumed) = parse_fixture("resume.jsonl");

    assert_eq!(first.end, Some(TurnEnd::Completed));
    assert_eq!(resumed.end, Some(TurnEnd::Completed));
    assert_eq!(
        first.engine_session.as_deref(),
        Some("019f493f-9479-7e90-95a0-95ddbd01918a")
    );
    assert_eq!(first.engine_session, resumed.engine_session);
    assert_eq!(resumed.final_text.as_deref(), Some("note.txt"));
    let usage = resumed.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (27912, 141));
}

#[test]
fn a_silently_truncated_stream_classifies_interrupted() {
    let (events, outcome) = parse_fixture("interrupt.jsonl");

    // The stream ends on a dangling in_progress command: started, never
    // finished, no terminal event.
    let [Event::AgentText(_), Event::ToolStarted(started)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.args["command"], "/usr/bin/zsh -lc 'sleep 45'");

    assert_eq!(outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(outcome.usage, None, "no turn.completed, no usage");
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("019f4941-766b-7f41-9df9-1efdcb325846"),
        "the thread id is harvested before the truncation"
    );
}

#[test]
fn a_failing_turn_logs_the_decoded_error_once_and_fails() {
    let (events, outcome) = parse_fixture("failing-turn.jsonl");

    let [Event::Log(item_error), Event::Log(fatal)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(item_error.level, "warn");
    assert!(item_error.message.contains("Model metadata"));
    // The fatal message is double-decoded: the JSON-encoded provider
    // error gives up its inner text, and `turn.failed` restating the
    // same message does not log a second time.
    assert_eq!(fatal.level, "error");
    assert!(
        fatal
            .message
            .contains("The 'zzz-not-a-model' model is not supported"),
        "not the raw encoded payload: {}",
        fatal.message
    );
    assert!(!fatal.message.contains("invalid_request_error\\\""));

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session, "a model error is not a lost thread");
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.final_text, None);
}

#[test]
fn no_fixture_line_degrades() {
    for name in [
        "basic.jsonl",
        "command-execution.jsonl",
        "failing-turn.jsonl",
        "file-change.jsonl",
        "interrupt.jsonl",
        "reasoning.jsonl",
        "resume-after-interrupt.jsonl",
        "resume.jsonl",
        "web-search.jsonl",
    ] {
        let (events, _) = parse_fixture(name);
        for event in &events {
            if let Event::Log(log) = event {
                assert!(
                    !log.message.contains("unrecognized engine output"),
                    "a line in {name} degraded: {log:?}"
                );
            }
        }
    }
}

#[test]
fn the_thread_id_is_readable_after_the_first_line() {
    let mut parser = CodexParser::default();
    assert_eq!(parser.engine_session(), None);
    parser.feed_line(
        r#"{"type":"thread.started","thread_id":"019f493f-0396-7b13-8f9b-8aa235ada9ef"}"#,
    );
    assert_eq!(
        parser.engine_session().as_deref(),
        Some("019f493f-0396-7b13-8f9b-8aa235ada9ef"),
        "the id is available before the turn ends"
    );
}

#[test]
fn lost_thread_failures_raise_the_lost_session_signal() {
    // The wording codex 0.144.0 prints on stderr when resuming an
    // unknown thread, as it would read carried on the stream.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"Error: thread/resume: thread/resume failed: no rollout found for thread id 019f0000-0000-7000-8000-000000000000 (code -32600)"}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.lost_session);

    // Generic `not found` wording classifies when it names a thread.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"turn.failed","error":{"message":"Thread 019f4941-766b-7f41-9df9-1efdcb325846 not found"}}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.lost_session);

    // OpenAI's invalid-model wording says `does not exist` with no
    // thread in sight: the turn fails without raising the signal.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"The model `zzz` does not exist or you do not have access to it"}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session);

    // An unrelated fatal error still ends the turn failed, logged once,
    // without raising the signal.
    let (events, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"stream error: connection reset"}"#,
    ]);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(log.message.contains("connection reset"));
    assert_eq!(
        outcome.end,
        Some(TurnEnd::Failed),
        "the fatal error overrides the truncation reading"
    );
    assert!(!outcome.lost_session);
}

#[test]
fn reasoning_items_surface_as_agent_reasoning() {
    let mut parser = CodexParser::default();
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_0","type":"reasoning","text":"weighing the options"}}"#,
    );
    let [Event::AgentReasoning(reasoning)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(reasoning.summary, "weighing the options");

    // The summary field stands in when text is absent.
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_1","type":"reasoning","summary":"a summary form"}}"#,
    );
    let [Event::AgentReasoning(reasoning)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(reasoning.summary, "a summary form");

    // Neither field present degrades to nothing, not a failure.
    let events =
        parser.feed_line(r#"{"type":"item.completed","item":{"id":"item_2","type":"reasoning"}}"#);
    assert!(events.is_empty(), "unexpected events: {events:?}");
}

#[test]
fn item_updated_reads_as_a_started_refresh() {
    let mut parser = CodexParser::default();
    let updated = r#"{"type":"item.updated","item":{"id":"item_1","type":"command_execution","command":"ls","aggregated_output":"","exit_code":null,"status":"in_progress"}}"#;
    let events = parser.feed_line(updated);
    let [Event::ToolStarted(started)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.tool, "bash");

    // A refresh of an already-started item announces nothing new.
    assert!(parser.feed_line(updated).is_empty());
    let events = parser.feed_line(
        r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"ls","status":"in_progress"}}"#,
    );
    assert!(events.is_empty(), "no duplicate start: {events:?}");

    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"ls","aggregated_output":"a b\n","exit_code":0,"status":"completed"}}"#,
    );
    let [Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert!(finished.ok);
}

#[test]
fn a_completed_item_backfills_a_start_the_stream_never_carried() {
    let mut parser = CodexParser::default();
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_3","type":"command_execution","command":"false","aggregated_output":"","exit_code":1,"status":"failed"}}"#,
    );
    let [Event::ToolStarted(started), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.call_id, "item_3");
    assert_eq!(finished.call_id, "item_3");
    assert!(!finished.ok, "a nonzero exit is not ok");
    assert_eq!(finished.result.as_ref().unwrap()["exit_code"], 1);
}

#[test]
fn a_multi_change_file_item_emits_one_edit_per_path() {
    let mut parser = CodexParser::default();
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_4","type":"file_change","changes":[{"path":"/workspace/a.txt","kind":"add"},{"path":"/workspace/b.txt","kind":"update"}],"status":"completed"}}"#,
    );
    let paths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => t.args["file_path"].as_str(),
            Event::ToolFinished(_) => None,
            _ => panic!("unexpected event: {e:?}"),
        })
        .collect();
    assert_eq!(paths, vec!["/workspace/a.txt", "/workspace/b.txt"]);
    let call_ids: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t.call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(call_ids, vec!["item_4", "item_4:1"]);
}

#[test]
fn benign_stderr_is_suppressed_and_the_rest_surfaces() {
    assert_eq!(stderr_event("Reading prompt from stdin..."), None);
    assert_eq!(stderr_event("No prompt provided via stdin."), None);
    assert_eq!(stderr_event(""), None);
    assert_eq!(stderr_event("   "), None);
    // ANSI decoration does not defeat the benign match.
    assert_eq!(
        stderr_event("\u{1b}[2mReading prompt from stdin...\u{1b}[0m"),
        None
    );

    let Some(Event::Log(log)) = stderr_event("Error loading config.toml: unknown key `web_serch`")
    else {
        panic!("a config complaint must surface");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("Error loading config.toml"));

    // Unrecognized lines surface ANSI-stripped.
    let Some(Event::Log(log)) = stderr_event("\u{1b}[31msomething went sideways\u{1b}[0m") else {
        panic!("an unrecognized line must surface");
    };
    assert!(log.message.contains("something went sideways"));
    assert!(!log.message.contains('\u{1b}'), "ANSI stays out of the log");
}

#[test]
fn the_stderr_feed_classifies_lines_and_raises_the_lost_signal() {
    let mut parser = CodexParser::default();

    // Benign plumbing notes yield nothing.
    assert_eq!(parser.feed_stderr_line("Reading prompt from stdin..."), []);

    // Meaningful lines surface as log events, ANSI-stripped.
    let events = parser.feed_stderr_line("\u{1b}[31msomething went sideways\u{1b}[0m");
    let [Event::Log(log)] = events.as_slice() else {
        panic!("a meaningful line must surface, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "codex stderr: something went sideways");

    // The lost-thread failure of a resume rides stderr and raises the
    // lost-session signal alongside its log event.
    let events = parser.feed_stderr_line(
        "Error: thread/resume: thread/resume failed: no rollout found for thread id \
         019f0000-0000-7000-8000-000000000000 (code -32600)",
    );
    assert!(
        matches!(events.as_slice(), [Event::Log(_)]),
        "the failure line still logs, got {events:?}"
    );
    let outcome = Box::new(parser).finish();
    assert!(outcome.lost_session);
    // Stderr alone reports no terminal event; the exit status classifies
    // the turn.
    assert_eq!(outcome.end, None);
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

fn profile_in(dir: &Path) -> ctx::engine::Profile {
    ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.to_owned(),
    }
}

/// A synthetic unsigned JWT whose payload is `{"exp":1000}`: long lapsed.
const LAPSED_JWT: &str = "eyJhbGciOiJub25lIn0.eyJleHAiOjEwMDB9.sig";

/// A synthetic unsigned JWT whose payload is `{"exp":4102444800}`: unix
/// seconds in 2100.
const VALID_JWT: &str = "eyJhbGciOiJub25lIn0.eyJleHAiOjQxMDI0NDQ4MDB9.sig";

#[tokio::test]
async fn auth_status_reports_a_missing_auth_file_as_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let status = CodexEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap();
    assert_eq!(status, AuthStatus::Unauthenticated);
}

#[tokio::test]
async fn auth_status_reads_the_chatgpt_token_shape() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    let chatgpt = serde_json::json!({
        "auth_mode": "chatgpt",
        "tokens": {
            "id_token": VALID_JWT,
            "access_token": "a",
            "refresh_token": "r",
            "account_id": "acct",
        },
        "last_refresh": "2026-07-09T00:00:00Z",
    });
    fs::write(&path, chatgpt.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // Lapsed tokens with a refresh token are still usable: codex renews
    // them in place on next use, so this is not a re-login.
    let refreshable = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
        "refresh_token": "r",
    }});
    fs::write(&path, refreshable.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // Lapsed tokens with no refresh token need a fresh login.
    let expired = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
    }});
    fs::write(&path, expired.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // An empty refresh token is not a usable refresh token.
    let empty_refresh = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
        "refresh_token": "",
    }});
    fs::write(&path, empty_refresh.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // A file without credentials carries no auth.
    fs::write(&path, "{}").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
}

#[tokio::test]
async fn auth_status_reports_an_api_key_as_authenticated() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    let api_key = serde_json::json!({
        "auth_mode": "apikey",
        "OPENAI_API_KEY": "sk-synthetic",
        "last_refresh": "2026-07-09T00:00:00Z",
    });
    fs::write(&path, api_key.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // An API key does not expire; lapsed ChatGPT tokens alongside it do
    // not demote the status.
    let mixed = serde_json::json!({
        "OPENAI_API_KEY": "sk-synthetic",
        "tokens": {"id_token": LAPSED_JWT, "access_token": "a"},
    });
    fs::write(&path, mixed.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // An empty API key is not a credential.
    fs::write(&path, r#"{"OPENAI_API_KEY": ""}"#).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
}

/// A scripted `login --device-auth`: ANSI-colored banner, verification
/// URL and one-time code, immediate approval, clean exit.
const DEVICE_SCRIPT_OK: &str = "\u{1b}[1mSign in to ChatGPT\u{1b}[0m\n\
    1. Visit \u{1b}[36mhttps://auth.openai.com/codex/device\u{1b}[0m\n\
    2. Enter code \u{1b}[1mCDXK-7PQRS\u{1b}[0m (expires in 15 minutes)\n\
    Successfully logged in\n\
    #exit 0\n";

/// A scripted `login --device-auth` whose code expires unapproved.
const DEVICE_SCRIPT_EXPIRED: &str = "1. Visit https://auth.openai.com/codex/device\n\
    2. Enter code CDXK-7PQRS (expires in 15 minutes)\n\
    Error logging in with device code: device auth timed out after 15 minutes\n\
    #exit 1\n";

/// A scripted `login --device-auth` that polls forever.
const DEVICE_SCRIPT_POLLING: &str = "1. Visit https://auth.openai.com/codex/device\n\
    2. Enter code CDXK-7PQRS (expires in 15 minutes)\n\
    #sleep 600000\n\
    #exit 0\n";

/// A scripted `login --with-api-key`: blocks reading the key from
/// stdin, echoes it, exits clean.
const API_KEY_SCRIPT_OK: &str = "#stdin\nSuccessfully logged in\n#exit 0\n";

/// A scripted `login --with-api-key` that rejects the key.
const API_KEY_SCRIPT_REJECTED: &str = "#stdin\nInvalid API key\n#exit 1\n";

/// A scripted `login --with-api-key` that echoes the pasted key as its
/// last output line, then exits nonzero.
const API_KEY_SCRIPT_ECHO: &str = "#stdin\n#exit 1\n";

#[tokio::test]
async fn a_device_auth_flow_prompts_url_and_code_and_succeeds_on_exit() {
    let mut rig = login_rig(DEVICE_SCRIPT_OK);
    // The scripted stand-in cannot write into the profile itself; the
    // pre-created file stands for the CLI's success artifact.
    fs::write(rig.profile.join("auth.json"), b"{\"k\":\"x\"}").unwrap();

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let prompt = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        assert_eq!(
            prompt.url.as_deref(),
            Some("https://auth.openai.com/codex/device"),
            "the URL is parsed out of the colored banner"
        );
        assert_eq!(prompt.user_code.as_deref(), Some("CDXK-7PQRS"));
        assert!(!prompt.instructions.is_empty());
    };
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    let argvs = rig.driver.exec_argvs("sb1");
    assert_eq!(
        argvs,
        vec![
            ["/ctx/engine-bin/codex/codex", "login", "--device-auth"]
                .map(str::to_owned)
                .to_vec()
        ]
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn an_expired_device_auth_fails_with_the_engine_error() {
    let mut rig = login_rig(DEVICE_SCRIPT_EXPIRED);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(
        message.contains("device auth timed out after 15 minutes"),
        "detail: {message}"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn an_api_key_login_feeds_the_key_to_stdin_and_succeeds() {
    let mut rig = login_rig(API_KEY_SCRIPT_OK);
    fs::write(rig.profile.join("auth.json"), b"{\"k\":\"x\"}").unwrap();

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let prompt = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        assert_eq!(prompt.url, None, "an API-key prompt carries no URL");
        assert_eq!(prompt.user_code, None);
        assert!(!prompt.instructions.is_empty());
        rig.input_tx
            .send("sk-synthetic-key".to_owned())
            .await
            .unwrap();
    };
    // The scripted CLI blocks reading the key line, so completion
    // proves the pasted value reached the child's stdin.
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    let argvs = rig.driver.exec_argvs("sb1");
    assert_eq!(
        argvs,
        vec![
            ["/ctx/engine-bin/codex/codex", "login", "--with-api-key"]
                .map(str::to_owned)
                .to_vec()
        ]
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_rejected_api_key_fails_without_leaking_the_key() {
    let mut rig = login_rig(API_KEY_SCRIPT_REJECTED);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        rig.input_tx.send("sk-secret-key".to_owned()).await.unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(message.contains("Invalid API key"), "detail: {message}");
    assert!(
        !message.contains("sk-secret-key"),
        "the pasted key leaked into the detail: {message}"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_whitespace_padded_key_stays_out_of_the_detail() {
    let mut rig = login_rig(API_KEY_SCRIPT_ECHO);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        // The echoed line is read back trimmed, so the exclusion must
        // normalize the submitted value too.
        rig.input_tx
            .send("  sk-secret-key \n".to_owned())
            .await
            .unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(
        !message.contains("sk-secret-key"),
        "the pasted key leaked into the detail: {message}"
    );
}

#[tokio::test]
async fn a_cancelled_device_auth_flow_destroys_its_sandbox() {
    let mut rig = login_rig(DEVICE_SCRIPT_POLLING);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        rig.cancel.cancel();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a cancelled login, got {result:?}");
    };
    assert!(message.contains("cancelled"), "detail: {message}");
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn login_rejects_unknown_methods_and_stays_unsupported_unarmed() {
    let dir = tempfile::tempdir().unwrap();
    let profile = profile_in(dir.path());

    // No login wiring: every method is unsupported.
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = CodexEngine::new()
        .login(LoginCtx {
            profile: &profile,
            method: "device-auth",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login");
    };
    assert_eq!(op, "login");

    // Armed wiring still rejects a method codex does not offer.
    let driver = Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>;
    let engine = CodexEngine::new().with_login(login_env(driver, dir.path()));
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = engine
        .login(LoginCtx {
            profile: &profile,
            method: "oauth",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login method");
    };
    assert_eq!(op, "login method oauth");
}

#[tokio::test]
async fn a_malformed_auth_file_errors_without_quoting_content() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("auth.json");
    fs::write(&path, r#"{"OPENAI_API_KEY": "sk-do-not-leak""#).unwrap();

    let err = CodexEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let rendered = err.to_string();
    assert!(
        !rendered.contains("sk-do-not-leak"),
        "file content leaked: {rendered}"
    );
    assert!(
        rendered.contains(path.to_str().unwrap()),
        "the error names the path: {rendered}"
    );
}
