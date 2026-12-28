//! Shared adapter turn scaffolding: the baseline turn spec, the
//! sandbox-exec destructuring the argv assertions read from, and the
//! fixture-stream parse driver.

use std::fs;
use std::path::{Path, PathBuf};

use ctx::engine::{Compaction, ExecSpec, NativeOp, TurnOutcome, TurnParser, TurnSpec};
use ctx::wire::Event;

pub(crate) fn fixture_path(dir: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(dir)
        .join(name)
}

/// Finishes the parser of a replayed capture. The cached part of its
/// usage never exceeds the input it belongs to.
pub(crate) fn finish_replay(parser: Box<dyn TurnParser>) -> TurnOutcome {
    let outcome = parser.finish();
    if let Some(usage) = &outcome.usage {
        assert!(
            usage.cached_input_tokens <= Some(usage.input_tokens),
            "{usage:?}"
        );
    }
    outcome
}

/// Runs a captured CLI stream from `tests/fixtures/<dir>/<name>` through
/// the parser and returns the events with the finished outcome.
pub(crate) fn parse_fixture(
    mut parser: Box<dyn TurnParser>,
    dir: &str,
    name: &str,
) -> (Vec<Event>, TurnOutcome) {
    let mut events = Vec::new();
    for line in fs::read_to_string(fixture_path(dir, name)).unwrap().lines() {
        events.extend(parser.feed_line(line));
    }
    (events, finish_replay(parser))
}

/// Like [`parse_fixture`], also collecting the native-node ops the
/// stream yields, drained after every fed line as the runner drains
/// them.
pub(crate) fn parse_fixture_with_ops(
    mut parser: Box<dyn TurnParser>,
    dir: &str,
    name: &str,
) -> (Vec<Event>, Vec<NativeOp>, TurnOutcome) {
    let mut events = Vec::new();
    let mut ops = Vec::new();
    for line in fs::read_to_string(fixture_path(dir, name)).unwrap().lines() {
        events.extend(parser.feed_line(line));
        ops.extend(parser.take_native_ops());
    }
    (events, ops, finish_replay(parser))
}

/// Like [`parse_fixture`], also collecting the compaction records the
/// stream yields, drained after every fed line as the runner drains
/// them.
pub(crate) fn parse_fixture_with_compactions(
    mut parser: Box<dyn TurnParser>,
    dir: &str,
    name: &str,
) -> (Vec<Event>, Vec<Compaction>, TurnOutcome) {
    let mut events = Vec::new();
    let mut compactions = Vec::new();
    for line in fs::read_to_string(fixture_path(dir, name)).unwrap().lines() {
        events.extend(parser.feed_line(line));
        compactions.extend(parser.take_compactions());
    }
    (events, compactions, finish_replay(parser))
}

/// A baseline turn spec on the given model; tests override the rest via
/// struct update.
pub(crate) fn spec(model: &str, engine_session: Option<&str>) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: "do the thing".to_owned(),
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
        base_url: None,
    }
}

/// The sandbox-exec fields a turn-command test asserts on.
pub(crate) struct TurnExec {
    pub(crate) argv: Vec<String>,
    pub(crate) env: Vec<(String, String)>,
    pub(crate) cwd: Option<String>,
    pub(crate) stdin: Option<String>,
}

pub(crate) fn sandbox_exec(exec: ExecSpec) -> TurnExec {
    let ExecSpec::Sandbox {
        argv,
        env,
        cwd,
        stdin,
        ..
    } = exec
    else {
        panic!("turns exec in the sandbox");
    };
    TurnExec {
        argv,
        env,
        cwd,
        stdin,
    }
}

/// The value following `flag` in the argv, when present.
pub(crate) fn flag_value<'a>(argv: &'a [String], flag: &str) -> Option<&'a str> {
    argv.iter()
        .position(|a| a == flag)
        .map(|i| argv[i + 1].as_str())
}
