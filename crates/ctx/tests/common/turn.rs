//! Shared adapter turn-exec scaffolding: the baseline turn spec and the
//! sandbox-exec destructuring the argv assertions read from.

use ctx::engine::{ExecSpec, TurnSpec};

/// A baseline turn spec on the given model; tests override the rest via
/// struct update.
pub(crate) fn spec(model: &str, engine_session: Option<&str>) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        prompt: "do the thing".to_owned(),
        model: model.to_owned(),
        effort: None,
        max_turns: None,
        max_budget_usd: None,
        prologue: None,
        steer_settings: None,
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
