//! Shared plumbing for live opencode tests: turn specs on the pinned
//! model, session-file authoring into the session's engine state, the
//! container's process list, and the leftover checks every opencode live
//! binary repeats.

use std::fs;

use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, TurnSpec};
use ctx::sandbox::{DockerDriver, SESSION_LABEL, SandboxDriver, SandboxId};

use crate::common_exec::run;
use crate::common_live::{LiveEngine, LiveSession, openrouter_base_url};

pub(crate) fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: LiveEngine::opencode().model.to_owned(),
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
        base_url: openrouter_base_url(),
    }
}

/// Authors the adapter's session-owned files into the session's
/// engine-state dir, as the session manager does before the first turn:
/// the turn plugin every exec's inline config names, and the prologue
/// file when one is given.
pub(crate) fn author_session_files(live: &LiveSession, prologue: Option<&str>) {
    let dir = live
        .state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("engine/opencode");
    for file in OpencodeEngine::new().session_files(prologue, None, &ProfileAuth::default()) {
        let path = dir.join(&file.name);
        fs::create_dir_all(path.parent().expect("a session file has a parent dir")).unwrap();
        fs::write(path, file.content).unwrap();
    }
}

/// An exec of one `sh` script with no extra env.
pub(crate) fn sh(script: &str) -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    }
}

/// Every process in the container as its pid and command line.
pub(crate) async fn container_processes(
    driver: &DockerDriver,
    sandbox: &SandboxId,
) -> Vec<(u32, String)> {
    let script = r#"for d in /proc/[0-9]*; do
        cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
        [ -n "$cmd" ] && printf '%s\t%s\n' "${d#/proc/}" "$cmd"
    done; exit 0"#;
    let (code, stdout, stderr) = run(driver, sandbox, &sh(script)).await;
    assert_eq!(code, 0, "process listing failed: {stderr}");
    stdout
        .lines()
        .filter_map(|line| {
            let (pid, cmd) = line.split_once('\t')?;
            Some((pid.parse().ok()?, cmd.to_owned()))
        })
        .collect()
}

/// Asserts no `sleep` and no opencode process, its server and terminal
/// helper included, runs in the container once a turn is over.
pub(crate) async fn assert_no_leftover_processes(driver: &DockerDriver, sandbox: &SandboxId) {
    let leftovers: Vec<_> = container_processes(driver, sandbox)
        .await
        .into_iter()
        .filter(|(_, cmd)| cmd.contains("sleep ") || cmd.contains("opencode"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "no sleep or opencode process may survive the turn: {leftovers:?}"
    );
}

/// Asserts no container of the session survives the run.
pub(crate) async fn assert_no_leftover(sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let leftover = driver
        .list(&[format!("{SESSION_LABEL}={sid}")])
        .await
        .expect("the labeled containers should list");
    let ids: Vec<&str> = leftover.iter().map(|info| info.id.as_str()).collect();
    assert!(ids.is_empty(), "containers leaked: {ids:?}");
}
