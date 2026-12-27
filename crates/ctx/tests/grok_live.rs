//! Live grok adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real grok turns in a
//! sandbox on the locked composed argv, the parser normalizes the
//! streams, a second turn resumes the minted session, a mid-turn kill
//! classifies interrupted without wedging the session, and an env-kind
//! twin settles cost on the API key alone.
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

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::SessionSpec;
use ctx::engine::grok::GrokEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd};
use ctx::sandbox::{DockerDriver, ExecStream, SandboxDriver, SandboxId};
use ctx::store::FsStore;
use ctx::wire::{Event, SessionState};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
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
use common_ctx_live::{live_ctx, session_over};
use common_events::completions;
use common_grok::{
    MARKER_PROMPT, MODEL, assert_config_inoculated, assert_marker_landed, assert_no_leftover,
    author_session_files, engine_state, run_grok_turn, turn_spec, write_turn_files,
};
use common_live::{
    LiveEngine, LiveSession, RECALL_PROMPT, build_test_image, profile_env, seed_state, wait_until,
    with_live_session,
};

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
/// mid-sleep with SIGTERM, and asserts the closing `cancelled` end
/// line classifies the turn as interrupted without wedging the session.
async fn kill_mid_turn(
    live: &LiveSession,
    engine: &GrokEngine,
    session: &str,
    extra_env: &[(String, String)],
) {
    let sleep_spec = turn_spec(Some(session), SLEEP_PROMPT);
    write_turn_files(live, engine, &sleep_spec);
    let mut exec = engine.turn_command(&sleep_spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        env.extend(extra_env.iter().cloned());
    }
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
        outcome.end,
        Some(TurnEnd::Interrupted),
        "SIGTERM emits a cancelled end line that classifies interrupted; stdout: {stdout}"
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

        kill_mid_turn(live, &engine, &session, &[]).await;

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
        let occupancy = occupancy.expect("a usage line should snapshot occupancy");
        assert!(occupancy > 0, "occupancy counts the conversation");

        assert_marker_landed(live, &events);
        let tool_calls = assert_tools_ran(&events);
        assert_config_inoculated(live, &engine);
        assert_no_prompt_spill(live);

        eprintln!(
            "turn 1 ok: session {session}, {tool_calls} tool calls, \
             {} in / {} out tokens, {cost} USD, occupancy {occupancy}",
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

        kill_mid_turn(live, &engine, &session, &auth).await;

        let (_, _, outcome) = run_grok_turn(
            live,
            &engine,
            &turn_spec(
                Some(&session),
                "Do not use any tools. Reply with exactly: ok",
            ),
            &auth,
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
async fn the_guard_refuses_a_protected_rm_live() {
    common_guard::assert_guard_refuses_live(&LiveEngine::grok_env(), Some("low")).await;
}

/// How long one session stage may take.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const CRASH_CODEWORD: &str = "amber-falcon-9";

const CRASH_SETUP_PROMPT: &str = "Remember this codeword for later in this session: \
    amber-falcon-9\nDo not use any tools. Reply with exactly: noted";

const CRASH_SLEEP_PROMPT: &str = "Use your terminal tool to run exactly this command: sleep 60\n\
    After it finishes, reply with the codeword from earlier in this session verbatim.";

const BG_DEV_SERVER_PROMPT: &str = "Use your terminal tool with block_until_ms set to 0 to run \
    exactly this command in the background: touch /workspace/bg-started && sleep 60\nDo not wait \
    for it to finish and do not stop it. Immediately reply with exactly: ready";

/// Lists running process command lines inside the container, excluding
/// PID 1 and the listing shell itself.
async fn container_processes(driver: &DockerDriver, sandbox: &SandboxId) -> Vec<(u32, String)> {
    let spec = ExecSpec::Sandbox {
        argv: vec![
            "sh".to_owned(),
            "-c".to_owned(),
            r#"for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "1" ] && continue
  [ "$pid" = "$$" ] && continue
  cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
  [ -n "$cmd" ] && printf '%s\t%s\n' "$pid" "$cmd"
done"#
                .to_owned(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let (code, stdout, stderr) = common_exec::run(driver, sandbox, &spec).await;
    assert_eq!(code, 0, "process listing failed: {stderr}");
    stdout
        .lines()
        .filter_map(|line| {
            let (pid, cmd) = line.split_once('\t')?;
            Some((pid.parse().ok()?, cmd.to_owned()))
        })
        .collect()
}

/// Whether an argv0 names the grok engine binary.
fn is_grok_process(cmd: &str) -> bool {
    cmd.split_whitespace()
        .next()
        .is_some_and(|argv0| argv0 == "grok" || argv0.ends_with("/grok"))
}

/// Kills a running grok process inside the container with SIGKILL to
/// simulate an abrupt mid-turn crash. Returns the killed pids.
async fn kill_grok_in_container(driver: &DockerDriver, sandbox: &SandboxId) -> Vec<u32> {
    let procs = container_processes(driver, sandbox).await;
    let pids: Vec<u32> = procs
        .iter()
        .filter(|(_, cmd)| is_grok_process(cmd))
        .map(|(pid, _)| *pid)
        .collect();
    assert!(
        !pids.is_empty(),
        "expected a running grok process to kill; saw: {procs:?}"
    );
    let mut argv = vec!["kill".to_owned(), "-9".to_owned()];
    argv.extend(pids.iter().map(ToString::to_string));
    let spec = ExecSpec::Sandbox {
        argv,
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let (code, _, stderr) = common_exec::run(driver, sandbox, &spec).await;
    assert_eq!(code, 0, "kill -9 on grok failed: {stderr}");
    pids
}

/// Polls `/proc` in the container until both `sleep 60` and a `grok`
/// process are running together.
async fn wait_for_sleep_and_grok(driver: &DockerDriver, sandbox: &SandboxId, wait: Duration) {
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        let procs = container_processes(driver, sandbox).await;
        let sleeping = procs.iter().any(|(_, cmd)| cmd.contains("sleep 60"));
        let has_grok = procs.iter().any(|(_, cmd)| is_grok_process(cmd));
        if sleeping && has_grok {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "sleep 60 and grok never appeared together in the container; saw: {procs:?}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Copies every raw turn file for a session into `CTX_LIVE_CAPTURE_DIR`
/// under `prefix` when set, logging I/O errors instead of panicking.
fn capture_all_raw(state_dir: &Path, sid: &str, prefix: &str) {
    let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR") else {
        return;
    };
    let capture = PathBuf::from(capture);
    if let Err(err) = fs::create_dir_all(&capture) {
        eprintln!("failed to create capture dir {}: {err}", capture.display());
        return;
    }
    let raw = state_dir.join("sessions").join(sid).join("raw");
    let entries = match fs::read_dir(&raw) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!("failed to read raw dir {}: {err}", raw.display());
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => {
                eprintln!("failed to read raw dir entry in {}: {err}", raw.display());
                continue;
            }
        };
        let dst = capture.join(format!("{prefix}-{}", entry.file_name().to_string_lossy()));
        if let Err(err) = fs::copy(entry.path(), &dst) {
            eprintln!(
                "failed to copy {} to {}: {err}",
                entry.path().display(),
                dst.display()
            );
        }
    }
    eprintln!("raw streams copied to {}", capture.display());
}

/// Verifies no `sleep` or `grok` process remains running inside the
/// container after a turn ends.
async fn assert_no_leftover_processes(driver: &DockerDriver, sandbox: &SandboxId) {
    let leftovers: Vec<_> = container_processes(driver, sandbox)
        .await
        .into_iter()
        .filter(|(_, cmd)| cmd.contains("sleep") || is_grok_process(cmd))
        .collect();
    assert!(
        leftovers.is_empty(),
        "no sleep or grok process may survive turn teardown: {leftovers:?}"
    );
}

/// Verifies the killed turn emitted `engine.died`, retried with one
/// continuation nudge, and recalled the first turn's codeword.
fn assert_crash_retry_events(events: &[Event], turns_before: usize) {
    assert!(
        completions(events) >= 2,
        "the session should complete after the nudge retry: {events:#?}"
    );
    let deaths = events
        .iter()
        .filter(|e| matches!(e, Event::EngineDied(d) if d.agent_id == "a1"))
        .count();
    assert_eq!(
        deaths, 1,
        "one engine.died for the killed turn: {events:#?}"
    );
    let new_turns: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::TurnStarted(t) if t.agent_id == "a1" => Some(t),
            _ => None,
        })
        .skip(turns_before)
        .collect();
    assert_eq!(
        new_turns.len(),
        2,
        "killed turn plus one nudge turn should add 2 TurnStarted events: {events:#?}"
    );
    assert!(
        !new_turns[0].nudge,
        "the killed turn should not be a nudge turn: {:?}",
        new_turns[0]
    );
    assert!(
        new_turns[1].nudge,
        "the retry turn should be a continuation nudge: {:?}",
        new_turns[1]
    );
    let answer = events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .expect("the completed session leaves a session.result");
    assert!(
        answer.contains(CRASH_CODEWORD),
        "the resumed nudge turn recalls the codeword: {answer:?}"
    );
    eprintln!("crash retry ok: answer {answer:?}");
}

/// Turn 1 establishes a codeword and finishes; turn 2 runs `sleep 60`
/// and has its grok process killed mid-turn with SIGKILL. ctx emits
/// `engine.died`, retries with one continuation nudge, recalls the
/// codeword in the final answer, and leaves no surviving `sleep` or
/// `grok` process in the container.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_killed_grok_turn_retries_with_nudge_and_keeps_history() {
    build_test_image().await;
    let engine = LiveEngine::grok_env();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let ctx = live_ctx(&state_dir, None).await;
    let sess = ctx
        .create_session(SessionSpec {
            engine: "grok".to_owned(),
            model: Some(MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: CRASH_SETUP_PROMPT.to_owned(),
            profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live grok crash-retry session {sid} created");
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let turns_before = events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
            .count();
        assert_eq!(turns_before, 1, "turn 1 ran one turn: {events:#?}");

        let sandbox = ctx
            .registry()
            .binding(&sid)
            .expect("the running session should have a bound sandbox");
        sess.send(CRASH_SLEEP_PROMPT).await.unwrap();
        wait_for_sleep_and_grok(&driver, &sandbox, STAGE_WAIT).await;

        let killed_pids = kill_grok_in_container(&driver, &sandbox).await;
        eprintln!("killed grok pids {killed_pids:?} mid-turn");

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completions(events) >= 2
                || events
                    .iter()
                    .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed))
        })
        .await;
        assert_crash_retry_events(&events, turns_before);
        assert_no_leftover_processes(&driver, &sandbox).await;
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    capture_all_raw(&state_dir, &sid, "crash-retry");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// Extracts the stopped command count and full message from a turn-end
/// info log (`commands stopped with it: N`).
fn stopped_command_count(events: &[Event]) -> Option<(usize, &str)> {
    const MARKER: &str = "commands stopped with it:";
    events.iter().find_map(|e| match e {
        Event::Log(log) if log.level == "info" => {
            let count = log
                .message
                .split_once(MARKER)?
                .1
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?;
            Some((count, log.message.as_str()))
        }
        _ => None,
    })
}

/// A watched grok turn that starts a background shell command
/// (`touch /workspace/bg-started && sleep 60` via the terminal tool
/// with `block_until_ms: 0`) and answers right away settles as
/// `completed` after the background grace window, creates the marker
/// file proving the command started, logs a non-zero stopped command
/// count at level `info`, emits no `engine.died`, and leaves no
/// surviving `sleep` or `grok` process in the container.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_grok_background_dev_server_dies_at_turn_end_live() {
    build_test_image().await;
    let engine = LiveEngine::grok_env();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let ctx = live_ctx(&state_dir, None).await;
    let sess = ctx
        .create_session(SessionSpec {
            engine: "grok".to_owned(),
            model: Some(MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: BG_DEV_SERVER_PROMPT.to_owned(),
            profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live grok bg-dev-server session {sid} created");
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, STAGE_WAIT, session_over).await;
        assert_eq!(completions(&events), 1, "the turn completes: {events:#?}");
        let deaths = events
            .iter()
            .filter(|e| matches!(e, Event::EngineDied(_)))
            .count();
        assert_eq!(
            deaths, 0,
            "no engine.died on a settled background turn: {events:#?}"
        );
        let stopped = stopped_command_count(&events);
        assert!(
            stopped.is_some(),
            "expected info log naming stopped background commands: {events:#?}"
        );
        let (stopped_count, stopped_log) = stopped.unwrap();
        assert!(
            stopped_count >= 1,
            "expected at least one stopped background command, got {stopped_count} \
             ({stopped_log:?}): {events:#?}"
        );
        let started_marker = state_dir
            .join("sessions")
            .join(&sid)
            .join("workspace/bg-started");
        assert!(
            started_marker.exists(),
            "expected the background command to create {}: {events:#?}",
            started_marker.display()
        );
        let answer = events
            .iter()
            .rev()
            .find_map(|e| match e {
                Event::SessionResult(r) => Some(r.text.as_str()),
                _ => None,
            })
            .expect("the completed session leaves a session.result");
        eprintln!(
            "bg dev server ok: count={stopped_count}, log={stopped_log:?}, answer={answer:?}"
        );

        let sandbox = ctx
            .registry()
            .binding(&sid)
            .expect("the settled session should still hold its sandbox before kill");
        assert_no_leftover_processes(&driver, &sandbox).await;
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    capture_all_raw(&state_dir, &sid, "bg-dev-server");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}
