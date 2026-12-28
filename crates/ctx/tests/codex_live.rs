//! Live codex adapter test against the local daemon, ignored by
//! default: the adapter's own turn commands run real codex turns in a
//! sandbox, the parser normalizes the streams, a second turn resumes
//! the harvested thread, a turn streams reasoning summaries, a
//! mid-turn kill classifies interrupted, and a watched session's async
//! question surfaces and its answer runs a new turn.
//!
//! Run explicitly (needs a logged-in host codex - `CODEX_HOME` is
//! honored - and the sandbox image build context):
//! `cargo test -p ctx --test codex_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials are copied as opaque bytes; their contents are never read
//! or printed.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, TurnEnd, TurnSpec};
use ctx::sandbox::{DockerDriver, ExecStream, SandboxDriver, SandboxId};
use ctx::store::FsStore;
use ctx::wire::{ContextBudget, ContextBudgetPolicy, Event, Policies, SessionState};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
#[path = "common/exec.rs"]
mod common_exec;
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
use common_image::TEST_TAG;
use common_live::{
    CODEX_MODEL, LiveEngine, RECALL_PROMPT, build_test_image, run_turn, seed_state, wait_until,
    with_live_session,
};
use ctx::image::cache::{BinaryCache, CODEX_PIN};

const MARKER_PROMPT: &str = "Create the file /workspace/marker.txt containing exactly this \
    single line: ctx-live-check\nThen reply with exactly: done";

const SLEEP_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 30\n\
    Then reply with exactly: done";

const REASONING_PROMPT: &str = "Compute 928 * 927 and reply with just the number.";

fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: CODEX_MODEL.to_owned(),
        effort: Some("low".to_owned()),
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

/// Authors the adapter's session-owned files into the session's
/// engine-state dir, as the session manager does before the first turn,
/// so codex reads its pinned config through the profile's shadow
/// symlinks.
fn author_session_files(state: &Path, sid: &str, engine: &CodexEngine) {
    let dir = state.join("sessions").join(sid).join("engine/codex");
    for file in engine.session_files(None, None, &ProfileAuth::default()) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
}

/// The `rollout-*.jsonl` transcripts under a directory tree.
fn rollout_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(rollout_files(&path));
        } else if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.starts_with("rollout-") && name.ends_with(".jsonl")
        }) {
            found.push(path);
        }
    }
    found
}

/// Asserts the turn's rollout traveled through the profile's `sessions`
/// symlink into session-owned state on the host.
fn assert_rollout_landed(state: &Path, sid: &str, profile_dir: &Path) {
    let sessions = state
        .join("sessions")
        .join(sid)
        .join("engine/codex/sessions");
    let rollouts = rollout_files(&sessions);
    assert!(
        !rollouts.is_empty(),
        "a rollout should land under {}",
        sessions.display()
    );
    let link = fs::symlink_metadata(profile_dir.join("sessions")).unwrap();
    assert!(
        link.file_type().is_symlink(),
        "the profile's sessions entry should still be a symlink"
    );
    eprintln!("rollout landed: {}", rollouts[0].display());
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn adapter_turns_run_tools_and_resume_in_the_sandbox() {
    with_live_session(&LiveEngine::codex(), MARKER_PROMPT, async |live| {
        let engine = CodexEngine::new();
        author_session_files(live.state.path(), &live.sid, &engine);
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
            .expect("the stream should carry the thread id");
        let usage = outcome
            .usage
            .expect("turn.completed should carry the usage");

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
        let normalized = ["bash", "edit", "web_search"];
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

        assert_rollout_landed(live.state.path(), &live.sid, &live.profile_dir);
        eprintln!(
            "turn 1 ok: thread {session}, {} tool calls, {} in / {} out tokens",
            started.len(),
            usage.input_tokens,
            usage.output_tokens
        );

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
            "the resumed turn re-emits the same thread id"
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

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_turn_streams_reasoning_events() {
    with_live_session(&LiveEngine::codex(), REASONING_PROMPT, async |live| {
        let engine = CodexEngine::new();
        author_session_files(live.state.path(), &live.sid, &engine);
        let (events, outcome) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &turn_spec(None, REASONING_PROMPT),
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
            !summaries.is_empty(),
            "the authored config requests detailed reasoning summaries, so the \
             turn streams agent.reasoning; events: {events:?}"
        );
        let usage = outcome
            .usage
            .expect("turn.completed should carry the usage");
        eprintln!(
            "reasoning ok: {} summaries, {} in / {} out tokens",
            summaries.len(),
            usage.input_tokens,
            usage.output_tokens
        );
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_kill_mid_turn_classifies_interrupted() {
    with_live_session(&LiveEngine::codex(), SLEEP_PROMPT, async |live| {
        let engine = CodexEngine::new();
        author_session_files(live.state.path(), &live.sid, &engine);
        let exec = engine.turn_command(&turn_spec(None, SLEEP_PROMPT));
        let mut handle = live
            .driver
            .exec(&live.sandbox, &exec)
            .await
            .expect("the turn exec should start");

        // Read the stream until the sleep command is announced, so the
        // kill lands mid-turn while the command runs.
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        loop {
            let chunk = tokio::time::timeout(Duration::from_mins(5), handle.next_chunk())
                .await
                .expect("the stream should announce the command within five minutes")
                .expect("the exec stream should read");
            assert!(
                chunk.is_some(),
                "the turn ended before running the command; stdout: {}",
                String::from_utf8_lossy(&stdout)
            );
            let chunk = chunk.unwrap();
            match chunk.stream {
                ExecStream::Stdout => stdout.extend(chunk.bytes),
                ExecStream::Stderr => stderr.extend(chunk.bytes),
            }
            if String::from_utf8_lossy(&stdout).contains("command_execution") {
                break;
            }
        }
        handle.kill().await;
        while let Ok(Some(chunk)) = handle.next_chunk().await {
            if chunk.stream == ExecStream::Stdout {
                stdout.extend(chunk.bytes);
            }
        }
        let code = handle.wait().await.expect("the exit code should report");
        assert_ne!(code, 0, "a killed turn does not exit clean");

        let stdout = String::from_utf8_lossy(&stdout);
        let mut parser = engine.parser();
        for line in stdout.lines() {
            parser.feed_line(line);
        }
        let outcome = parser.finish();
        assert_eq!(
            outcome.end,
            Some(TurnEnd::Interrupted),
            "a stream truncated mid-turn classifies interrupted; stdout: {stdout}"
        );
        assert!(
            outcome.engine_session.is_some(),
            "the thread id was harvested before the kill, so a resume stays possible"
        );
        eprintln!(
            "kill ok: exit {code}, thread {:?}, stderr: {:?}",
            outcome.engine_session,
            String::from_utf8_lossy(&stderr)
        );
    })
    .await;
}

#[tokio::test]
#[ignore = "requires codex credentials on the host"]
async fn usage_answers_the_live_rate_limit_query() {
    let (state, profile_dir) = seed_state(&LiveEngine::codex()).await;
    let bin = BinaryCache::new(state.path()).binary_path("codex", CODEX_PIN);
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let usage = engine
        .usage(&ctx::engine::Profile {
            name: "default".to_owned(),
            dir: profile_dir,
        })
        .await
        .expect("the rate-limit query should answer");
    // The payload carries account-financial values; only its key names
    // are inspected or printed.
    let keys: Vec<&String> = usage
        .detail
        .as_object()
        .expect("the report is an object")
        .keys()
        .collect();
    assert!(
        keys.iter().any(|k| *k == "rateLimits"),
        "the report carries rateLimits: {keys:?}"
    );
    eprintln!("usage ok: keys {keys:?}, fetched_at {}", usage.fetched_at);
}

#[tokio::test]
#[ignore = "requires codex credentials on the host"]
async fn models_answer_the_live_catalog_query() {
    let (state, profile_dir) = seed_state(&LiveEngine::codex()).await;
    let bin = BinaryCache::new(state.path()).binary_path("codex", CODEX_PIN);
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let models = engine
        .models(&ctx::engine::Profile {
            name: "default".to_owned(),
            dir: profile_dir,
        })
        .await
        .expect("the model listing should answer");
    assert!(!models.is_empty(), "the account serves at least one model");
    assert!(
        models.iter().any(|m| m.id == CODEX_MODEL),
        "the pinned test model is listed: {models:?}"
    );
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    eprintln!("models ok: {ids:?}");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn the_guard_refuses_a_protected_rm_live() {
    common_guard::assert_guard_refuses_live(&LiveEngine::codex(), Some("low")).await;
}

const ASYNC_ASK_PROMPT: &str = "Before you finish, ask the user (using your tool for asking \
    the user a question without waiting) which of two colors they prefer, red or blue, then \
    reply with one word: done. Do not run shell commands.";

fn completions(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
        .count()
}

/// The async-question session: an armed ladder that never fires keeps
/// its turns on the watched app-server drive.
fn async_ask_spec() -> SessionSpec {
    SessionSpec {
        engine: "codex".to_owned(),
        model: Some(CODEX_MODEL.to_owned()),
        effort: Some("low".to_owned()),
        prompt: ASYNC_ASK_PROMPT.to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 1.0,
                steps: Vec::new(),
                kill_at: 40.0,
            })),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    }
}

/// A watched codex turn's async question lands on the question surface
/// as `async: true` with no `agent.text`, the session completes with it
/// open, and the answer revives the root with the rendered text as its
/// one `agent.input`, running a new turn. The model's first call may be
/// rejected by codex and retried; only the accepted call maps. The raw
/// streams are copied into `CTX_LIVE_CAPTURE_DIR` when set.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn an_async_question_surfaces_and_its_answer_runs_a_new_turn() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(async_ask_spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex async-question session {sid} created");
    let reads = FsStore::open(&state_dir).unwrap();
    let wait = Duration::from_mins(5);

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, wait, |events| completions(events) >= 1).await;
        let Some(asked) = events.iter().find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.clone()),
            _ => None,
        }) else {
            panic!("the model asked no question: {events:#?}");
        };
        eprintln!("question.asked {asked:?}");
        assert!(asked.r#async, "{asked:?}");
        assert_eq!(asked.questions.len(), 1, "one question per form: {asked:?}");
        let question = &asked.questions[0];
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentText(t) if t.text.contains(&question.prompt))),
            "the question rides no agent.text: {events:#?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::SessionState(s)
                if matches!(s.state, SessionState::WaitingInput | SessionState::Suspended))),
            "the question holds nothing open: {events:#?}"
        );

        let key = question.id.clone();
        let answer = match question
            .options
            .as_ref()
            .and_then(|options| options.first())
        {
            Some(option) => serde_json::json!({ (key): {"selected": [option.label.clone()]} }),
            None => serde_json::json!({ (key): {"text": "blue"} }),
        };
        sess.answer(&asked.question_id, answer).await.unwrap();

        let events = wait_until(&reads, &sid, wait, |events| completions(events) >= 2).await;
        let prefix = format!("[ctx] Answer to question {} (", asked.question_id);
        let answered: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentInput(i) if i.text.starts_with(&prefix) => Some(i.text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(answered.len(), 1, "{events:#?}");
        assert!(!events.iter().any(|e| matches!(e, Event::AgentSteered(_))));
        let turns = events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
            .count();
        assert_eq!(turns, 2, "the answer runs a new turn");
        eprintln!("answer delivered as {:?}", answered[0]);
    })
    .catch_unwind()
    .await;

    if let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR") {
        let capture = PathBuf::from(capture);
        fs::create_dir_all(&capture).unwrap();
        let raw = state_dir.join("sessions").join(&sid).join("raw");
        for entry in fs::read_dir(&raw).into_iter().flatten().flatten() {
            let name = format!("async-question-{}", entry.file_name().to_string_lossy());
            fs::copy(entry.path(), capture.join(name)).unwrap();
        }
        eprintln!("raw streams copied to {}", capture.display());
    }
    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const CRASH_CODEWORD: &str = "amber-falcon-9";

const CRASH_SETUP_PROMPT: &str = "Remember this codeword for later in this session: \
    amber-falcon-9\nDo not use any tools. Reply with exactly: noted";

const CRASH_SLEEP_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 60\n\
    After it finishes, reply with the codeword from earlier in this session verbatim.";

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

/// Kills a running codex process inside the container with SIGKILL to
/// simulate an abrupt mid-turn crash. Returns the killed pids.
async fn kill_codex_in_container(driver: &DockerDriver, sandbox: &SandboxId) -> Vec<u32> {
    let procs = container_processes(driver, sandbox).await;
    let pids: Vec<u32> = procs
        .iter()
        .filter(|(_, cmd)| {
            cmd.split_whitespace()
                .next()
                .is_some_and(|argv0| argv0 == "codex" || argv0.ends_with("/codex"))
        })
        .map(|(pid, _)| *pid)
        .collect();
    assert!(
        !pids.is_empty(),
        "expected a running codex process to kill; saw: {procs:?}"
    );
    let kill_args: Vec<String> = std::iter::once("-9".to_owned())
        .chain(pids.iter().map(ToString::to_string))
        .collect();
    let mut argv = vec!["kill".to_owned()];
    argv.extend(kill_args);
    let spec = ExecSpec::Sandbox {
        argv,
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let (code, _, stderr) = common_exec::run(driver, sandbox, &spec).await;
    assert_eq!(code, 0, "kill -9 on codex failed: {stderr}");
    pids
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

/// Polls `/proc` in the container until both `sleep 60` and a `codex`
/// process are running together.
async fn wait_for_sleep_and_codex(driver: &DockerDriver, sandbox: &SandboxId, wait: Duration) {
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        let procs = container_processes(driver, sandbox).await;
        let sleeping = procs.iter().any(|(_, cmd)| cmd.contains("sleep 60"));
        let has_codex = procs.iter().any(|(_, cmd)| {
            cmd.split_whitespace()
                .next()
                .is_some_and(|argv0| argv0 == "codex" || argv0.ends_with("/codex"))
        });
        if sleeping && has_codex {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "sleep 60 and codex never appeared together in the container; saw: {procs:?}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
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
    let [killed_turn, retry_turn] = new_turns.as_slice() else {
        panic!(
            "killed turn plus one nudge turn should add 2 TurnStarted events, got {}: {events:#?}",
            new_turns.len()
        );
    };
    assert!(
        !killed_turn.nudge,
        "the killed turn should not be a nudge turn: {killed_turn:?}"
    );
    assert!(
        retry_turn.nudge,
        "the retry turn should be a continuation nudge: {retry_turn:?}"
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
/// and has its codex process killed mid-turn with SIGKILL. ctx emits
/// `engine.died`, retries with one continuation nudge, recalls the
/// codeword in the final answer, and leaves no surviving `sleep` or
/// `codex` process in the container.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_killed_codex_turn_retries_with_nudge_and_keeps_history() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: "codex".to_owned(),
            model: Some(CODEX_MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: CRASH_SETUP_PROMPT.to_owned(),
            profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex crash-retry session {sid} created");
    let reads = FsStore::open(&state_dir).unwrap();
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let wait = Duration::from_mins(5);

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, wait, |events| completions(events) >= 1).await;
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
        wait_for_sleep_and_codex(&driver, &sandbox, wait).await;

        let killed_pids = kill_codex_in_container(&driver, &sandbox).await;
        eprintln!("killed codex pids {killed_pids:?} mid-turn");

        let events = wait_until(&reads, &sid, wait, |events| {
            completions(events) >= 2
                || events
                    .iter()
                    .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed))
        })
        .await;
        assert_crash_retry_events(&events, turns_before);

        let leftovers: Vec<_> = container_processes(&driver, &sandbox)
            .await
            .into_iter()
            .filter(|(_, cmd)| {
                cmd.contains("sleep")
                    || cmd
                        .split_whitespace()
                        .next()
                        .is_some_and(|argv0| argv0 == "codex" || argv0.ends_with("/codex"))
            })
            .collect();
        assert!(
            leftovers.is_empty(),
            "no sleep or codex process may survive turn teardown: {leftovers:?}"
        );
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
