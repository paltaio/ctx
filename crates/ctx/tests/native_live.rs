//! Live codex native-child observation, ignored by default: a root
//! turn's prompt makes the model spawn one collaboration child and wait
//! for it, and the child surfaces on the wire as an observe-only native
//! node - `agent.started` with source `native`, node-attributed
//! `task.update` traffic, `agent.finished` completed - while drive ops
//! naming the node answer invalid.
//!
//! Run explicitly (needs a logged-in host codex - `CODEX_HOME` is
//! honored - and the sandbox image build context):
//! `cargo test -p ctx --test native_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag and
//! destroys its sandbox even when an assertion fails. Credentials are
//! copied as opaque bytes; their contents are never read or printed.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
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
use ctx::engine::ExecSpec;
use ctx::sandbox::{DockerDriver, SandboxId};
use ctx::session::{SessionError, SessionManager};
use ctx::store::FsStore;
use ctx::wire::{
    AgentSource, AgentStatus, ContextBudget, ContextBudgetPolicy, Event, Policies, SessionState,
    TaskUpdate,
};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image and state seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_events::completions;
use common_image::TEST_TAG;
use common_live::{CODEX_MODEL, LiveEngine, build_test_image, seed_state, wait_until};

/// How long one stage may take; the run is two cheap-model turns, the
/// parent's and the spawned child's.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// At the pinned codex, the collaboration tools sit behind deferred tool
/// discovery: the model must load them through `tool_search` before it
/// can spawn. The prompt walks that path by name and bars the shell
/// path, or the session prologue's `ctx spawn` helper wins over the
/// native tools.
const SPAWN_PROMPT: &str = "First call the tool_search tool with the query 'agent' to load \
    the agent tools. Then call spawn_agent with the prompt 'Reply with the single word: \
    pong'. When it returns, call wait_agent for that agent. Do not run shell commands \
    yourself and do not use any ctx command. Finish by replying done.";

fn spawn_spec(engine: &LiveEngine) -> SessionSpec {
    SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(CODEX_MODEL.to_owned()),
        effort: Some("low".to_owned()),
        prompt: SPAWN_PROMPT.to_owned(),
        profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

fn test_config(state: &Path) -> Config {
    Config {
        state_dir: state.to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    }
}

/// Asserts the drive ops naming an observe-only node answer invalid.
async fn assert_observe_only(manager: &SessionManager, sid: &str, agent: &str) {
    let err = manager
        .send(sid, Some(agent), "hello", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
    let err = manager.interrupt(sid, Some(agent)).await.unwrap_err();
    assert!(
        matches!(err, SessionError::ObserveOnly { .. }),
        "got {err:?}"
    );
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_live_codex_child_surfaces_as_an_observe_only_native_node() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(spawn_spec(&engine)).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex native-child session {sid} created");

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        // The spawned child surfaces mid-turn as a tracked native node.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::AgentStarted(a) if a.source == AgentSource::Native))
        })
        .await;
        let node = events
            .iter()
            .find_map(|e| match e {
                Event::AgentStarted(a) if a.source == AgentSource::Native => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(node.parent_id.as_deref(), Some("a1"));
        assert_eq!(node.engine, "codex");
        assert_eq!(node.depth, 1);
        assert!(
            node.name.as_deref().is_some_and(|n| !n.is_empty()),
            "the node is named from the spawn prompt: {node:?}"
        );
        assert_eq!(node.model.as_deref(), Some(CODEX_MODEL));
        assert_eq!(node.effort, None, "no effort pin reaches an observed node");
        eprintln!(
            "native node {} opened, named {:?}",
            node.agent_id, node.name
        );

        // Observe-only: drive ops naming the node answer invalid.
        assert_observe_only(&manager, &sid, &node.agent_id).await;

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;

        // The prompt asked for exactly one child.
        let natives = events
            .iter()
            .filter(|e| matches!(e, Event::AgentStarted(a) if a.source == AgentSource::Native))
            .count();
        assert_eq!(natives, 1, "one spawn, one native node: {events:#?}");

        // The child's traffic rides node-attributed task updates, its
        // token snapshot among them, visible but uncounted.
        let updates: Vec<&TaskUpdate> = events
            .iter()
            .filter_map(|e| match e {
                Event::TaskUpdate(u) if u.agent_id == node.agent_id => Some(u),
                _ => None,
            })
            .collect();
        assert!(
            !updates.is_empty(),
            "the node carries task.update traffic: {events:#?}"
        );
        assert!(
            updates
                .iter()
                .any(|u| u.usage.as_ref().is_some_and(|usage| usage.tokens > 0)),
            "the child's token snapshot rides a node-attributed update: {updates:#?}"
        );

        let finished = events
            .iter()
            .find_map(|e| match e {
                Event::AgentFinished(f) if f.agent_id == node.agent_id => Some(f.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no agent.finished for the node: {events:#?}"));
        assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");
        eprintln!(
            "native child ok: node {} ran {} task updates, finished with {:?}",
            node.agent_id,
            updates.len(),
            finished.message
        );
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const BG_CHILD_CODEWORD: &str = "cobalt-sparrow-7";

const BG_CHILD_PROMPT: &str = "Follow these steps in order:\n\
    1. Call the tool_search tool with the query 'agent' to load the agent tools.\n\
    2. Call spawn_agent with the prompt 'Use your shell tool to run: sleep 5. Then reply \
    with exactly this single codeword: cobalt-sparrow-7'.\n\
    3. After spawn_agent returns an agent id, do NOT call wait_agent; reply with exactly: \
    spawned\n\
    4. Later, when the child's result arrives, reply with that codeword verbatim.\n\
    Do not run shell commands yourself and do not use any ctx command.";

fn quiet_ladder() -> Policies {
    Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            ceiling: 1.0,
            steps: Vec::new(),
            kill_at: 40.0,
        })),
        ..Policies::default()
    }
}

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

/// Asserts that a native child opened and completed after the parent's
/// initial reply, the session settled in one ctx turn, and `session.result`
/// carries the child's codeword.
fn assert_background_child_events(events: &[Event]) -> String {
    assert!(
        completions(events) >= 1,
        "the background-child session should complete: {events:#?}"
    );
    let node = events
        .iter()
        .find_map(|e| match e {
            Event::AgentStarted(a) if a.source == AgentSource::Native => Some(a.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected a native child agent.started: {events:#?}"));
    let (finished_pos, finished) = events
        .iter()
        .enumerate()
        .find_map(|(i, e)| match e {
            Event::AgentFinished(f) if f.agent_id == node.agent_id => Some((i, f.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected agent.finished for {}: {events:#?}", node.agent_id));
    assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");

    let first_parent_text_pos = events
        .iter()
        .position(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a1"))
        .unwrap_or_else(|| panic!("expected parent agent.text before child finished: {events:#?}"));
    assert!(
        first_parent_text_pos < finished_pos,
        "parent should emit its initial reply before the background child finishes: \
         first_parent_text={first_parent_text_pos}, child_finished={finished_pos}, events={events:#?}"
    );

    let turns = events
        .iter()
        .filter(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
        .count();
    assert_eq!(
        turns, 1,
        "the parent and background child result settle in one ctx turn: {events:#?}"
    );

    let result = events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r),
            _ => None,
        })
        .expect("the completed session leaves a session.result");
    assert!(
        result.text.contains(BG_CHILD_CODEWORD),
        "the background child codeword should reach session.result: {:?}",
        result.text
    );
    eprintln!(
        "background child ok: node {}, result={:?}",
        node.agent_id, result.text
    );
    node.agent_id
}

/// Verifies `sessions/<sid>/raw/t0001-a1` recorded at least two parent
/// `turn/completed` frames - the initial reply while the child was still
/// running and the empty `turn/start` wake nudge after the child finished.
fn assert_background_child_raw_turns(state_dir: &Path, sid: &str) {
    let raw_path = state_dir
        .join("sessions")
        .join(sid)
        .join("raw")
        .join("t0001-a1");
    let raw = fs::read_to_string(&raw_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", raw_path.display()));

    let mut parent_thread: Option<String> = None;
    let mut parent_completions = 0usize;
    let mut child_completions = 0usize;
    let mut child_completed_between_parent_turns = false;

    for line in raw.lines() {
        let Ok(frame) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if parent_thread.is_none()
            && let Some(tid) = frame
                .pointer("/result/thread/id")
                .and_then(serde_json::Value::as_str)
        {
            parent_thread = Some(tid.to_owned());
        }
        if frame.get("method").and_then(serde_json::Value::as_str) != Some("turn/completed") {
            continue;
        }
        let Some(tid) = frame
            .pointer("/params/threadId")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        if parent_thread.as_deref() == Some(tid) {
            if parent_completions >= 1 && child_completions >= 1 {
                child_completed_between_parent_turns = true;
            }
            parent_completions += 1;
        } else {
            child_completions += 1;
        }
    }

    assert!(
        parent_thread.is_some(),
        "expected parent thread id in {}",
        raw_path.display()
    );
    assert!(
        parent_completions >= 2,
        "expected at least two parent turn/completed frames in {}, got {parent_completions}",
        raw_path.display()
    );
    assert!(
        child_completed_between_parent_turns,
        "expected a child turn/completed between parent turn/completed frames in {} \
         (parent={parent_completions}, child={child_completions})",
        raw_path.display()
    );
    eprintln!(
        "raw background-child frames ok: parent_completions={parent_completions}, \
         child_completions={child_completions}"
    );
}

/// Asserts no `sleep` or `codex` process survives in the container after
/// turn teardown.
async fn assert_no_sleep_or_codex(driver: &DockerDriver, sandbox: &SandboxId) {
    let leftovers: Vec<_> = container_processes(driver, sandbox)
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
}

/// A watched codex turn spawns a child without waiting for it: the
/// app-server drive holds the process open until the child finishes,
/// delivers the child's result with an empty `turn/start` inside the
/// same ctx turn, surfaces the child's codeword in the final answer,
/// and leaves no surviving `sleep` or `codex` process in the container.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_live_codex_background_child_result_reaches_the_parent_answer() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: engine.id.to_owned(),
            model: Some(CODEX_MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: BG_CHILD_PROMPT.to_owned(),
            profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
            policies: Some(quiet_ladder()),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex background-child session {sid} created");

    let reads = FsStore::open(&state_dir).unwrap();
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completions(events) >= 1
                || events
                    .iter()
                    .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed))
        })
        .await;
        assert_background_child_events(&events);
        let sandbox = ctx
            .registry()
            .binding(&sid)
            .expect("the session should still have a bound sandbox");
        assert_no_sleep_or_codex(&driver, &sandbox).await;
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    capture_all_raw(&state_dir, &sid, "background-child");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
    assert_background_child_raw_turns(&state_dir, &sid);
}
