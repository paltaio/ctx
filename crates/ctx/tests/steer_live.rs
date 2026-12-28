//! Live `session.steer` delivery classes, ignored by default. A watched
//! codex turn takes a mid-turn steer as `injected` and the reply proves
//! the text joined the running turn; a spawned multi-agent v2 codex
//! child refuses mid-turn steer as unsupported and completes without
//! recording a steer; an unwatched codex turn degrades the steer to
//! `queued` and drains it as the next turn's prompt; a claude turn
//! queues and drains the same way; a watched grok or opencode turn
//! injects over its ACP drive as the codex one does; a `restart` steer on an
//! unwatched codex turn or a claude turn queues, interrupts the turn,
//! and runs as the next turn.
//!
//! Run explicitly (needs a logged-in host codex - `CODEX_HOME` is
//! honored - claude auth, `XAI_API_KEY` and `OPENROUTER_API_KEY` in the
//! test process env for the grok and opencode arms, and the sandbox image
//! build context):
//! `cargo test -p ctx --test steer_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag and
//! destroy their sandboxes even when an assertion fails. Credentials
//! are copied as opaque bytes; their contents are never read or
//! printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "test progress and observations go to the test log"
)]

use std::assert_matches;
use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::session::SessionError;
use ctx::store::FsStore;
use ctx::wire::{
    AgentSource, AgentStatus, ContextBudget, ContextBudgetPolicy, Delivery, ErrorCode, Event,
    Policies,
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
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_events::{completions, nth_turn_start};
use common_image::TEST_TAG;
use common_live::{
    CODEX_MODEL, LiveEngine, build_test_image, claude_model, seed_state, wait_until,
};

/// How long one stage may take; every stage is at most two cheap-model
/// turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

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

/// An armed context-budget ladder that never fires: the ceiling is the
/// whole window, no steps, the backstop out of reach. Arming it is what
/// puts codex turns on the watched app-server drive, where `turn/steer`
/// exists.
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

fn spec(engine: &LiveEngine, model: &str, prompt: &str, policies: Option<Policies>) -> SessionSpec {
    SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(model.to_owned()),
        effort: matches!(engine.id, "codex" | "grok").then(|| "low".to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
        policies,
        ..SessionSpec::default()
    }
}

/// The `agent.steered` records, in order.
fn steer_records(events: &[Event]) -> Vec<(&str, Delivery, &str)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentSteered(s) => Some((s.agent_id.as_str(), s.delivery, s.text.as_str())),
            _ => None,
        })
        .collect()
}

/// The agents that recorded an `agent.input` carrying the text.
fn inputs<'a>(events: &'a [Event], text: &str) -> Vec<&'a str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) if i.text == text => Some(i.agent_id.as_str()),
            _ => None,
        })
        .collect()
}

/// The latest completion's `session.result` text.
fn last_result_text(events: &[Event]) -> String {
    events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .expect("a completed session leaves a session.result")
}

/// One raw log per engine turn.
fn raw_turns(state: &Path, sid: &str) -> usize {
    fs::read_dir(state.join("sessions").join(sid).join("raw"))
        .unwrap()
        .count()
}

/// Waits for the agent's first tool call: the turn is past the drive
/// handshake and mid-flight inside its slow command.
async fn wait_tool_started(reads: &FsStore, sid: &str, agent: &str) {
    wait_until(reads, sid, STAGE_WAIT, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::ToolStarted(t) if t.agent_id == agent))
    })
    .await;
}

const INJECT_CODEWORD: &str = "STEER-INJ-9";

const INJECT_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 45\n\
    Then reply with one short line naming what you ran. If any later message names a \
    codeword, include that codeword verbatim in your final reply.";

/// A watched codex turn (ladder armed, app-server drive) takes a
/// mid-turn steer as `injected`: the accept records `agent.steered` and
/// the single `agent.input`, the turn never restarts, and the final
/// reply carries the steered codeword.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_mid_turn_steer_injects_into_the_live_watched_codex_turn() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(spec(
            &engine,
            CODEX_MODEL,
            INJECT_PROMPT,
            Some(quiet_ladder()),
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex watched-steer session {sid} created");

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let steer = format!(
        "Context notice: include the codeword {INJECT_CODEWORD} verbatim in your final reply."
    );
    let outcome = AssertUnwindSafe(async {
        wait_tool_started(&reads, &sid, "a1").await;

        let delivery = manager
            .steer(&sid, None, &steer, false)
            .await
            .unwrap()
            .delivery;
        assert_eq!(delivery, Delivery::Injected);
        eprintln!("main steer accepted as {delivery:?}");

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert_eq!(
            steer_records(&events),
            vec![("a1", Delivery::Injected, steer.as_str())]
        );
        assert_eq!(inputs(&events, &steer), vec!["a1"]);

        let text = last_result_text(&events);
        assert!(
            text.contains(INJECT_CODEWORD),
            "the steered instruction reached the running turn: {text:?}"
        );
        // One engine turn only: the text joined the turn in flight
        // rather than draining at a boundary.
        assert_eq!(raw_turns(state.path(), &sid), 1);
        eprintln!("result text: {text:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// At the pinned codex, the collaboration tools sit behind deferred
/// tool discovery: the model must load them through `tool_search`
/// before it can spawn. The prompt walks that path by name and bars the
/// shell path, or the session prologue's `ctx spawn` helper wins over
/// the native tools.
const CHILD_SPAWN_PROMPT: &str = "First call the tool_search tool with the query 'agent' to \
    load the agent tools. Then call spawn_agent with the prompt 'Use your shell tool to run: \
    sleep 45. Then reply with the single word: pong'. When it returns, call wait_agent for \
    that agent. Do not run shell commands yourself and do not use any ctx command. Finish by \
    replying done.";

const CHILD_STEER: &str = "Context notice: include the word quokka in your final reply.";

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

/// A spawned multi-agent v2 codex child opens as a native node,
/// refuses mid-turn steer with `unsupported` without recording
/// `agent.steered` or `agent.input`, completes, and refuses steer once
/// finished with `invalid`.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_live_codex_v2_child_refuses_mid_turn_steer_and_completes() {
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
        .create_session(spec(
            &engine,
            CODEX_MODEL,
            CHILD_SPAWN_PROMPT,
            Some(quiet_ladder()),
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex v2 child-steer session {sid} created");

    let manager = ctx.manager();
    let reads = FsStore::open(&state_dir).unwrap();
    let outcome = AssertUnwindSafe(async {
        // The spawned v2 child surfaces as a native node.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::AgentStarted(a) if a.source == AgentSource::Native))
        })
        .await;
        let child = events
            .iter()
            .find_map(|e| match e {
                Event::AgentStarted(a) if a.source == AgentSource::Native => {
                    Some(a.agent_id.clone())
                }
                _ => None,
            })
            .unwrap();
        eprintln!("native v2 child node {child} opened");

        // Multi-agent v2 children cannot take direct app-server input,
        // so steering while the child is open answers unsupported.
        let err = manager
            .steer(&sid, Some(&child), CHILD_STEER, false)
            .await
            .unwrap_err();
        assert_matches!(
            err,
            SessionError::SteerUnsupported { .. },
            "expected SteerUnsupported for v2 child, got {err:?}"
        );
        assert_eq!(err.wire_code(), ErrorCode::Unsupported);
        eprintln!("v2 child mid-turn steer refused as unsupported: {err}");

        // The child completes without any steer recorded.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == child))
        })
        .await;
        let finished = events
            .iter()
            .find_map(|e| match e {
                Event::AgentFinished(f) if f.agent_id == child => Some(f.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");

        // Once the child's node closes, the same target answers invalid.
        let err = manager
            .steer(&sid, Some(&child), "too late", false)
            .await
            .unwrap_err();
        assert!(
            matches!(err, SessionError::NotSteerable { .. }),
            "got {err:?}"
        );
        assert_eq!(err.wire_code(), ErrorCode::Invalid);

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert!(
            steer_records(&events).is_empty(),
            "refused steers record no agent.steered: {events:#?}"
        );
        assert!(
            inputs(&events, CHILD_STEER).is_empty(),
            "refused steers record no agent.input: {events:#?}"
        );
        eprintln!("v2 child steer ok: mid-turn unsupported, finished invalid, child completed");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    capture_all_raw(&state_dir, &sid, "v2-child-steer");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const DRAIN_CODEWORD: &str = "drift-anchor-5";

const SLOW_DONE_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 30\n\
    Then reply with exactly: done";

/// An unwatched codex turn (context budget off, `codex exec`) has no
/// mid-turn channel: the steer answers `queued`, holds the text through
/// the running turn, and drains it as the next turn's prompt.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn an_unwatched_live_codex_steer_queues_and_drains_at_the_boundary() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let policies = Policies {
        context_budget: Some(ContextBudgetPolicy::Off),
        ..Policies::default()
    };
    let sess = ctx
        .create_session(spec(&engine, CODEX_MODEL, SLOW_DONE_PROMPT, Some(policies)))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex unwatched-steer session {sid} created");

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let steer = format!("Reply with exactly this single word: {DRAIN_CODEWORD}");
    let outcome = AssertUnwindSafe(async {
        wait_tool_started(&reads, &sid, "a1").await;

        let delivery = manager
            .steer(&sid, None, &steer, false)
            .await
            .unwrap()
            .delivery;
        assert_eq!(delivery, Delivery::Queued, "the honest degrade");
        eprintln!("main steer accepted as {delivery:?}");

        // The boundary drains the queue into a second turn whose prompt
        // is the steered text; the session completes only after the
        // drained turn, with no intermediate completion.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert_eq!(
            steer_records(&events),
            vec![("a1", Delivery::Queued, steer.as_str())]
        );
        assert_eq!(inputs(&events, &steer), vec!["a1"]);
        assert_eq!(raw_turns(state.path(), &sid), 2);

        let text = last_result_text(&events);
        assert!(
            text.contains(DRAIN_CODEWORD),
            "the drained turn ran the steered text as its prompt: {text:?}"
        );
        eprintln!("second turn result: {text:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const RESTART_CODEWORD: &str = "basalt-finch-3";

/// A `restart` steer on a turn that takes no mid-turn input queues and
/// interrupts it: the reply says so, the turn settles as
/// `turn.interrupted`, and the next turn, resuming the engine's native
/// session, answers the steered text.
async fn restart_steer_interrupts_the_turn(
    engine: &LiveEngine,
    model: &str,
    prompt: &str,
    policies: Option<Policies>,
) {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(spec(engine, model, prompt, policies))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live {} restart-steer session {sid} created", engine.id);

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let steer = format!("Reply with exactly this single word: {RESTART_CODEWORD}");
    let outcome = AssertUnwindSafe(async {
        wait_tool_started(&reads, &sid, "a1").await;

        let ok = manager.steer(&sid, None, &steer, true).await.unwrap();
        assert_eq!(ok.delivery, Delivery::Queued);
        assert_eq!(ok.interrupted, Some(true), "the running turn was cut");
        eprintln!("restart steer accepted as {ok:?}");

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let interrupted = events
            .iter()
            .position(|e| matches!(e, Event::TurnInterrupted(t) if t.agent_id == "a1"))
            .expect("the slow turn settles as interrupted");
        let next = nth_turn_start(&events, "a1", 1).expect("the steer runs a turn of its own");
        assert!(interrupted < next);
        assert!(
            !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "the interrupt is not an engine death"
        );
        assert_eq!(
            steer_records(&events),
            vec![("a1", Delivery::Queued, steer.as_str())]
        );
        assert_eq!(raw_turns(state.path(), &sid), 2);
        let text = last_result_text(&events);
        assert!(
            text.contains(RESTART_CODEWORD),
            "the next turn answers the steered text: {text:?}"
        );
        eprintln!("restart turn result: {text:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// An unwatched codex turn (context budget off, `codex exec`) takes no
/// mid-turn input, so a `restart` steer interrupts it.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_live_codex_restart_steer_interrupts_the_unwatched_turn() {
    let policies = Policies {
        context_budget: Some(ContextBudgetPolicy::Off),
        ..Policies::default()
    };
    restart_steer_interrupts_the_turn(
        &LiveEngine::codex(),
        CODEX_MODEL,
        SLOW_DONE_PROMPT,
        Some(policies),
    )
    .await;
}

/// A claude turn never takes mid-turn input, so a `restart` steer
/// interrupts it and the next turn resumes the claude session.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_live_claude_restart_steer_interrupts_the_turn() {
    restart_steer_interrupts_the_turn(&LiveEngine::claude(), claude_model(), CLAUDE_PROMPT, None)
        .await;
}

const CLAUDE_CODEWORD: &str = "lantern-oak-4";

const CLAUDE_PROMPT: &str = "Use the Bash tool to run exactly this command: sleep 30\n\
    Then reply with exactly: done";

/// A claude main steer answers `queued` mid-turn and the text drains at
/// the next boundary as the following turn's plain prompt.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_live_claude_steer_queues_and_drains_at_the_next_boundary() {
    build_test_image().await;
    let engine = LiveEngine::claude();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(spec(&engine, claude_model(), CLAUDE_PROMPT, None))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live claude steer session {sid} created");

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let steer = format!("Reply with exactly this single word: {CLAUDE_CODEWORD}");
    let outcome = AssertUnwindSafe(async {
        wait_tool_started(&reads, &sid, "a1").await;

        let delivery = manager
            .steer(&sid, None, &steer, false)
            .await
            .unwrap()
            .delivery;
        assert_eq!(delivery, Delivery::Queued);
        eprintln!("main steer accepted as {delivery:?}");

        // The boundary drains the queue into a second turn; the session
        // completes only after it.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert_eq!(
            steer_records(&events),
            vec![("a1", Delivery::Queued, steer.as_str())]
        );
        assert_eq!(inputs(&events, &steer), vec!["a1"]);
        assert_eq!(raw_turns(state.path(), &sid), 2);

        let text = last_result_text(&events);
        assert!(
            text.contains(CLAUDE_CODEWORD),
            "the drained turn ran the steered text as its prompt: {text:?}"
        );
        eprintln!("second turn result: {text:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const GROK_CODEWORD: &str = "STEER-INJ-G4";

const GROK_INJECT_PROMPT: &str = "Use your terminal tool to run exactly this single command: \
    sleep 45\nThen reply with one short line naming what you ran. If any later message names a \
    codeword, include that codeword verbatim in your final reply.";

/// Steers a watched turn (ladder armed, ACP drive) while its shell command
/// sleeps. The accept records `agent.steered` and the single
/// `agent.input`, the turn never restarts, and the final reply carries the
/// codeword: the engine drains the text at the model call after the
/// command.
async fn steer_injects_into_the_watched_turn(engine: &LiveEngine, prompt: &str, codeword: &str) {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(spec(engine, engine.model, prompt, Some(quiet_ladder())))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live {} watched-steer session {sid} created", engine.id);

    let manager = ctx.manager();
    let reads = FsStore::open(state.path()).unwrap();
    let steer =
        format!("Context notice: include the codeword {codeword} verbatim in your final reply.");
    let outcome = AssertUnwindSafe(async {
        wait_tool_started(&reads, &sid, "a1").await;

        let delivery = manager
            .steer(&sid, None, &steer, false)
            .await
            .unwrap()
            .delivery;
        assert_eq!(delivery, Delivery::Injected);
        eprintln!("main steer accepted as {delivery:?}");

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert_eq!(
            steer_records(&events),
            vec![("a1", Delivery::Injected, steer.as_str())]
        );
        assert_eq!(inputs(&events, &steer), vec!["a1"]);

        let text = last_result_text(&events);
        assert!(
            text.contains(codeword),
            "the steered instruction reached the running turn: {text:?}"
        );
        // One engine turn only: the text joined the turn in flight
        // rather than draining at a boundary.
        assert_eq!(raw_turns(state.path(), &sid), 1);
        eprintln!("result text: {text:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_mid_turn_steer_injects_into_the_live_watched_grok_turn() {
    steer_injects_into_the_watched_turn(&LiveEngine::grok_env(), GROK_INJECT_PROMPT, GROK_CODEWORD)
        .await;
}

/// The content filter in front of the pin model blocks `STEER-INJ` names.
const OPENCODE_CODEWORD: &str = "kite-string-8";

const OPENCODE_INJECT_PROMPT: &str = "Use your shell tool to run exactly this single command: \
    sleep 45\nThen reply with one short line naming what you ran. If any later message names a \
    codeword, include that codeword verbatim in your final reply.";

#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_mid_turn_steer_injects_into_the_live_watched_opencode_turn() {
    steer_injects_into_the_watched_turn(
        &LiveEngine::opencode(),
        OPENCODE_INJECT_PROMPT,
        OPENCODE_CODEWORD,
    )
    .await;
}
