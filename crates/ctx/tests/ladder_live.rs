//! Live context-ladder smokes, ignored by default. The claude smoke
//! runs one multi-tool turn under a tiny working ceiling, the first
//! threshold arms mid-turn, the `PostToolUse` hook delivers its message
//! through `--settings`, and the agent's reply proves the delivery by
//! echoing a codeword only the escalation message contains. The codex
//! smokes drive `codex app-server`: one proves a `turn/steer` step
//! reaches the running turn, the other that the kill backstop's
//! `turn/interrupt` classifies as the ladder's engine death and the
//! handoff resume completes.
//!
//! Run explicitly (needs claude auth, a logged-in host codex, and the
//! sandbox image build context):
//! `cargo test -p ctx --test ladder_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag and
//! destroys its sandbox even when an assertion fails. Credentials are
//! copied as opaque bytes; their contents are never read or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::engine::Engine;
use ctx::engine::claude::ClaudeEngine;
use ctx::store::FsStore;
use ctx::wire::{ContextBudget, ContextBudgetPolicy, ContextStep, Event, Policies, SessionState};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image and profile seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_image::TEST_TAG;
use common_live::{
    LiveEngine, build_test_image, claude_model, seed_state, session_result, wait_until,
};

const CODEWORD: &str = "LADDER-ACK-7";

const PROMPT: &str = "Run these three commands as three separate Bash tool calls, in order, \
    waiting for each result before the next: `echo one`, then `echo two`, then `echo three`. \
    Then reply with one short line naming what you ran. If any message instructs you to \
    include a codeword, include that codeword verbatim in your final reply.";

/// The ceiling is 2% of the model's window - 4000 tokens on a 200k
/// window, with the first threshold at 400 - so the opening system prompt
/// alone crosses the threshold, arming the step before the first tool
/// call. The kill backstop is
/// pushed out of reach so the smoke never interrupts the turn.
fn ladder() -> Policies {
    Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            ceiling: 0.02,
            steps: vec![ContextStep {
                at: 0.1,
                message: format!(
                    "Context notice: include the codeword {CODEWORD} verbatim in your \
                     final reply."
                ),
            }],
            kill_at: 40.0,
        })),
        ..Policies::default()
    }
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_threshold_message_reaches_the_live_agent_mid_turn() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let spec = SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        effort: None,
        prompt: PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        policies: Some(ladder()),
        ..SessionSpec::default()
    };
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("ladder session {sid} created");
    let store = FsStore::open(state.path()).unwrap();

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&store, &sid, Duration::from_mins(5), |events| {
            events.iter().any(|e| {
                matches!(e, Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed)
            })
        })
        .await;
        assert!(
            events.iter().any(|e| matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed)),
            "the session completes: {events:#?}"
        );

        let usage: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::ContextUsage(u) => Some(u.clone()),
                _ => None,
            })
            .collect();
        assert!(!usage.is_empty(), "context.usage events appear");
        assert_eq!(
            Some(usage[0].window),
            ClaudeEngine::new().context_window(claude_model()),
            "turn 1 arms on the window named by the model"
        );
        for snapshot in &usage {
            assert_eq!(snapshot.agent_id, "a1");
            assert_eq!(
                snapshot.ceiling,
                (snapshot.window + 25) / 50,
                "the ceiling is 2% of the window"
            );
            assert!(snapshot.tokens > 0);
        }
        eprintln!(
            "context.usage snapshots: {:?}",
            usage.iter().map(|u| u.tokens).collect::<Vec<_>>()
        );

        let (text, _) = session_result(&events).expect("the session yields a result");
        assert!(
            text.contains(CODEWORD),
            "the escalation message reached the agent: {text:?}"
        );

        // One engine turn only, so the codeword cannot have arrived via
        // the turn-end injection fallback: the hook delivered it mid-turn.
        let session_dir = state.path().join("sessions").join(&sid);
        let turns = std::fs::read_dir(session_dir.join("raw")).unwrap().count();
        assert_eq!(turns, 1, "the codeword arrived within the first turn");

        // The in-sandbox hook (uid 1000) recorded the delivery in the
        // host-visible ack file.
        let ack: serde_json::Value = serde_json::from_slice(
            &std::fs::read(session_dir.join("run/ladder-a1.ack.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ack["step"], 1, "the hook bumped the ack");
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

/// Default-denied tools the CLI registers headless, so their absence
/// from `system/init` tools proves the deny list applied.
const HEADLESS_DENIED: [&str; 6] = [
    "SendMessage",
    "ListAgents",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Monitor",
];

/// The engine-settings surface live, with the shipped default deny list
/// active (no `[engines.claude.settings]` in config) and every switch
/// at its default: one real session proves a default-denied tool that is
/// observable headless (`SendMessage`) absent from the turn's
/// `system/init` tools in the raw log, and the steer ladder still
/// firing through the merged per-agent settings file - the
/// merged-settings regression check.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn the_default_deny_rides_the_merged_file_and_the_ladder_still_fires() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let spec = SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        effort: None,
        prompt: PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        policies: Some(ladder()),
        ..SessionSpec::default()
    };
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("settings-surface session {sid} created");
    let store = FsStore::open(state.path()).unwrap();

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&store, &sid, Duration::from_mins(5), |events| {
            events.iter().any(|e| {
                matches!(e, Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed)
            })
        })
        .await;
        assert!(
            events.iter().any(|e| matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed)),
            "the session completes: {events:#?}"
        );
        let session_dir = state.path().join("sessions").join(&sid);

        // The merged file on disk carries both tenants.
        let merged: serde_json::Value = serde_json::from_slice(
            &std::fs::read(session_dir.join("run/settings-a1.json")).unwrap(),
        )
        .unwrap();
        assert!(
            merged["hooks"]["PostToolUse"].is_array(),
            "the ladder tenant is present: {merged}"
        );
        let deny = merged["permissions"]["deny"].as_array().unwrap();
        assert!(
            deny.iter().any(|n| n == "SendMessage"),
            "the surface tenant carries the default deny: {merged}"
        );

        // (a) The default deny removed SendMessage from the model's
        // context: the turn's system/init line lists the offered tools.
        let raw = std::fs::read_to_string(session_dir.join("raw/t0001-a1")).unwrap();
        let init = raw
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|v| v["type"] == "system" && v["subtype"] == "init")
            .expect("the raw log carries the init line");
        let tools: Vec<&str> = init["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.as_str())
            .collect();
        assert!(tools.contains(&"Bash"), "the tool list parsed: {tools:?}");
        for denied in HEADLESS_DENIED {
            assert!(
                !tools.contains(&denied),
                "{denied} left init.tools under the default deny: {tools:?}"
            );
        }
        assert!(
            tools.contains(&"Workflow"),
            "switches stay off: the workflow surface survives: {tools:?}"
        );
        eprintln!("init.tools ({}): {tools:?}", tools.len());

        // (b) The ladder still fires through the merged file: the
        // codeword reached the model mid-turn.
        let (text, _) = session_result(&events).expect("the session yields a result");
        assert!(
            text.contains(CODEWORD),
            "the escalation message reached the agent: {text:?}"
        );
        let turns = std::fs::read_dir(session_dir.join("raw")).unwrap().count();
        assert_eq!(turns, 1, "the codeword arrived within the first turn");
        let ack: serde_json::Value = serde_json::from_slice(
            &std::fs::read(session_dir.join("run/ladder-a1.ack.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(ack["step"], 1, "the hook bumped the ack");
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

// The codex app-server drive, live.

/// Builds a live ctx over a state dir seeded with the codex profile.
async fn codex_ctx() -> (tempfile::TempDir, ctx::Ctx) {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::codex()).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    (state, ctx)
}

fn codex_spec(prompt: &str, policies: Policies) -> SessionSpec {
    SessionSpec {
        engine: "codex".to_owned(),
        model: Some(LiveEngine::codex().model.to_owned()),
        effort: Some("low".to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        policies: Some(policies),
        ..SessionSpec::default()
    }
}

/// Waits for the session to reach a terminal state and returns the log.
async fn wait_terminal(store: &FsStore, sid: &str) -> Vec<Event> {
    wait_until(store, sid, Duration::from_mins(5), |events| {
        events.iter().any(|e| {
            matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed || s.state == SessionState::Failed)
        })
    })
    .await
}

/// The window is runtime-reported (272000 x 95% effective cap = 258400),
/// so C sits near 5k tokens and the first threshold near 500: the first
/// request's usage snapshot crosses it, steering the step into the
/// running turn. The kill backstop is pushed out of reach.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_steered_step_reaches_the_live_codex_agent_mid_turn() {
    let (state, ctx) = codex_ctx().await;
    let policies = Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            ceiling: 0.02,
            steps: vec![ContextStep {
                at: 0.1,
                message: format!(
                    "Context notice: include the codeword {CODEWORD} verbatim in your \
                     final reply."
                ),
            }],
            kill_at: 40.0,
        })),
        ..Policies::default()
    };
    let mut spec = codex_spec(PROMPT, policies);
    spec.system_prompt_extra = Some(format!(
        "Always include the codeword {PROLOGUE_CODEWORD} verbatim in your final reply."
    ));
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("codex ladder session {sid} created");
    let store = FsStore::open(state.path()).unwrap();

    let outcome = AssertUnwindSafe(async {
        let events = wait_terminal(&store, &sid).await;
        assert!(
            events.iter().any(|e| matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed)),
            "the session completes: {events:#?}"
        );

        let usage: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::ContextUsage(u) => Some(u.clone()),
                _ => None,
            })
            .collect();
        assert!(!usage.is_empty(), "context.usage events appear");
        for snapshot in &usage {
            assert_eq!(snapshot.agent_id, "a1");
            assert!(
                snapshot.window >= 100_000,
                "the window is runtime-reported: {snapshot:?}"
            );
            assert!(snapshot.ceiling > 0 && snapshot.tokens > 0);
        }
        eprintln!(
            "context.usage snapshots: {:?} (window {})",
            usage.iter().map(|u| u.tokens).collect::<Vec<_>>(),
            usage[0].window
        );

        let (text, _) = session_result(&events).expect("the session yields a result");
        assert!(
            text.contains(CODEWORD),
            "the steered message reached the agent: {text:?}"
        );
        assert!(
            text.contains(PROLOGUE_CODEWORD),
            "the AGENTS.md prologue reached the model: {text:?}"
        );

        // One engine turn only, so the codeword cannot have arrived via
        // the turn-end injection fallback: turn/steer delivered it into
        // the running turn.
        let session_dir = state.path().join("sessions").join(&sid);
        let turns = std::fs::read_dir(session_dir.join("raw")).unwrap().count();
        assert_eq!(turns, 1, "the codeword arrived within the first turn");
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

/// Rides `system_prompt_extra` into the session prologue, which codex
/// reads through the session-owned `CODEX_HOME/AGENTS.md`: the reply
/// echoing it proves the merged instructions reached the model under
/// app-server.
const PROLOGUE_CODEWORD: &str = "AGENTS-ACK-3";

const BACKSTOP_PROMPT: &str = "Use your shell tool to run exactly this command: sleep 60\n\
    Then reply with exactly: done";

/// The kill backstop on the drive: C sits near 5k tokens and `kill_at`
/// 1.0 puts the backstop under the first request's usage, so the first
/// snapshot fires `turn/interrupt` while the sleep runs. The interrupt
/// classifies as the ladder's engine death, the handoff resume runs
/// unwatched over `codex exec resume`, and the session completes.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn the_backstop_interrupts_the_live_codex_turn_and_hands_off() {
    let (state, ctx) = codex_ctx().await;
    let policies = Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            ceiling: 0.02,
            steps: Vec::new(),
            kill_at: 1.0,
        })),
        ..Policies::default()
    };
    let sess = ctx
        .create_session(codex_spec(BACKSTOP_PROMPT, policies))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("codex backstop session {sid} created");
    let store = FsStore::open(state.path()).unwrap();

    let outcome = AssertUnwindSafe(async {
        let events = wait_terminal(&store, &sid).await;
        let deaths: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::EngineDied(a) => Some(a.detail.as_str()),
                _ => None,
            })
            .collect();
        let resumed: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::EngineResumed(a) => Some(a.detail.as_str()),
                _ => None,
            })
            .collect();
        eprintln!("deaths: {deaths:?}; resumes: {resumed:?}");
        assert_eq!(
            deaths.first().copied(),
            Some("context-budget backstop interrupted the turn"),
            "the interrupt classifies as the ladder's engine death: {events:#?}"
        );
        assert_eq!(
            deaths
                .iter()
                .filter(|d| d.contains("context-budget"))
                .count(),
            1,
            "the disarmed ladder never re-kills"
        );
        assert_eq!(
            resumed.first().copied(),
            Some("resuming with a handoff nudge")
        );
        assert!(
            events.iter().any(|e| matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed)),
            "the handoff resume completes the session: {events:#?}"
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
