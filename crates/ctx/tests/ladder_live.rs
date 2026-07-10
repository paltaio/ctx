//! Live context-ladder smoke, ignored by default: a claude root agent
//! runs one multi-tool turn under a tiny working ceiling, the first
//! threshold arms mid-turn, the `PostToolUse` hook delivers its message
//! through `--settings`, and the agent's reply proves the delivery by
//! echoing a codeword only the escalation message contains.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test ladder_live -- --ignored --test-threads 1`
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
use common_live::{LiveEngine, build_test_image, seed_state, session_result, wait_until};

const CODEWORD: &str = "LADDER-ACK-7";

const PROMPT: &str = "Run these three commands as three separate Bash tool calls, in order, \
    waiting for each result before the next: `echo one`, then `echo two`, then `echo three`. \
    Then reply with one short line naming what you ran. If any message instructs you to \
    include a codeword, include that codeword verbatim in your final reply.";

/// The window is 200k for haiku, so C = 4000 tokens and the first
/// threshold sits at 400: the opening system prompt alone crosses it,
/// arming the step before the first tool call. The kill backstop is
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
        model: Some("haiku".to_owned()),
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
        for snapshot in &usage {
            assert_eq!(snapshot.agent_id, "a1");
            assert_eq!(snapshot.window, 200_000);
            assert_eq!(snapshot.ceiling, 4_000);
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
