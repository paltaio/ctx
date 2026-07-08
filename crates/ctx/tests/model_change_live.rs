//! Live model-rebind test, ignored by default: a claude session runs its
//! first turn on one model, a `session.send` carrying a second model
//! rebinds the agent, and the resumed turn runs on the new model while
//! continuing the same conversation.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test model_change_live -- --ignored --test-threads 1`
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
use std::fs;
use std::panic::AssertUnwindSafe;
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::store::FsStore;
use ctx::wire::{Event, SessionState};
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
    reason = "this binary uses only the image and state seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_image::TEST_TAG;
use common_live::{build_test_image, seed_state, wait_until};

/// How long one turn may take; each is at most a couple of haiku turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const MARKER_PROMPT: &str = "Use your Write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const RECALL_PROMPT: &str = "What is the exact name of the file you created in /workspace earlier in this session? \
    Reply with just the file name.";

fn session_spec() -> SessionSpec {
    SessionSpec {
        engine: "claude".to_owned(),
        model: Some("haiku".to_owned()),
        prompt: MARKER_PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

fn completed_turns(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
        .count()
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_send_with_a_model_resumes_the_conversation_on_the_new_model() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state().await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx.create_session(session_spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live model-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        // Turn 1 completes on haiku, leaving the root idle and reopenable.
        wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completed_turns(events) >= 1
        })
        .await;

        // The rebind rides the follow-up send: reopen the root on sonnet.
        ctx.manager()
            .send(&sid, None, RECALL_PROMPT, Some("sonnet"), true)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completed_turns(events) >= 2
        })
        .await;

        // The verbatim engine stream names the model each turn actually
        // ran on; the second turn's answer proves the conversation carried
        // across the model switch.
        let raw_dir = state.path().join("sessions").join(&sid).join("raw");
        let mut logs: Vec<_> = fs::read_dir(&raw_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        logs.sort();
        assert_eq!(logs.len(), 2, "one raw log per turn");
        let first = fs::read_to_string(&logs[0]).unwrap();
        let second = fs::read_to_string(&logs[1]).unwrap();

        assert!(first.contains("haiku"), "turn 1 runs on haiku");
        assert!(!first.contains("sonnet"), "turn 1 does not touch sonnet");
        assert!(second.contains("sonnet"), "the resumed turn runs on sonnet");
        assert!(
            second.contains("marker.txt"),
            "the resumed turn recalls the file from turn 1, so the same \
             conversation continued across the model switch"
        );
        eprintln!("live model-change ok: turn 1 haiku, turn 2 sonnet, conversation continuous");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}
