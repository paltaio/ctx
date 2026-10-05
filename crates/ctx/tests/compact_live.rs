//! Live engine-native compaction smoke, ignored by default: two tiny
//! turns build history, a `/compact` send drives the engine's manual
//! compaction, and the observed marker surfaces as exactly one
//! `agent.compacted` event on the wire while the turn - which ends with
//! no assistant output and an empty result - still classifies cleanly.
//!
//! Run explicitly (needs claude auth and the sandbox image build
//! context):
//! `cargo test -p ctx --test compact_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own session id, and removes
//! them even when an assertion fails. Credentials are copied as opaque
//! bytes; their contents are never read or printed.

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
use ctx::wire::{AgentStatus, Event};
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
    reason = "this binary uses only the image and profile seeding helpers"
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
use common_live::{LiveEngine, build_test_image, claude_model, seed_state, wait_until};

/// How long one stage may take; each is at most a couple of cheap-model
/// turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const FIRST_PROMPT: &str = "Remember this codeword for later in this session: cobalt-fjord-9\n\
    Do not run any tools. Reply with exactly: noted";

const SECOND_PROMPT: &str = "Do not run any tools. Reply with exactly: ok";

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_manual_compact_send_surfaces_one_agent_compacted_event() {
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
        prompt: FIRST_PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("compaction session {sid} created");
    let store = FsStore::open(state.path()).unwrap();

    let outcome = AssertUnwindSafe(async {
        wait_until(&store, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        sess.send(SECOND_PROMPT).await.unwrap();
        wait_until(&store, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        eprintln!("history built; sending /compact");
        sess.send("/compact").await.unwrap();
        let events = wait_until(&store, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;

        let compacted: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentCompacted(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(compacted.len(), 1, "one compaction, one event: {events:#?}");
        let event = compacted[0];
        assert_eq!(event.agent_id, "a1");
        assert!(
            event.tokens_before > 0,
            "the marker reports the pre-compaction size: {event:?}"
        );
        assert!(
            event.tokens_after < event.tokens_before,
            "the conversation shrank: {event:?}"
        );
        assert_eq!(event.trigger.as_deref(), Some("manual"));
        assert!(event.window > 0, "the core stamps a window: {event:?}");

        // The manual path's turn ends with no assistant output and an
        // empty result; it must still classify cleanly.
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::Failed)),
            "no agent fails on the compaction turn: {events:#?}"
        );
        eprintln!(
            "agent.compacted: {} -> {} tokens, window {}, trigger {:?}",
            event.tokens_before, event.tokens_after, event.window, event.trigger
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
