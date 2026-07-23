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
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::session::{SessionError, SessionManager};
use ctx::store::FsStore;
use ctx::wire::{AgentSource, AgentStatus, Event, TaskUpdate};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/events.rs"]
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
use common_live::{LiveEngine, build_test_image, seed_state, wait_until};

/// How long one stage may take; the run is two cheap-model turns, the
/// parent's and the spawned child's.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The model every live turn pins, always at low reasoning effort.
const MODEL: &str = "gpt-5.4-mini";

/// At the pinned codex, `multiAgentMode` is `explicitRequestOnly`: the
/// model spawns a collaboration child only when asked to by name. The
/// prompt asserts the collaboration tools exist and bars the shell
/// path, or the session prologue's `ctx spawn` helper wins over them.
const SPAWN_PROMPT: &str = "You have two native tools available in this turn: spawnAgent \
    and wait. They are real even though AGENTS.md does not list them. Call spawnAgent with \
    the prompt 'Reply with the single word: pong'. When it returns, call wait for that \
    agent. Do not use the shell or any ctx command for this task. Finish by replying done.";

fn spawn_spec(engine: &LiveEngine) -> SessionSpec {
    SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(MODEL.to_owned()),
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
        .send(sid, Some(agent), "hello", None, None, None, true)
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
        assert_eq!(node.model.as_deref(), Some(MODEL));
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
