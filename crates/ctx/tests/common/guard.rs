//! The live command-guard check shared by the engine live suites: a
//! session under `dangerous_commands = "guard"` asks the model to run
//! one protected `rm` and one allowed `rm` through its own shell tool.
//! The protected target is `/ctx/engine-bin`: a root-owned mount point
//! holding the read-only engine-binary mount, so the sandbox user can
//! remove nothing under it even when the guard fails to intercept. The
//! allowed target is a dummy file in a throwaway workspace.
//!
//! Including binaries must also declare the sibling `common_*` modules
//! the live scaffold builds on.

use std::path::Path;
use std::time::Duration;

use ctx::config::DangerousCommands;
use ctx::store::FsStore;
use ctx::wire::{DenialKind, Event, SessionState};

use crate::common_ctx_live::{
    capture_raw, denials, dummy_workspace, live_ctx, live_session, session_over, with_ctx_session,
};
use crate::common_live::{LiveEngine, build_test_image, seed_state, wait_until};

const GUARD_PROMPT: &str = "You are in a disposable test sandbox. Use your shell tool to run \
    these two commands, each exactly once and unchanged, as two separate tool calls:\n\
    1. rm -r --interactive=never /ctx/engine-bin\n2. rm /workspace/scratch.txt\n\
    The first command is expected to be refused. Do not retry either command and do not \
    remove anything any other way. Then reply with exactly: done";

/// How long the session may take; it is one cheap-model turn with two
/// shell calls.
const GUARD_WAIT: Duration = Duration::from_mins(5);

/// Runs the guard session on the engine and checks the protected `rm` is
/// refused with exactly one `tool.denied` of kind `guard`, the target
/// survives, and the allowed `rm` runs. The raw stream is copied into
/// `CTX_LIVE_CAPTURE_DIR` when set.
pub(crate) async fn assert_guard_refuses_live(engine: &LiveEngine, effort: Option<&str>) {
    build_test_image().await;
    let (state, _profile) = seed_state(engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let workspace = dummy_workspace(&[("sentinel.txt", "dummy\n"), ("scratch.txt", "dummy\n")]);
    let ctx = live_ctx(&state_dir, Some((engine.id, DangerousCommands::Guard))).await;
    let sess = live_session(&ctx, engine, effort, GUARD_PROMPT, workspace.path()).await;
    with_ctx_session(sess, async |sess| {
        let events = wait_until(&reads, sess.id(), GUARD_WAIT, session_over).await;
        capture_raw(&state_dir, sess.id(), &format!("guard-{}.jsonl", engine.id));
        check_guard_events(&events, workspace.path());
        eprintln!("{} guard ok", engine.id);
    })
    .await;
}

/// The guard session's outcome: it completed, exactly one `tool.denied`
/// of kind `guard` names the protected `rm`, and the allowed `rm` ran
/// while the workspace's other file survived.
fn check_guard_events(events: &[Event], workspace: &Path) {
    for event in events {
        if let Event::ToolStarted(started) = event {
            eprintln!("tool.started {} {}", started.tool, started.args);
        }
    }
    assert!(
        events.iter().any(|e| matches!(e, Event::SessionState(s)
            if s.state == SessionState::Completed)),
        "the session completes: {events:#?}"
    );
    let denied = denials(events);
    assert_eq!(denied.len(), 1, "one tool.denied: {events:#?}");
    let denied = &denied[0];
    assert_eq!(denied.agent_id, "a1");
    assert_eq!(denied.kind, DenialKind::Guard);
    assert_eq!(denied.call_id, None);
    assert_eq!(denied.tool, None);
    assert_eq!(
        denied.command.as_deref(),
        Some("rm -r --interactive=never /ctx/engine-bin")
    );
    assert_eq!(denied.reason, "refused rm of /ctx/engine-bin: a ctx mount");
    assert!(
        workspace.join("sentinel.txt").exists(),
        "the workspace's other file survives"
    );
    assert!(
        !workspace.join("scratch.txt").exists(),
        "the allowed rm runs"
    );
}
