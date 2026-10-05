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

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::config::{Config, DangerousCommands, EngineConfig, SandboxConfig};
use ctx::store::FsStore;
use ctx::wire::{DenialKind, Event, SessionState};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

use crate::common_image::TEST_TAG;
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
    let workspace = tempfile::tempdir().unwrap();
    fs::set_permissions(workspace.path(), fs::Permissions::from_mode(0o777)).unwrap();
    for name in ["sentinel.txt", "scratch.txt"] {
        let path = workspace.path().join(name);
        fs::write(&path, "dummy\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o666)).unwrap();
    }

    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            engines: BTreeMap::from([(
                engine.id.to_owned(),
                EngineConfig {
                    dangerous_commands: DangerousCommands::Guard,
                    ..EngineConfig::default()
                },
            )]),
            ..Config::default()
        })
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            effort: effort.map(str::to_owned),
            prompt: GUARD_PROMPT.to_owned(),
            profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
            workspace: Some(workspace.path().to_string_lossy().into_owned()),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("{} guard session {sid} created", engine.id);

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, GUARD_WAIT, |events| {
            events.iter().any(|e| {
                matches!(e, Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed)
            })
        })
        .await;
        let raw = state_dir.join("sessions").join(&sid).join("raw/t0001-a1");
        if let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR") {
            let capture = std::path::PathBuf::from(capture);
            fs::create_dir_all(&capture).unwrap();
            fs::copy(&raw, capture.join(format!("guard-{}.jsonl", engine.id))).unwrap();
            eprintln!("raw stream copied to {}", capture.display());
        }
        check_guard_events(&events, workspace.path());
        eprintln!("{} guard ok", engine.id);
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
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
    let denied: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolDenied(d) => Some(d),
            _ => None,
        })
        .collect();
    assert_eq!(denied.len(), 1, "one tool.denied: {events:#?}");
    let denied = denied[0];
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
