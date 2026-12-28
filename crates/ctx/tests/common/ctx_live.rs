//! Live sessions driven through the crate API: a ctx over a seeded state
//! dir, a throwaway workspace of dummy files, the session lifecycle that
//! destroys the sandbox even when the body panics, and readers over the
//! settled event log.
//!
//! Including binaries must also declare `common_image` and
//! `common_live`.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};

use ctx::config::{Config, DangerousCommands, EngineConfig, SandboxConfig};
use ctx::wire::{Event, SessionState, ToolDenied};
use ctx::{Ctx, Session, SessionSpec};
use futures_util::FutureExt;

use crate::common_image::TEST_TAG;
use crate::common_live::LiveEngine;

/// A ctx over `state_dir` on the test image, with `mode` set on one
/// engine when given.
pub(crate) async fn live_ctx(state_dir: &Path, mode: Option<(&str, DangerousCommands)>) -> Ctx {
    let engines = mode
        .map(|(engine, dangerous_commands)| {
            BTreeMap::from([(
                engine.to_owned(),
                EngineConfig {
                    dangerous_commands,
                    ..EngineConfig::default()
                },
            )])
        })
        .unwrap_or_default();
    Ctx::builder()
        .config(Config {
            state_dir: state_dir.to_owned(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            engines,
            ..Config::default()
        })
        .build()
        .await
        .unwrap()
}

/// A world-writable throwaway workspace holding `files`, each with the
/// given content and writable by the sandbox user.
pub(crate) fn dummy_workspace(files: &[(&str, &str)]) -> tempfile::TempDir {
    let workspace = tempfile::tempdir().unwrap();
    fs::set_permissions(workspace.path(), fs::Permissions::from_mode(0o777)).unwrap();
    for (name, content) in files {
        let path = workspace.path().join(name);
        fs::write(&path, content).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o666)).unwrap();
    }
    workspace
}

/// Creates a session on the engine's live model over `workspace`.
pub(crate) async fn live_session(
    ctx: &Ctx,
    engine: &LiveEngine,
    effort: Option<&str>,
    prompt: &str,
    workspace: &Path,
) -> Session {
    ctx.create_session(SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(engine.model.to_owned()),
        effort: effort.map(str::to_owned),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
        workspace: Some(workspace.to_string_lossy().into_owned()),
        ..SessionSpec::default()
    })
    .await
    .unwrap()
}

/// Runs the body against the session, then kills it, destroying the
/// sandbox even when the body panics.
pub(crate) async fn with_ctx_session(sess: Session, body: impl AsyncFnOnce(&Session)) {
    eprintln!("session {} created", sess.id());
    let outcome = AssertUnwindSafe(body(&sess)).catch_unwind().await;
    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// Whether the session reached `completed` or `failed`.
pub(crate) fn session_over(events: &[Event]) -> bool {
    events.iter().any(|e| {
        matches!(e, Event::SessionState(s)
            if s.state == SessionState::Completed || s.state == SessionState::Failed)
    })
}

pub(crate) fn denials(events: &[Event]) -> Vec<ToolDenied> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolDenied(d) => Some(d.clone()),
            _ => None,
        })
        .collect()
}

/// The text without the log lines that name the account an engine runs on, by
/// its address or its picture. Records of the stream stay.
pub(crate) fn without_account(text: &str) -> String {
    let names = |line: &&str| line.contains('@') || line.contains("googleusercontent.com/");
    text.split_inclusive('\n')
        .filter(|line| line.contains("\"jsonrpc\"") || line.starts_with('{') || !names(line))
        .collect()
}

/// Copies the session's first raw turn, without the account, into
/// `CTX_LIVE_CAPTURE_DIR` under `name`, when set, and returns the raw lines.
pub(crate) fn capture_raw(state_dir: &Path, sid: &str, name: &str) -> String {
    let raw = state_dir.join("sessions").join(sid).join("raw/t0001-a1");
    let raw = fs::read_to_string(raw).unwrap();
    if let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR") {
        let capture = PathBuf::from(capture);
        fs::create_dir_all(&capture).unwrap();
        fs::write(capture.join(name), without_account(&raw)).unwrap();
        eprintln!("raw stream copied to {}", capture.join(name).display());
    }
    raw
}
