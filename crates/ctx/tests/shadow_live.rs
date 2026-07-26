//! Live shadow-home test against the local daemon, ignored by default:
//! a real claude turn runs in a sandbox wired with the production
//! profile and session mounts, and its transcript lands in session-owned
//! state on the host by traveling through the profile's shadow symlinks.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test shadow_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials are copied as opaque bytes; their contents are never read
//! or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::Duration;

use ctx::engine::ExecSpec;
use ctx::engine::uuid_v4;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the scaffold's session runner"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
mod common_shim;
use common_exec::run;
use common_live::{LiveEngine, with_live_session};
use common_shim::BRIDGE_PROXY_URL;

const PROMPT: &str = "Reply with exactly: ok";

fn claude_exec(session_id: &str) -> ExecSpec {
    let argv = [
        "/ctx/engine-bin/claude/claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--session-id",
        session_id,
        "--disallowedTools",
        "AskUserQuestion,ExitPlanMode",
        "--allowedTools",
        "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow",
        "--permission-mode",
        "dontAsk",
        "--setting-sources",
        "",
        "--thinking-display",
        "summarized",
        "--model",
        "haiku",
    ];
    let env = [
        ("CLAUDE_CONFIG_DIR", "/ctx/profile/claude"),
        ("HTTP_PROXY", BRIDGE_PROXY_URL),
        ("HTTPS_PROXY", BRIDGE_PROXY_URL),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("DISABLE_AUTOUPDATER", "1"),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ];
    ExecSpec::Sandbox {
        argv: argv.iter().map(ToString::to_string).collect(),
        env: env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        cwd: Some("/workspace".to_owned()),
        stdin: Some(PROMPT.to_owned()),
        interactive: false,
        tty: false,
    }
}

/// Asserts the turn's transcript traveled through the profile's
/// `projects` symlink into session-owned state on the host.
fn assert_transcript_landed(state: &Path, sid: &str, session_id: &str, profile_dir: &Path) {
    let transcript = state
        .join("sessions")
        .join(sid)
        .join("engine/claude/projects/-workspace")
        .join(format!("{session_id}.jsonl"));
    assert!(
        transcript.is_file(),
        "the transcript should land at {}",
        transcript.display()
    );
    let projects = fs::symlink_metadata(profile_dir.join("projects")).unwrap();
    assert!(
        projects.file_type().is_symlink(),
        "the profile's projects entry should still be a symlink"
    );
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_claude_turn_writes_its_transcript_through_the_shadow_home() {
    with_live_session(&LiveEngine::claude(), PROMPT, async |live| {
        let credentials = live.profile_dir.join(".credentials.json");
        let seeded = fs::metadata(&credentials).unwrap();
        let session_id = uuid_v4();

        let (code, stdout, stderr) = tokio::time::timeout(
            Duration::from_mins(5),
            run(&live.driver, &live.sandbox, &claude_exec(&session_id)),
        )
        .await
        .expect("the claude turn should finish within five minutes");
        assert_eq!(code, 0, "claude should exit 0; stderr: {stderr}");
        let result = stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|v| v["type"] == "result");
        assert!(
            result.is_some(),
            "the stream should carry a result line; stdout: {stdout}"
        );
        let result = result.unwrap();
        assert_eq!(
            result["is_error"], false,
            "the turn should succeed: {result}"
        );
        eprintln!(
            "result subtype {} in {} ms",
            result["subtype"], result["duration_ms"]
        );

        assert_transcript_landed(live.state.path(), &live.sid, &session_id, &live.profile_dir);

        let after = fs::metadata(&credentials).unwrap();
        let untouched = after.ino() == seeded.ino()
            && (after.mtime(), after.mtime_nsec()) == (seeded.mtime(), seeded.mtime_nsec());
        eprintln!(
            "credentials inode {} -> {}, mtime {}.{:09} -> {}.{:09}: {}",
            seeded.ino(),
            after.ino(),
            seeded.mtime(),
            seeded.mtime_nsec(),
            after.mtime(),
            after.mtime_nsec(),
            if untouched { "untouched" } else { "rewritten" }
        );
    })
    .await;
}
