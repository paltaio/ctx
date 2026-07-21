//! The binary's client mode against nothing: a socket no daemon serves
//! is an error, never a state-dir fallback.

use std::process::Command;

#[test]
fn engine_status_without_a_daemon_fails_with_a_clear_error() {
    let dir = tempfile::tempdir().expect("a scratch dir");
    let socket = dir.path().join("ctx.sock");
    let output = Command::new(env!("CARGO_BIN_EXE_ctx"))
        .args([
            "engine",
            "status",
            "--socket",
            socket.to_str().expect("a utf-8 path"),
            "--engine",
            "claude",
        ])
        // Pin remote-target selection to nothing so the command
        // resolves the local socket whatever the host is configured
        // with.
        .env("XDG_CONFIG_HOME", dir.path())
        .env_remove("CTX_REMOTE_URL")
        .env_remove("CTX_REMOTE_KEY")
        .env_remove("CTX_REMOTE")
        .output()
        .expect("the binary should run");
    assert!(!output.status.success(), "expected a nonzero exit");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("cannot connect to"), "stderr: {stderr}");
    assert!(
        stderr.contains(socket.to_str().expect("a utf-8 path")),
        "stderr: {stderr}"
    );
    assert!(output.stdout.is_empty(), "no rows without a daemon");
}
