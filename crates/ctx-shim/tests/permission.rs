//! `ctx-shim permission` as claude runs it: the hook input on stdin, the
//! agent token and harness socket in the environment, one decision on
//! stdout, and exit 0 whatever happens. A harness double stands in for
//! the host end of the socket.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread::JoinHandle;

use serde_json::{Value, json};

const ASK: &str = r#"{"session_id":"s","cwd":"/workspace","permission_mode":"default",
    "hook_event_name":"PermissionRequest","tool_name":"Bash",
    "tool_input":{"command":"rm -rf /workspace/*","description":"Clear the workspace"},
    "permission_suggestions":[]}"#;

/// Runs the hook with `input` on stdin; `socket` and `token` set the
/// harness target, absent means unset.
fn run_hook(input: &str, socket: Option<&Path>, token: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ctx-shim"));
    command
        .arg("permission")
        .env_remove("CTX_AGENT")
        .env_remove("CTX_HARNESS_SOCK")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(socket) = socket {
        command.env("CTX_HARNESS_SOCK", socket);
    }
    if let Some(token) = token {
        command.env("CTX_AGENT", token);
    }
    let mut child = command.spawn().unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

/// A harness double: accepts one connection, records the request line,
/// and answers with `response` (no line at all when `None`).
fn harness(dir: &Path, response: Option<Value>) -> (PathBuf, JoinHandle<Value>) {
    let socket = dir.join("harness.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line).unwrap();
        if let Some(response) = response {
            stream
                .write_all(format!("{response}\n").as_bytes())
                .unwrap();
        }
        serde_json::from_str::<Value>(&line).unwrap()
    });
    (socket, server)
}

/// The printed decision, after checking the hook exited 0 with nothing
/// on stderr.
fn decision(out: &Output) -> Value {
    assert_eq!(out.status.code(), Some(0));
    assert!(
        out.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let printed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        printed["hookSpecificOutput"]["hookEventName"],
        "PermissionRequest"
    );
    printed["hookSpecificOutput"]["decision"].clone()
}

fn deny_message(out: &Output) -> String {
    let decision = decision(out);
    assert_eq!(decision["behavior"], "deny", "{decision}");
    decision["message"].as_str().unwrap().to_owned()
}

#[test]
fn an_allow_prints_the_bare_allow_decision() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, server) = harness(
        dir.path(),
        Some(json!({"ok": true, "data": {"allow": true}})),
    );

    let out = run_hook(ASK, Some(&socket), Some("tok-1"));
    assert_eq!(decision(&out), json!({"behavior": "allow"}));

    let request = server.join().unwrap();
    assert_eq!(
        request,
        json!({
            "op": "native_tool",
            "token": "tok-1",
            "args": {
                "tool": "bash",
                "command": "rm -rf /workspace/*",
                "cwd": "/workspace",
                "description": "Clear the workspace",
            },
        })
    );
}

#[test]
fn a_deny_prints_the_harness_message_with_the_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, server) = harness(
        dir.path(),
        Some(json!({"ok": true, "data": {
            "allow": false,
            "message": "the operator denied this command: not today",
        }})),
    );

    let out = run_hook(ASK, Some(&socket), Some("tok-1"));
    assert_eq!(
        deny_message(&out),
        "[ctx] the operator denied this command: not today"
    );
    server.join().unwrap();
}

#[test]
fn a_harness_error_denies() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, server) = harness(
        dir.path(),
        Some(json!({"ok": false, "error": {
            "code": "denied",
            "message": "agent a1 has no running turn",
        }})),
    );

    let out = run_hook(ASK, Some(&socket), Some("tok-1"));
    assert_eq!(
        deny_message(&out),
        "[ctx] approval unavailable: agent a1 has no running turn; the command was not run"
    );
    server.join().unwrap();
}

#[test]
fn a_dropped_connection_denies() {
    let dir = tempfile::tempdir().unwrap();
    let (socket, server) = harness(dir.path(), None);

    let out = run_hook(ASK, Some(&socket), Some("tok-1"));
    assert_eq!(
        deny_message(&out),
        "[ctx] approval unavailable: harness closed the connection without a response; \
         the command was not run"
    );
    server.join().unwrap();
}

#[test]
fn an_unreachable_harness_denies() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("absent.sock");

    let message = deny_message(&run_hook(ASK, Some(&socket), Some("tok-1")));
    assert!(
        message.starts_with("[ctx] approval unavailable: cannot connect to harness socket"),
        "{message}"
    );
    assert!(message.ends_with("; the command was not run"), "{message}");
}

#[test]
fn a_missing_token_denies() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("absent.sock");

    assert_eq!(
        deny_message(&run_hook(ASK, Some(&socket), None)),
        "[ctx] approval unavailable: CTX_AGENT is not set; the command was not run"
    );
}

#[test]
fn malformed_input_denies_without_calling_the_harness() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("absent.sock");

    let message = deny_message(&run_hook("{not json", Some(&socket), Some("tok-1")));
    assert!(
        message.starts_with("[ctx] approval unavailable: unparseable hook input"),
        "{message}"
    );
}

#[test]
fn the_helper_name_does_not_expose_the_hook() {
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("ctx");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_ctx-shim"), &link).unwrap();

    let out = Command::new(&link)
        .arg("permission")
        .env_remove("CTX_AGENT")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&out.stderr).starts_with("ctx: unknown command \"permission\"")
    );
}
