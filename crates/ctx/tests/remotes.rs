//! The binary's remote management surface: the remotes file under
//! `$XDG_CONFIG_HOME/ctx`, keys arriving over stdin or `--key-file`
//! and never on argv, and the secret absent from every output.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use tempfile::TempDir;

fn token(fill: char) -> String {
    format!("ctx_{}", fill.to_string().repeat(64))
}

fn ctx(config_home: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ctx"));
    cmd.args(args)
        .env("XDG_CONFIG_HOME", config_home)
        .stdin(Stdio::null());
    cmd
}

fn run_ok(config_home: &Path, args: &[&str]) -> Output {
    let output = ctx(config_home, args).output().unwrap();
    assert!(
        output.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn add_via_stdin(config_home: &Path, name: &str, url: &str, key: &str) -> Output {
    let mut child = ctx(config_home, &["remote", "add", name, url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(format!("{key}\n").as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn remotes_file(config_home: &Path) -> PathBuf {
    config_home.join("ctx/remotes.toml")
}

#[test]
fn add_via_stdin_lands_the_key_in_a_0600_file_and_list_shows_the_hint() {
    let dir = TempDir::new().unwrap();
    let secret = token('a');
    let output = add_via_stdin(dir.path(), "home", "wss://ctx.example.net/ws", &secret);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("added home"), "{stdout}");
    assert!(!stdout.contains(&secret));

    let path = remotes_file(dir.path());
    let mode = std::fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(&secret), "the file is the secret's place");
    assert!(text.contains("wss://ctx.example.net/ws"));

    let output = run_ok(dir.path(), &["remote", "list"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("home"), "{stdout}");
    assert!(stdout.contains("wss://ctx.example.net/ws"), "{stdout}");
    assert!(stdout.contains("ctx_aaaaaaaa"), "{stdout}");
    assert!(!stdout.contains(&secret), "{stdout}");
}

#[test]
fn add_via_key_file_then_default_and_remove_round_trip() {
    let dir = TempDir::new().unwrap();
    let key_path = dir.path().join("minted.key");
    std::fs::write(&key_path, format!("{}\n", token('b'))).unwrap();
    run_ok(
        dir.path(),
        &[
            "remote",
            "add",
            "lab",
            "ws://10.0.0.2:7433/ws",
            "--key-file",
            key_path.to_str().unwrap(),
        ],
    );
    let output = add_via_stdin(dir.path(), "home", "wss://ctx.example.net/ws", &token('c'));
    assert!(output.status.success());

    run_ok(dir.path(), &["remote", "default", "lab"]);
    let output = run_ok(dir.path(), &["remote", "list"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lab = stdout.lines().find(|l| l.contains("lab")).unwrap();
    let home = stdout.lines().find(|l| l.contains("home")).unwrap();
    assert!(lab.starts_with('*'), "{stdout}");
    assert!(!home.starts_with('*'), "{stdout}");
    assert!(stdout.contains("ctx_bbbbbbbb"), "{stdout}");

    run_ok(dir.path(), &["remote", "remove", "lab"]);
    let output = run_ok(dir.path(), &["remote", "list"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("lab"), "{stdout}");
    assert!(!stdout.lines().any(|l| l.starts_with('*')), "{stdout}");

    let output = ctx(dir.path(), &["remote", "remove", "lab"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown remote"), "{stderr}");
}

#[test]
fn a_rejected_add_never_echoes_the_key() {
    let dir = TempDir::new().unwrap();
    let secret = token('d');
    let output = add_via_stdin(dir.path(), "home", "https://ctx.example.net/ws", &secret);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("ws:// or wss://"), "{stderr}");
    assert!(!stderr.contains(&secret), "{stderr}");
    assert!(!remotes_file(dir.path()).exists());

    // A malformed key is refused without the value appearing anywhere.
    let bad = format!("ctx_{}", "Z".repeat(64));
    let output = add_via_stdin(dir.path(), "home", "wss://ctx.example.net/ws", &bad);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains(&bad), "{stderr}");
}

#[test]
fn a_group_readable_file_fails_by_name_and_mode() {
    let dir = TempDir::new().unwrap();
    let output = add_via_stdin(dir.path(), "home", "wss://ctx.example.net/ws", &token('e'));
    assert!(output.status.success());
    let path = remotes_file(dir.path());
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

    let output = ctx(dir.path(), &["remote", "list"]).output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(path.to_str().unwrap()), "{stderr}");
    assert!(stderr.contains("644"), "{stderr}");
    assert!(!stderr.contains(&token('e')), "{stderr}");
}

#[test]
fn the_selection_flag_dials_the_named_remote() {
    let dir = TempDir::new().unwrap();
    let secret = token('f');
    // Nothing listens on the discard port; the failed dial naming the
    // url is the proof the flag selected the remote over the socket.
    let output = add_via_stdin(dir.path(), "home", "ws://127.0.0.1:9/ws", &secret);
    assert!(output.status.success());

    let output = ctx(
        dir.path(),
        &["-r", "home", "key", "list", "--socket", "/tmp/nope.sock"],
    )
    .output()
    .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("ws://127.0.0.1:9/ws"), "{stderr}");
    assert!(!stderr.contains(&secret), "{stderr}");

    let output = ctx(
        dir.path(),
        &["-r", "nosuch", "key", "list", "--socket", "/tmp/nope.sock"],
    )
    .output()
    .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown remote"), "{stderr}");
    assert!(stderr.contains("nosuch"), "{stderr}");
}

#[test]
fn without_xdg_config_home_the_file_lives_under_home_config() {
    let dir = TempDir::new().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_ctx"))
        .args(["remote", "add", "home", "wss://ctx.example.net/ws"])
        .env_remove("XDG_CONFIG_HOME")
        .env("HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(format!("{}\n", token('9')).as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(dir.path().join(".config/ctx/remotes.toml").exists());
}
