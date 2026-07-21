//! Client-command parity over the WS transport: the binary's session
//! and engine surfaces driven against a live daemon through remote
//! selection - the env pair and the named-remote file - with the daemon
//! enforcing key scopes and the secret absent from every output.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server, WsConfig};
use ctx::wire::{AccountAssign, EventFrame, KeyCreate, KeyCreateOk, ProfileCreate, Request};
use serde_json::json;
use tempfile::TempDir;
use tokio::task::JoinHandle;
use tokio::time::timeout;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;

/// One CLI invocation's budget, slow-machine slack included.
const WAIT: Duration = Duration::from_mins(1);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// One fake turn that holds its session running well past the test.
const SLOW_SCRIPT: &str = "#sleep 30000\n{\"exit\":\"completed\"}\n";

/// A daemon over a full core with the fake engine and driver, serving
/// both the unix socket and a loopback WS listener.
struct Daemon {
    dir: TempDir,
    socket: PathBuf,
    addr: SocketAddr,
    _unix: JoinHandle<Result<(), ServeError>>,
    _ws: JoinHandle<Result<(), ServeError>>,
}

impl Daemon {
    fn url(&self) -> String {
        format!("ws://{}/ws", self.addr)
    }

    /// A scratch config home, so remote selection sees only what the
    /// test wrote.
    fn config_home(&self) -> PathBuf {
        self.dir.path().join("config")
    }
}

async fn daemon(script: &str) -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(script)))
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let unix = {
        let server = server.clone();
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    let listener = server
        .bind_ws(WsConfig {
            bind: "127.0.0.1:0".to_owned(),
            external: false,
            trust_forwarded: false,
        })
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let ws = tokio::spawn(listener.run());
    // Keyed creates resolve profile "default" through its account
    // binding; materialize the fake account and bind it host-side.
    host_ok(
        &socket,
        "pc",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "default".into(),
            kind: None,
        }),
    )
    .await;
    host_ok(
        &socket,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "fake".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    Daemon {
        dir,
        socket,
        addr,
        _unix: unix,
        _ws: ws,
    }
}

async fn wait_for_socket(socket: &Path) {
    for _ in 0..1000 {
        if socket.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("server socket never appeared");
}

/// One host-authority request over the unix socket, asserted ok.
async fn host_ok(socket: &Path, id: &str, req: &Request) {
    let mut c = common_wire::connect(socket).await;
    common_wire::hello(&mut c, WAIT).await;
    common_wire::send_req(&mut c, id, req).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "{id} failed: {res:?}");
}

/// Mints a key over the host-authority unix socket, bound to profile
/// `default`.
async fn mint_key(d: &Daemon, scopes: &[&str]) -> KeyCreateOk {
    let mut c = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let create = Request::KeyCreate(KeyCreate {
        name: None,
        scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        profile: Some("default".to_owned()),
    });
    common_wire::send_req(&mut c, "mint", &create).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// Runs the binary with explicit remote selection only: the ambient
/// env pair and name are cleared and the config home is the daemon's
/// scratch one.
async fn cli_with(d: &Daemon, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"));
    cmd.args(args)
        .env_remove("CTX_REMOTE_URL")
        .env_remove("CTX_REMOTE_KEY")
        .env_remove("CTX_REMOTE")
        .env("XDG_CONFIG_HOME", d.config_home())
        .kill_on_drop(true);
    for (name, value) in envs {
        cmd.env(name, value);
    }
    timeout(WAIT, cmd.output())
        .await
        .expect("the cli timed out")
        .unwrap()
}

/// Runs the binary against the daemon through the env-pair selection.
async fn cli(d: &Daemon, token: &str, args: &[&str]) -> Output {
    let url = d.url();
    cli_with(
        d,
        &[("CTX_REMOTE_URL", url.as_str()), ("CTX_REMOTE_KEY", token)],
        args,
    )
    .await
}

fn assert_ok(output: &Output) -> String {
    assert!(
        output.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn assert_no_secret(output: &Output, token: &str) {
    for stream in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(stream);
        assert!(!text.contains(token), "an output leaked the key: {text}");
    }
}

fn events_of(stdout: &str) -> Vec<EventFrame> {
    stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Creates one session through the CLI and returns its id.
async fn create_session(d: &Daemon, token: &str) -> String {
    let out = cli(
        d,
        token,
        &[
            "session",
            "create",
            "--engine",
            "fake",
            "--model",
            "fake-1",
            "--prompt",
            "do the thing",
        ],
    )
    .await;
    let stdout = assert_ok(&out);
    let created: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    created["session"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn a_session_round_trips_through_the_cli_over_ws() {
    let d = daemon(FAST_SCRIPT).await;
    let minted = mint_key(&d, &["sessions", "read"]).await;

    let sid = create_session(&d, &minted.token).await;

    // The whole history backfills gaplessly from seq 1 and the stream
    // ends at the terminal state.
    let attach = cli(
        &d,
        &minted.token,
        &["session", "attach", &sid, "--after-seq", "0"],
    )
    .await;
    let stdout = assert_ok(&attach);
    let events = events_of(&stdout);
    for (at, event) in events.iter().enumerate() {
        assert_eq!(event.sid, sid);
        assert_eq!(
            event.seq,
            u64::try_from(at).unwrap() + 1,
            "the backfill is gapless"
        );
    }
    let types: Vec<&str> = events.iter().map(|e| e.r#type.as_str()).collect();
    assert!(types.contains(&"agent.started"), "{types:?}");
    assert!(types.contains(&"session.result"), "{types:?}");
    let last = events.last().unwrap();
    assert_eq!(last.r#type, "session.state");
    assert_eq!(last.data["state"], json!("completed"));

    // The tail replays from a cursor: only events past it come back.
    let cursor = events.len() - 2;
    let tail = cli(
        &d,
        &minted.token,
        &[
            "session",
            "attach",
            &sid,
            "--after-seq",
            &cursor.to_string(),
        ],
    )
    .await;
    let tail_events = events_of(&assert_ok(&tail));
    assert_eq!(tail_events.len(), 2);
    assert_eq!(tail_events[0].seq, u64::try_from(cursor).unwrap() + 1);

    let rows = cli(&d, &minted.token, &["session", "list"]).await;
    let listed = assert_ok(&rows);
    assert!(
        listed
            .lines()
            .any(|line| line.contains(&sid) && line.contains("completed")),
        "{listed}"
    );

    for output in [&attach, &tail, &rows] {
        assert_no_secret(output, &minted.token);
    }
}

#[tokio::test]
async fn the_cli_drives_send_kill_and_delete_over_ws() {
    let d = daemon(SLOW_SCRIPT).await;
    let minted = mint_key(&d, &["sessions", "read"]).await;

    let sid = create_session(&d, &minted.token).await;

    let out = cli(
        &d,
        &minted.token,
        &["session", "send", &sid, "--text", "and then more"],
    )
    .await;
    assert!(assert_ok(&out).contains(&format!("sent {sid}")));

    let out = cli(&d, &minted.token, &["session", "kill", &sid]).await;
    assert!(assert_ok(&out).contains(&format!("killed {sid}")));

    let out = cli(
        &d,
        &minted.token,
        &["session", "attach", &sid, "--after-seq", "0"],
    )
    .await;
    let events = events_of(&assert_ok(&out));
    let last = events.last().unwrap();
    assert_eq!(last.r#type, "session.state");
    assert_eq!(last.data["state"], json!("killed"));

    let out = cli(&d, &minted.token, &["session", "delete", &sid]).await;
    assert!(assert_ok(&out).contains(&format!("deleted {sid}")));

    let out = cli(&d, &minted.token, &["session", "list"]).await;
    let listed = assert_ok(&out);
    assert!(!listed.contains(&sid), "{listed}");
}

#[tokio::test]
async fn the_remote_flag_and_the_file_default_select_the_daemon() {
    let d = daemon(FAST_SCRIPT).await;
    let minted = mint_key(&d, &["sessions", "read"]).await;
    let key_file = d.dir.path().join("minted.key");
    std::fs::write(&key_file, format!("{}\n", minted.token)).unwrap();
    let url = d.url();
    let out = cli_with(
        &d,
        &[],
        &[
            "remote",
            "add",
            "home",
            &url,
            "--key-file",
            key_file.to_str().unwrap(),
        ],
    )
    .await;
    assert_ok(&out);

    // The -r flag reaches the daemon through the file entry.
    let out = cli_with(
        &d,
        &[],
        &[
            "-r", "home", "session", "create", "--engine", "fake", "--model", "fake-1", "--prompt",
            "flagged",
        ],
    )
    .await;
    let created: serde_json::Value = serde_json::from_str(assert_ok(&out).trim()).unwrap();
    let sid = created["session"].as_str().unwrap().to_owned();

    // The file default reaches it with no flag and no env.
    let out = cli_with(&d, &[], &["remote", "default", "home"]).await;
    assert_ok(&out);
    let out = cli_with(&d, &[], &["session", "list"]).await;
    let listed = assert_ok(&out);
    assert!(listed.contains(&sid), "{listed}");
    assert_no_secret(&out, &minted.token);
}

#[tokio::test]
async fn a_read_only_key_is_denied_session_create() {
    let d = daemon(FAST_SCRIPT).await;
    let minted = mint_key(&d, &["read"]).await;

    let out = cli(
        &d,
        &minted.token,
        &["session", "create", "--engine", "fake", "--prompt", "nope"],
    )
    .await;
    assert!(!out.status.success(), "expected a denial");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("session.create failed (denied)"),
        "{stderr}"
    );
    assert_no_secret(&out, &minted.token);

    // The same key's read surface stays open.
    let out = cli(&d, &minted.token, &["session", "list"]).await;
    assert_ok(&out);
}

#[tokio::test]
async fn a_bad_key_fails_the_hello_cleanly() {
    let d = daemon(FAST_SCRIPT).await;
    let bad = format!("ctx_{}", "0".repeat(64));

    let out = cli(&d, &bad, &["session", "list"]).await;
    assert!(!out.status.success(), "expected a refusal");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("hello failed (denied): authentication failed"),
        "{stderr}"
    );
    assert!(out.stdout.is_empty(), "no rows behind a failed hello");
    assert_no_secret(&out, &bad);
}

#[tokio::test]
async fn engine_status_rides_the_remote_transport() {
    let d = daemon(FAST_SCRIPT).await;
    let minted = mint_key(&d, &["admin"]).await;

    let out = cli(&d, &minted.token, &["engine", "status", "--engine", "fake"]).await;
    let stdout = assert_ok(&out);
    assert!(
        stdout.lines().any(|line| line.contains("default")),
        "{stdout}"
    );
    assert_no_secret(&out, &minted.token);
}
