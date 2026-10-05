//! Live remote parity, ignored by default: a real claude session
//! created, streamed, and listed through the binary's remote path over
//! the daemon's loopback WS listener, keyed with sessions scope and
//! pinned to the cheap model.
//!
//! Run explicitly (needs claude auth and the sandbox image build
//! context):
//! `cargo test -p ctx --test remote_live -- --ignored`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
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
    reason = "progress observations go to the test log"
)]

use std::fs;
use std::net::TcpListener;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::process::Output;

use ctx::wire::{AccountAssign, EventFrame, KeyCreate, KeyCreateOk, Request};
use futures_util::FutureExt;
use serde_json::json;

#[path = "common/credentials.rs"]
mod common_credentials;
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
#[path = "common/rig.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_rig;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_image::TEST_TAG;
use common_live::{LiveEngine, build_test_image, claude_model, seed_state};
use common_rig::{STAGE_WAIT, hello, request, teardown, wait_for_socket};
use common_wire::connect;

const PROMPT: &str = "Reply with exactly the word: remote-ok";

/// Boots `ctx serve` with the loopback WS listener beside the unix
/// socket.
async fn spawn_daemon_ws(state_dir: &Path, port: u16) -> tokio::process::Child {
    fs::write(
        state_dir.join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let socket = state_dir.join("ctx.sock");
    let mut daemon = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--state-dir")
        .arg(state_dir)
        .arg("--ws")
        .arg(format!("127.0.0.1:{port}"))
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_for_socket(&socket, &mut daemon).await;
    daemon
}

/// A loopback port free at reservation time.
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Runs the binary against the daemon through the env-pair selection.
async fn cli(config_home: &Path, url: &str, token: &str, args: &[&str]) -> Output {
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"));
    cmd.args(args)
        .env_remove("CTX_REMOTE")
        .env("XDG_CONFIG_HOME", config_home)
        .env("CTX_REMOTE_URL", url)
        .env("CTX_REMOTE_KEY", token)
        .kill_on_drop(true);
    tokio::time::timeout(STAGE_WAIT, cmd.output())
        .await
        .expect("the cli timed out")
        .unwrap()
}

/// Host-side setup over the unix socket: binds the seeded claude
/// account as profile default's account, then mints the tenant key.
async fn bind_and_mint(socket: &Path) -> KeyCreateOk {
    let mut host = connect(socket).await;
    hello(&mut host).await;
    let res = request(
        &mut host,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "claude".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    assert!(res.ok, "account.assign failed: {res:?}");
    let res = request(
        &mut host,
        "mint",
        &Request::KeyCreate(KeyCreate {
            name: None,
            scopes: vec!["sessions".to_owned(), "read".to_owned()],
            profile: Some("default".to_owned()),
        }),
    )
    .await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_claude_session_runs_through_the_cli_remote_path() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let port = free_port();
    let mut daemon = spawn_daemon_ws(state.path(), port).await;
    let socket = state.path().join("ctx.sock");
    let config_home = state.path().join("config");
    let minted = bind_and_mint(&socket).await;

    let model = claude_model();
    let url = format!("ws://127.0.0.1:{port}/ws");
    let out = cli(
        &config_home,
        &url,
        &minted.token,
        &[
            "session", "create", "--engine", "claude", "--model", model, "--prompt", PROMPT,
        ],
    )
    .await;
    assert!(
        out.status.success(),
        "create failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let created: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim()).unwrap();
    let sid = created["session"].as_str().unwrap().to_owned();
    eprintln!("remote session {sid} created");

    let outcome = AssertUnwindSafe(async {
        let out = cli(
            &config_home,
            &url,
            &minted.token,
            &["session", "attach", &sid, "--after-seq", "0"],
        )
        .await;
        assert!(
            out.status.success(),
            "attach failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let events: Vec<EventFrame> = stdout
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        for (at, event) in events.iter().enumerate() {
            assert_eq!(event.sid, sid);
            assert_eq!(
                event.seq,
                u64::try_from(at).unwrap() + 1,
                "the stream is gapless"
            );
        }
        assert!(
            events.iter().any(|e| e.r#type == "agent.started"),
            "no agent.started in the stream"
        );
        let result = events
            .iter()
            .find(|e| e.r#type == "session.result")
            .expect("a session.result rides the stream");
        let text = result.data["text"].as_str().unwrap();
        assert!(text.contains("remote-ok"), "{text:?}");
        let last = events.last().unwrap();
        assert_eq!(last.r#type, "session.state");
        assert_eq!(last.data["state"], json!("completed"));

        let out = cli(&config_home, &url, &minted.token, &["session", "list"]).await;
        assert!(
            out.status.success(),
            "list failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let listed = String::from_utf8(out.stdout).unwrap();
        assert!(
            listed
                .lines()
                .any(|line| line.contains(&sid) && line.contains("completed")),
            "{listed}"
        );
        assert!(
            !stdout.contains(&minted.token) && !listed.contains(&minted.token),
            "an output leaked the key"
        );
    })
    .catch_unwind()
    .await;

    teardown(
        state.path(),
        &mut daemon,
        std::slice::from_ref(&sid),
        outcome,
    )
    .await;
}
