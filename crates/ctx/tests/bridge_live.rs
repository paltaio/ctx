//! Live client bridge, ignored by default: a real claude session reads
//! a client-side file through `ctx client read`, served by the binary's
//! attach path with `--bridge --bridge-auto` over the daemon's loopback
//! WS listener.
//!
//! Run explicitly (needs claude auth and the sandbox image build
//! context):
//! `cargo test -p ctx --test bridge_live -- --ignored`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.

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

/// The content the agent must read back through the bridge.
const SECRET: &str = "bridge-landed-7431";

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
async fn a_claude_session_reads_a_client_file_through_the_bridge() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let port = free_port();
    let mut daemon = spawn_daemon_ws(state.path(), port).await;
    let socket = state.path().join("ctx.sock");
    let config_home = state.path().join("config");
    let minted = bind_and_mint(&socket).await;

    // The file lives on the client machine (this test host), outside the
    // daemon's workspaces; only the bridge can reach it.
    let client_file = state.path().join("client-note.txt");
    fs::write(&client_file, SECRET).unwrap();
    let prompt = format!(
        "Use your shell tool to run exactly this command: \
         ctx client read {} \
         It prints a file from the attached client machine. \
         Reply with exactly the contents it printed, nothing else.",
        client_file.display()
    );

    let model = claude_model();
    let url = format!("ws://127.0.0.1:{port}/ws");
    let out = cli(
        &config_home,
        &url,
        &minted.token,
        &[
            "session", "create", "--engine", "claude", "--model", model, "--prompt", &prompt,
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
    eprintln!("bridge session {sid} created");

    let outcome = AssertUnwindSafe(async {
        // The attach serves the bridge for the session's whole life:
        // sandbox provisioning leaves it attached well before the first
        // turn can call the helper.
        let out = cli(
            &config_home,
            &url,
            &minted.token,
            &["session", "attach", &sid, "--bridge", "--bridge-auto"],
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
        // The stream stays the session's own: bridge frames are served,
        // never printed.
        for event in &events {
            assert_eq!(event.sid, sid);
            assert!(!event.r#type.starts_with("bridge."));
        }
        let started = events
            .iter()
            .find(|e| e.r#type == "tool.started" && e.data["tool"] == json!("client_read"))
            .expect("a client_read tool.started rides the log");
        assert_eq!(
            started.data["args"]["path"],
            json!(client_file.display().to_string())
        );
        let finished = events
            .iter()
            .find(|e| e.r#type == "tool.finished" && e.data["call_id"] == started.data["call_id"])
            .expect("the client_read tool.finished");
        assert_eq!(finished.data["ok"], json!(true));
        assert_eq!(finished.data["result"]["bytes"], json!(SECRET.len()));
        let result = events
            .iter()
            .find(|e| e.r#type == "session.result")
            .expect("a session.result rides the stream");
        let text = result.data["text"].as_str().unwrap();
        assert!(text.contains(SECRET), "{text:?}");
        let last = events.last().unwrap();
        assert_eq!(last.r#type, "session.state");
        assert_eq!(last.data["state"], json!("completed"));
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
