//! Live egress-proxy tests, ignored by default: the full sandbox chain
//! (engine env proxy -> shim net bridge -> proxy socket -> host proxy ->
//! target) through a real container, and a real CONNECT tunnel to port
//! 443.
//!
//! Run explicitly:
//! `cargo test -p ctx --test proxy_live -- --ignored --test-threads 1`
//!
//! The container test creates only containers labeled with its own
//! random session id plus a `ctx.test` marker and removes them even when
//! an assertion fails. Nothing else on the daemon is touched.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::os::unix::fs::PermissionsExt;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ctx::egress::EgressPolicy;
use ctx::egress::proxy::EgressProxy;
use ctx::engine::ExecSpec;
use ctx::sandbox::{
    BindMount, DockerDriver, ExecStream, MountMode, SandboxDriver, SandboxId, SandboxSpec,
};
use futures_util::FutureExt;
use tokio::net::{TcpListener, UnixStream};

#[path = "common/http.rs"]
mod common_http;
#[path = "common/sandbox.rs"]
mod common_sandbox;
use common_http::origin;
use common_sandbox::{IMAGE, ensure_image, test_sid};

/// Where the shim's net bridge listens inside the sandbox.
const BRIDGE_PROXY_URL: &str = "http://127.0.0.1:18080";

/// Builds the static musl shim and returns its path.
fn build_shim() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = std::process::Command::new(cargo)
        .current_dir(&root)
        .args([
            "build",
            "-p",
            "ctx-shim",
            "--release",
            "--target",
            "x86_64-unknown-linux-musl",
        ])
        .status()
        .expect("cargo should run");
    assert!(status.success(), "the musl shim build should succeed");
    root.join("target/x86_64-unknown-linux-musl/release/ctx-shim")
        .canonicalize()
        .expect("the shim binary should exist")
}

/// Runs a shell script in the sandbox with the engines' proxy env set,
/// returning the exit code and both output streams.
async fn run(driver: &DockerDriver, id: &SandboxId, script: &str) -> (i64, String, String) {
    let spec = ExecSpec::Sandbox {
        argv: vec!["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
        env: vec![
            ("http_proxy".to_owned(), BRIDGE_PROXY_URL.to_owned()),
            ("HTTP_PROXY".to_owned(), BRIDGE_PROXY_URL.to_owned()),
        ],
        cwd: None,
    };
    let mut handle = driver.exec(id, &spec).await.expect("the exec should start");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    while let Some(chunk) = handle
        .next_chunk()
        .await
        .expect("the exec stream should read")
    {
        match chunk.stream {
            ExecStream::Stdout => stdout.extend(chunk.bytes),
            ExecStream::Stderr => stderr.extend(chunk.bytes),
        }
    }
    let code = handle.wait().await.expect("the exit code should report");
    (
        code,
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn the_sandbox_chain_reaches_allowlisted_targets_and_403s_the_rest() {
    let shim = build_shim();
    ensure_image().await;
    let origin_port = origin("proxied hello").await;

    let state = tempfile::tempdir().unwrap();
    let run_dir = state.path().join("run");
    std::fs::create_dir(&run_dir).unwrap();
    // The production scheme: a world-connectable socket confined by an
    // owner-only run dir.
    std::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

    let proxy = Arc::new(EgressProxy::new());
    let sid = test_sid();
    proxy
        .serve_session(&sid, &run_dir, EgressPolicy::new(["127.0.0.1".to_owned()]))
        .await
        .unwrap();

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let mut spec = SandboxSpec::new(IMAGE, &sid, "test-state");
    spec.command = vec!["/ctx/bin/ctx-shim".to_owned(), "init".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![
        BindMount {
            host: shim,
            container: "/ctx/bin/ctx-shim".to_owned(),
            mode: MountMode::ReadOnly,
        },
        BindMount {
            host: run_dir.clone(),
            container: "/ctx/sock".to_owned(),
            mode: MountMode::ReadWrite,
        },
    ];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let result = AssertUnwindSafe(async {
        // Retry until the shim's bridge is listening, then fetch through
        // the whole chain.
        let script = format!(
            "i=0; while [ $i -lt 50 ]; do \
               out=\"$(wget -q -O - http://127.0.0.1:{origin_port}/hello 2>/dev/null)\" \
                 && {{ printf '%s' \"$out\"; exit 0; }}; \
               i=$((i+1)); sleep 0.1 2>/dev/null || sleep 1; \
             done; echo bridge timeout >&2; exit 1"
        );
        let (code, stdout, stderr) = run(&driver, &id, &script).await;
        assert_eq!(code, 0, "stdout: {stdout}, stderr: {stderr}");
        assert_eq!(stdout, "proxied hello");

        let (code, stdout, stderr) =
            run(&driver, &id, "wget -O - http://denied.example/ 2>&1").await;
        assert_ne!(code, 0, "the denied fetch should fail: {stdout}");
        assert!(
            stdout.contains("403"),
            "the denial should surface as a 403: stdout: {stdout}, stderr: {stderr}"
        );
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    proxy.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

#[tokio::test]
#[ignore = "requires network egress to example.com"]
async fn a_connect_tunnel_carries_tls_to_a_real_443() {
    let _ = rustls::crypto::ring::default_provider().install_default();

    let dir = tempfile::tempdir().unwrap();
    let proxy = Arc::new(EgressProxy::new());
    let socket = proxy
        .serve_session(
            "live-connect",
            dir.path(),
            EgressPolicy::new(["example.com".to_owned()]),
        )
        .await
        .unwrap();

    // reqwest cannot target a unix-socket proxy; a loopback forwarder
    // stands in for the sandbox's net bridge.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let socket = socket.clone();
            tokio::spawn(async move {
                let Ok(mut upstream) = UnixStream::connect(&socket).await else {
                    return;
                };
                let _ = tokio::io::copy_bidirectional(&mut conn, &mut upstream).await;
            });
        }
    });

    let client = reqwest::Client::builder()
        .proxy(reqwest::Proxy::all(format!("http://{addr}")).unwrap())
        .build()
        .unwrap();

    let response = client.get("https://example.com/").send().await.unwrap();
    assert!(response.status().is_success(), "{}", response.status());
    let body = response.text().await.unwrap();
    assert!(!body.is_empty());

    // The same tunnel path refuses a non-allowlisted authority.
    let denied = client.get("https://www.iana.org/").send().await;
    assert!(denied.is_err(), "a denied CONNECT should fail the request");

    proxy.shutdown();
}
