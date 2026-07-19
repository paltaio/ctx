//! Live env-profile turns through the wire, ignored by default: an
//! env-kind profile created over `profile.create`/`profile.set_env`
//! carries API-key auth and a proxy base URL, the `engine.status`
//! sweep reports it authenticated with the account identity unknown,
//! and one pinned turn per engine completes against the proxied
//! backend. The proxy host enters the session's egress allow set from
//! the profile's base-URL env key alone; the tests set no egress
//! fields of their own.
//!
//! Run explicitly (needs the local docker daemon, the sandbox image
//! build context, and a proxy speaking both provider protocols):
//! `CTX_LIVE_PROXY_ORIGIN=https://proxy.example CTX_LIVE_PROXY_KEY=... \
//!  cargo test -p ctx --test env_profile_live -- --ignored --test-threads 1`
//!
//! `CTX_LIVE_PROXY_ORIGIN` is the proxy's origin with no path: the
//! claude profile takes it verbatim as `ANTHROPIC_BASE_URL`, the codex
//! profile takes it `/v1`-suffixed as `OPENAI_BASE_URL`. Both values
//! reach the daemon only over the wire and are never printed.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::profiles::ProfileKind;
use ctx::sandbox::{DeploymentScope, DockerDriver, SESSION_LABEL, STATE_DIR_LABEL, SandboxDriver};
use ctx::wire::{
    EngineStatus, Event, Frame, FrameCodec, Hello, ProfileCreate, ProfileSetEnv, ReqFrame, Request,
    ResFrame, SessionCreate, SessionKill, SessionState, Shutdown,
};
use futures_util::{FutureExt, SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image builder and engine descriptors"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;
use common_image::{TEST_TAG, seed_engine_cache};
use common_live::{LiveEngine, build_test_image};
use common_wire::{connect, send_req};

/// How long one stage may take; each is at most one cheap-model turn.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The env-kind profile every test creates over the wire.
const PROFILE: &str = "proxy";

const PROMPT: &str = "Do not run any tools. Reply with exactly: ok";

/// The proxy origin the base-URL keys point at, from the runner's env.
fn proxy_origin() -> String {
    std::env::var("CTX_LIVE_PROXY_ORIGIN")
        .expect("CTX_LIVE_PROXY_ORIGIN must carry the proxy origin (scheme and host, no path)")
}

/// The proxy API key, from the runner's env.
fn proxy_key() -> String {
    std::env::var("CTX_LIVE_PROXY_KEY").expect("CTX_LIVE_PROXY_KEY must carry the proxy API key")
}

type Client = common_wire::Client<UnixStream>;

/// One request on a quiet connection: the next frame is its response.
async fn request(client: &mut Client, id: &str, req: &Request) -> ResFrame {
    send_req(client, id, req).await;
    let res = common_wire::next_res(client, STAGE_WAIT).await;
    assert_eq!(res.id, id);
    res
}

/// Reads event frames until the predicate holds over everything seen;
/// panics past the stage deadline.
async fn expect_events(
    client: &mut Client,
    what: &str,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    let mut seen = Vec::new();
    loop {
        if pred(&seen) {
            return seen;
        }
        let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            panic!("timed out waiting for {what}; seen: {seen:#?}");
        };
        let frame = tokio::time::timeout(remaining, common_wire::next_frame(client, STAGE_WAIT))
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for {what}; seen: {seen:#?}"));
        match frame {
            Frame::Event(event) => seen.push(Event::decode(&event.r#type, &event.data).unwrap()),
            other => panic!("expected an event frame, got {other:?}"),
        }
    }
}

async fn wait_for_socket(socket: &Path, daemon: &mut tokio::process::Child) {
    for _ in 0..600 {
        if socket.exists() {
            return;
        }
        if let Some(status) = daemon.try_wait().unwrap() {
            panic!("the daemon exited before serving: {status:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the daemon socket never appeared");
}

/// Best-effort cleanup on a fresh connection: destroy the session's
/// sandbox, then stop the daemon.
async fn shutdown_daemon(socket: &Path, sid: &str) -> Result<(), String> {
    let stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("cannot connect for cleanup: {e}"))?;
    let mut client = Framed::new(stream, FrameCodec);
    let steps = [
        ("h", Request::Hello(Hello { proto: vec![2] })),
        (
            "kill",
            Request::SessionKill(SessionKill {
                session: sid.to_owned(),
            }),
        ),
        ("bye", Request::Shutdown(Shutdown {})),
    ];
    for (id, req) in steps {
        let frame = Frame::Req(ReqFrame::new(id, &req).map_err(|e| format!("encode failed: {e}"))?);
        client
            .send(&frame)
            .await
            .map_err(|e| format!("send failed: {e}"))?;
        loop {
            let item = tokio::time::timeout(Duration::from_mins(1), client.next())
                .await
                .map_err(|_| format!("timed out on cleanup {id}"))?
                .ok_or_else(|| format!("connection closed on cleanup {id}"))?
                .map_err(|e| format!("cleanup transport failed: {e}"))?
                .map_err(|e| format!("cleanup frame failed: {e}"))?;
            match item {
                Frame::Res(res) if res.id == id => {
                    if !res.ok {
                        return Err(format!("cleanup {id} refused: {res:?}"));
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Destroys any container of this state dir's deployment still carrying
/// the session label, for when the daemon could not be asked to clean
/// up.
async fn destroy_leftover_sandboxes(state_dir: &Path, sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let digest = DeploymentScope::resolve(state_dir).digest;
    let leftover = driver
        .list(&[
            format!("{SESSION_LABEL}={sid}"),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .expect("the labeled containers should list");
    for info in leftover {
        eprintln!("destroying leaked sandbox {}", info.id.as_str());
        driver
            .destroy(&info.id)
            .await
            .expect("the sandbox should be destroyed");
    }
}

/// Boots `ctx serve` on a fresh state dir seeded with the engine's
/// pinned binary and the test image tag.
async fn start_daemon(engine: &LiveEngine) -> (tempfile::TempDir, tokio::process::Child) {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), engine.id, engine.pin).await;
    fs::write(
        state.path().join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let socket = state.path().join("ctx.sock");
    let mut daemon = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--state-dir")
        .arg(state.path())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_for_socket(&socket, &mut daemon).await;
    (state, daemon)
}

/// Creates the env-kind profile, replaces its env map, and asserts the
/// engine-wide `engine.status` sweep: the profile answers authenticated
/// from the env map alone, and the exact shape proves every account
/// identity field stays off the wire.
async fn create_env_profile(client: &mut Client, engine_id: &str, env: BTreeMap<String, String>) {
    let res = request(
        client,
        "p1",
        &Request::ProfileCreate(ProfileCreate {
            engine: engine_id.to_owned(),
            name: PROFILE.to_owned(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(res.ok, "profile.create failed: {res:?}");

    let res = request(
        client,
        "p2",
        &Request::ProfileSetEnv(ProfileSetEnv {
            engine: engine_id.to_owned(),
            name: PROFILE.to_owned(),
            env,
        }),
    )
    .await;
    assert!(res.ok, "profile.set_env failed: {res:?}");

    let res = request(
        client,
        "s1",
        &Request::EngineStatus(EngineStatus {
            engine: engine_id.to_owned(),
            profile: None,
        }),
    )
    .await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({
            "engine": engine_id,
            "profiles": [{"name": PROFILE, "status": "authenticated"}],
        })
    );
}

/// Drives one env-profile turn end to end over the wire: creates the
/// env-kind profile, replaces its env map, asserts the `engine.status`
/// sweep row, runs one pinned turn to its result, and shuts the daemon
/// down. Returns the state dir and session id for stream inspection.
async fn env_profile_turn(
    engine: &LiveEngine,
    effort: Option<&str>,
    env: BTreeMap<String, String>,
) -> (tempfile::TempDir, String) {
    let (state, mut daemon) = start_daemon(engine).await;
    let socket = state.path().join("ctx.sock");
    let mut client = connect(&socket).await;
    common_wire::hello(&mut client, STAGE_WAIT).await;
    create_env_profile(&mut client, engine.id, env).await;

    let res = request(
        &mut client,
        "c1",
        &Request::SessionCreate(Box::new(SessionCreate {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            effort: effort.map(str::to_owned),
            prompt: PROMPT.to_owned(),
            profiles: BTreeMap::from([(engine.id.to_owned(), PROFILE.to_owned())]),
            ..SessionCreate::default()
        })),
    )
    .await;
    assert!(res.ok, "session.create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    eprintln!("live env-profile session {sid} created on {}", engine.id);

    let outcome = AssertUnwindSafe(async {
        let events = expect_events(&mut client, "the completed turn", |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
        })
        .await;
        let answer = events
            .iter()
            .find_map(|e| match e {
                Event::SessionResult(r) => Some(r.text.clone()),
                _ => None,
            })
            .expect("the completed session leaves a session.result");
        assert!(
            answer.to_lowercase().contains("ok"),
            "the proxied turn answers the prompt: {answer:?}"
        );
        eprintln!(
            "live env-profile turn ok on {}: answer {answer:?}",
            engine.id
        );
    })
    .catch_unwind()
    .await;

    let cleanup = shutdown_daemon(&socket, &sid).await;
    let exited = tokio::time::timeout(Duration::from_mins(1), daemon.wait()).await;
    if exited.is_err() {
        let _ = daemon.start_kill();
        let _ = daemon.wait().await;
    }
    if let Err(reason) = &cleanup {
        eprintln!("daemon cleanup failed ({reason}); destroying the sandbox directly");
        destroy_leftover_sandboxes(state.path(), &sid).await;
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    cleanup.expect("the daemon should kill the session and shut down");
    let status = exited
        .expect("the daemon should exit after shutdown")
        .unwrap();
    assert!(
        status.success(),
        "the daemon should exit cleanly: {status:?}"
    );
    (state, sid)
}

/// Every line of every file under a directory tree whose name carries
/// the needle, parsed as JSON.
fn collect_json_lines(dir: &Path, needle: &str, into: &mut Vec<Value>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_json_lines(&path, needle, into);
        } else if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().contains(needle))
        {
            into.extend(
                fs::read_to_string(&path)
                    .unwrap()
                    .lines()
                    .filter_map(|line| serde_json::from_str::<Value>(line).ok()),
            );
        }
    }
}

/// Whether any file under the tree carries the exact name.
fn file_named_exists(dir: &Path, name: &str) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            file_named_exists(&path, name)
        } else {
            path.file_name().is_some_and(|n| n == name)
        }
    })
}

/// The claude turn runs env-only auth fully headless: no credential
/// artifact exists anywhere in the state dir, the profile's
/// `ANTHROPIC_BASE_URL` (origin form) plus `ANTHROPIC_API_KEY` reach
/// the engine as process env, and the stream's `system/init` line
/// names `ANTHROPIC_API_KEY` as the resolved key source.
#[tokio::test]
#[ignore = "requires the local docker daemon, CTX_LIVE_PROXY_ORIGIN, and CTX_LIVE_PROXY_KEY"]
async fn an_env_profile_claude_turn_authenticates_and_completes_through_the_proxy() {
    let engine = LiveEngine::claude();
    let env = BTreeMap::from([
        ("ANTHROPIC_API_KEY".to_owned(), proxy_key()),
        ("ANTHROPIC_BASE_URL".to_owned(), proxy_origin()),
    ]);
    let (state, sid) = env_profile_turn(&engine, None, env).await;

    assert!(
        !file_named_exists(state.path(), ".credentials.json"),
        "an env profile leaves no credential artifact in the state dir"
    );

    let mut lines = Vec::new();
    collect_json_lines(
        &state.path().join("sessions").join(&sid).join("raw"),
        "",
        &mut lines,
    );
    let source = lines
        .iter()
        .find_map(|v| v.get("apiKeySource").and_then(Value::as_str));
    assert_eq!(
        source,
        Some("ANTHROPIC_API_KEY"),
        "the stream's system/init names the profile's env key as the key source"
    );
    eprintln!("claude stream apiKeySource: {source:?}");
}

/// The codex turn exercises the authored provider entry: the
/// ctx-authored `config.toml` carries the profile's `OPENAI_BASE_URL`
/// (`/v1` form) and the name of `OPENAI_API_KEY` while the key value
/// stays out of it, and the rollout's `turn_context` lines all name
/// the pinned model.
#[tokio::test]
#[ignore = "requires the local docker daemon, CTX_LIVE_PROXY_ORIGIN, and CTX_LIVE_PROXY_KEY"]
async fn an_env_profile_codex_turn_authenticates_and_completes_through_the_proxy() {
    let engine = LiveEngine::codex();
    let key = proxy_key();
    let base_url = format!("{}/v1", proxy_origin());
    let env = BTreeMap::from([
        ("OPENAI_API_KEY".to_owned(), key.clone()),
        ("OPENAI_BASE_URL".to_owned(), base_url.clone()),
    ]);
    let (state, sid) = env_profile_turn(&engine, Some("low"), env).await;

    let engine_dir = state
        .path()
        .join("sessions")
        .join(&sid)
        .join("engine")
        .join("codex");
    let config = fs::read_to_string(engine_dir.join("config.toml")).unwrap();
    assert!(
        config.contains("env_key = \"OPENAI_API_KEY\""),
        "the provider entry names the auth key"
    );
    assert!(
        config.contains(&base_url),
        "the provider entry carries the profile's base URL"
    );
    assert!(
        !config.contains(&key),
        "the key value never lands in the authored config"
    );

    let mut lines = Vec::new();
    collect_json_lines(&engine_dir, ".jsonl", &mut lines);
    let models: Vec<&str> = lines
        .iter()
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("turn_context"))
        .filter_map(|v| v["payload"]["model"].as_str())
        .collect();
    assert!(
        !models.is_empty(),
        "the rollout records at least one turn_context"
    );
    assert!(
        models.iter().all(|m| *m == engine.model),
        "every turn_context names the pinned model: {models:?}"
    );
    eprintln!("codex rollout turn_context models: {models:?}");
}
