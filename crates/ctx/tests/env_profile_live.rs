//! Live env-profile turns through the wire, ignored by default: an
//! env-kind profile created over `profile.create`/`profile.set_env`
//! carries API-key auth (and, for claude and codex, a proxy base URL),
//! the `engine.status` sweep reports it authenticated with the account
//! identity unknown, and one pinned turn per engine completes. The
//! proxy host enters the session's egress allow set from the profile's
//! base-URL env key alone; the tests set no egress fields of their
//! own. opencode is env-kind only, so its arm is the engine's one auth
//! path: the key alone, against its provider domain; the grok arm runs
//! the same key-alone path on `XAI_API_KEY` against `api.x.ai`.
//!
//! Run explicitly (needs the local docker daemon, the sandbox image
//! build context, a proxy speaking both provider protocols for the
//! claude and codex arms, `OPENROUTER_API_KEY` for the opencode arm,
//! and `XAI_API_KEY` for the grok arm):
//! `CTX_LIVE_PROXY_ORIGIN=https://proxy.example CTX_LIVE_PROXY_KEY=... \
//!  OPENROUTER_API_KEY=... XAI_API_KEY=... \
//!  cargo test -p ctx --test env_profile_live -- --ignored --test-threads 1`
//! With `OPENROUTER_BASE_URL` set as well, opencode turns go to that URL.
//!
//! `CTX_LIVE_PROXY_ORIGIN` is the proxy's origin with no path: the
//! claude profile takes it verbatim as `ANTHROPIC_BASE_URL`, the codex
//! profile takes it `/v1`-suffixed as `OPENAI_BASE_URL`. Every key
//! value reaches the daemon only over the wire and is never printed.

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

use ctx::profiles::ProfileKind;
use ctx::store::{FsStore, Store};
use ctx::wire::{EngineStatus, ProfileCreate, ProfileSetEnv, Request, SessionCreate};
use futures_util::FutureExt;
use serde_json::{Value, json};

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
#[path = "common/rig.rs"]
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
use common_image::seed_engine_cache;
use common_live::{LiveEngine, build_test_image, openrouter_base_url};
use common_rig::{
    Client, collect_json_lines, hello, request, result_text, spawn_daemon, teardown, wait_completed,
};
use common_wire::connect;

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

/// The openrouter API key, from the runner's env.
fn openrouter_key() -> String {
    std::env::var("OPENROUTER_API_KEY").expect("OPENROUTER_API_KEY must carry the openrouter key")
}

/// The xAI API key, from the runner's env.
fn xai_key() -> String {
    std::env::var("XAI_API_KEY").expect("XAI_API_KEY must carry the xAI key")
}

/// Boots `ctx serve` on a fresh state dir seeded with the engine's
/// pinned binary and the test image tag.
async fn start_daemon(engine: &LiveEngine) -> (tempfile::TempDir, tokio::process::Child) {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), engine.id, engine.pin).await;
    let daemon = spawn_daemon(state.path()).await;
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
    hello(&mut client).await;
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
        let events = wait_completed(&mut client, &sid).await;
        let answer = result_text(&events);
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

    teardown(
        state.path(),
        &mut daemon,
        std::slice::from_ref(&sid),
        outcome,
    )
    .await;
    (state, sid)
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
    let engine = LiveEngine::claude_host();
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

/// The opencode turn is the env-kind-only engine's whole auth story:
/// the profile's `OPENROUTER_API_KEY` reaches the engine as process
/// env, the turn completes against the provider domain, and no
/// credential artifact exists anywhere in the state dir afterwards -
/// nothing persists to `auth.json` on this path.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_env_profile_opencode_turn_authenticates_from_the_key_alone() {
    let engine = LiveEngine::opencode();
    let mut env = BTreeMap::from([("OPENROUTER_API_KEY".to_owned(), openrouter_key())]);
    env.extend(openrouter_base_url().map(|url| ("OPENROUTER_BASE_URL".to_owned(), url)));
    let (state, sid) = env_profile_turn(&engine, None, env).await;

    for artifact in ["auth.json", "mcp-auth.json"] {
        assert!(
            !file_named_exists(state.path(), artifact),
            "an env profile leaves no {artifact} anywhere in the state dir"
        );
    }

    // The engine's own state landed session-side through the shadow
    // symlinks, and the agent table stored the engine session.
    let session_dir = state.path().join("sessions").join(&sid);
    let db = session_dir.join("engine/opencode/.local/share/opencode/opencode.db");
    assert!(
        fs::metadata(&db).unwrap().len() > 0,
        "the sqlite store lands in session-owned state"
    );
    let meta = FsStore::open(state.path())
        .unwrap()
        .read_meta(&sid)
        .unwrap();
    let session = meta.agents["a1"]
        .engine_sessions
        .get(engine.id)
        .expect("the agent table holds the engine session");
    assert!(session.starts_with("ses_"), "an opencode id: {session}");
    eprintln!("opencode engine session: {session}");
}

/// The grok turn authenticates from `XAI_API_KEY` alone: the key
/// exists only as process env on the engine invocation, writes no
/// credential artifact of any kind, the agent's stored engine session
/// names the session tree that lands session-side through the shadow
/// symlinks, and the turn's `usage` event settles its cost.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn an_env_profile_grok_turn_authenticates_from_the_key_alone() {
    let engine = LiveEngine::grok_env();
    let env = BTreeMap::from([("XAI_API_KEY".to_owned(), xai_key())]);
    let (state, sid) = env_profile_turn(&engine, Some("low"), env).await;

    for artifact in ["auth.json", "auth.json.lock"] {
        assert!(
            !file_named_exists(state.path(), artifact),
            "an env profile leaves no {artifact} anywhere in the state dir"
        );
    }

    // The agent table stored the engine session, and the engine's own
    // tree for it landed session-side through the shadow symlinks.
    let meta = FsStore::open(state.path())
        .unwrap()
        .read_meta(&sid)
        .unwrap();
    let native = meta.agents["a1"]
        .engine_sessions
        .get(engine.id)
        .expect("the agent table holds the engine session")
        .clone();
    let session_dir = state.path().join("sessions").join(&sid);
    assert!(
        file_named_exists(
            &session_dir
                .join("engine/grok/sessions/%2Fworkspace")
                .join(&native),
            "summary.json"
        ),
        "the stored session's record lands in session-owned state"
    );

    let usage = fs::read_to_string(session_dir.join("events.jsonl"))
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|v| v["type"] == "usage")
        .expect("the turn settles a usage event");
    assert!(
        usage["data"]["cost_usd"]
            .as_f64()
            .is_some_and(|cost| cost > 0.0),
        "the usage event settles a paid turn's cost: {usage}"
    );
    eprintln!("grok engine session: {native}, usage: {}", usage["data"]);
}
