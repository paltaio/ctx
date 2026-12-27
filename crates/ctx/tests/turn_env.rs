//! Embedder env delivery into engine turn execs: the kit, profile, and
//! session layers merge beneath the adapter's own env, later layers
//! overriding earlier keys and ctx-owned keys always winning.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::fake::SCRIPT_ENV;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, GUARD_ENV};
use ctx::harness::HarnessConfig;
use ctx::profiles::{self, ProfileEnv};
use ctx::session::{AGENT_TOKEN_ENV, ManagerConfig};
use ctx::wire::SessionState;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, wait_state, wait_until, write_kit,
};

/// The env of one recorded sandbox exec, as a map.
fn env_of(spec: &ExecSpec) -> BTreeMap<String, String> {
    let ExecSpec::Sandbox { env, .. } = spec else {
        panic!("expected a sandbox exec");
    };
    env.iter().cloned().collect()
}

/// Writes the given map as the profile env of `<engine>/default` in the
/// rig's state dir.
fn write_profile_env(rig: &common_fake::Rig, engine: &str, env: BTreeMap<String, String>) {
    profiles::save_env(
        rig.state_dir(),
        engine,
        "default",
        &ProfileEnv {
            env,
            ..ProfileEnv::default()
        },
    )
    .unwrap();
}

#[tokio::test]
async fn profile_and_session_env_merge_beneath_the_adapter_in_order() {
    let script = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let rig = rig(&[script]);
    write_profile_env(
        &rig,
        "fake",
        BTreeMap::from([
            ("APP_SHARED".to_owned(), "from-profile".to_owned()),
            ("APP_PROFILE".to_owned(), "p".to_owned()),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([
        ("APP_SHARED".to_owned(), "from-session".to_owned()),
        ("APP_SESSION".to_owned(), "s".to_owned()),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["APP_SHARED"], "from-session",
        "session overrides profile"
    );
}

#[tokio::test]
async fn kit_env_is_the_lowest_layer_beneath_profile_and_session() {
    let script = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let rig = rig(&[script]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[env]\nAPP_KIT = \"k\"\nAPP_VS_PROFILE = \"from-kit\"\nAPP_VS_SESSION = \"from-kit\"\n",
    );
    write_profile_env(
        &rig,
        "fake",
        BTreeMap::from([("APP_VS_PROFILE".to_owned(), "from-profile".to_owned())]),
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    spec.env = BTreeMap::from([("APP_VS_SESSION".to_owned(), "from-session".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_KIT"], "k", "a kit-only key reaches the exec");
    assert_eq!(env["APP_VS_PROFILE"], "from-profile", "profile beats kit");
    assert_eq!(env["APP_VS_SESSION"], "from-session", "session beats kit");
}

#[tokio::test]
async fn a_hand_edited_profile_env_file_cannot_override_reserved_keys() {
    let script = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let rig = rig(std::slice::from_ref(&script));
    // Written straight to the host-side file, bypassing the wire
    // layer's reserved-key validation, as a host-side edit would.
    write_profile_env(
        &rig,
        "fake",
        BTreeMap::from([
            (SCRIPT_ENV.to_owned(), "hijacked".to_owned()),
            (AGENT_TOKEN_ENV.to_owned(), "stolen".to_owned()),
        ]),
    );
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env[SCRIPT_ENV], script, "the adapter's script value wins");
    assert_ne!(env[AGENT_TOKEN_ENV], "stolen");
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

#[tokio::test]
async fn a_kit_env_reserved_key_is_outranked_not_rejected() {
    let script = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let rig = rig(std::slice::from_ref(&script));
    // Kit env is filesystem-authored and lowest-precedence, so a
    // reserved key passes create and merge order buries it.
    write_kit(
        rig.state_dir(),
        "tools",
        &format!("[env]\n{SCRIPT_ENV} = \"hijacked\"\n"),
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env[SCRIPT_ENV], script, "the adapter's script value wins");
}

#[tokio::test]
async fn embedder_env_reaches_a_claude_turn_exec() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(ClaudeEngine::new()) as Arc<dyn Engine>);
    write_profile_env(
        &rig,
        "claude",
        BTreeMap::from([
            ("APP_PROFILE".to_owned(), "p".to_owned()),
            ("CLAUDE_CONFIG_DIR".to_owned(), "/tmp/hijack".to_owned()),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.engine = "claude".to_owned();
    spec.model = Some("haiku".to_owned());
    spec.profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    spec.env = BTreeMap::from([("APP_SESSION".to_owned(), "s".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    // No claude binary exists in the test bin dir, so the spawn fails
    // after the spec is recorded; the recorded env is the assertion
    // surface.
    wait_until(&rig.store, &sid, |_| !rig.runner.specs().is_empty()).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["CLAUDE_CONFIG_DIR"], "/ctx/profile/claude",
        "the adapter's value survives a colliding profile key"
    );
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

#[tokio::test]
async fn embedder_env_reaches_a_codex_turn_exec() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(CodexEngine::new()) as Arc<dyn Engine>);
    write_profile_env(
        &rig,
        "codex",
        BTreeMap::from([
            ("APP_PROFILE".to_owned(), "p".to_owned()),
            ("CODEX_HOME".to_owned(), "/tmp/hijack".to_owned()),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.engine = "codex".to_owned();
    spec.model = Some("gpt-5.4-mini".to_owned());
    spec.profiles = BTreeMap::from([("codex".to_owned(), "default".to_owned())]);
    spec.env = BTreeMap::from([("APP_SESSION".to_owned(), "s".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    // No codex binary exists in the test bin dir, so the spawn fails
    // after the spec is recorded; the recorded env is the assertion
    // surface.
    wait_until(&rig.store, &sid, |_| !rig.runner.specs().is_empty()).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["CODEX_HOME"], "/ctx/profile/codex",
        "the adapter's value survives a colliding profile key"
    );
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

#[tokio::test]
async fn embedder_env_reaches_an_opencode_turn_exec() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(OpencodeEngine::new()) as Arc<dyn Engine>);
    // The auth key is the one env-kind profiles exist to set and stays
    // unreserved; HOME and the inline config are adapter-owned.
    write_profile_env(
        &rig,
        "opencode",
        BTreeMap::from([
            ("APP_PROFILE".to_owned(), "p".to_owned()),
            ("OPENROUTER_API_KEY".to_owned(), "sk-or-test".to_owned()),
            ("HOME".to_owned(), "/tmp/hijack".to_owned()),
            (
                "OPENCODE_CONFIG_CONTENT".to_owned(),
                "{\"share\":\"auto\"}".to_owned(),
            ),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.engine = "opencode".to_owned();
    spec.model = Some("openrouter/openai/gpt-4.1-nano".to_owned());
    spec.profiles = BTreeMap::from([("opencode".to_owned(), "default".to_owned())]);
    spec.env = BTreeMap::from([("APP_SESSION".to_owned(), "s".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    // No opencode binary exists in the test bin dir, so the spawn fails
    // after the spec is recorded; the recorded env is the assertion
    // surface.
    wait_until(&rig.store, &sid, |_| !rig.runner.specs().is_empty()).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["OPENROUTER_API_KEY"], "sk-or-test",
        "the profile's auth key reaches the exec"
    );
    assert_eq!(
        env["HOME"], "/ctx/profile/opencode",
        "the adapter's value survives a colliding profile key"
    );
    assert!(
        env["OPENCODE_CONFIG_CONTENT"].contains("\"share\":\"disabled\""),
        "the adapter's inline config survives a colliding profile key: {}",
        env["OPENCODE_CONFIG_CONTENT"]
    );
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

#[tokio::test]
async fn embedder_env_reaches_a_grok_turn_exec() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(GrokEngine::new()) as Arc<dyn Engine>);
    // The auth key is the one env-kind profiles exist to set and stays
    // unreserved; the home pair is adapter-owned.
    write_profile_env(
        &rig,
        "grok",
        BTreeMap::from([
            ("APP_PROFILE".to_owned(), "p".to_owned()),
            ("XAI_API_KEY".to_owned(), "xai-test".to_owned()),
            ("HOME".to_owned(), "/tmp/hijack".to_owned()),
            ("GROK_HOME".to_owned(), "/tmp/hijack".to_owned()),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.engine = "grok".to_owned();
    spec.model = Some("grok-4.5".to_owned());
    spec.profiles = BTreeMap::from([("grok".to_owned(), "default".to_owned())]);
    spec.env = BTreeMap::from([("APP_SESSION".to_owned(), "s".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    // No grok binary exists in the test bin dir, so the spawn fails
    // after the spec is recorded; the recorded env is the assertion
    // surface.
    wait_until(&rig.store, &sid, |_| !rig.runner.specs().is_empty()).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["XAI_API_KEY"], "xai-test",
        "the profile's auth key reaches the exec"
    );
    for key in ["HOME", "GROK_HOME"] {
        assert_eq!(
            env[key], "/ctx/profile/grok",
            "the adapter's {key} survives a colliding profile key"
        );
    }
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

#[tokio::test]
async fn embedder_env_reaches_an_antigravity_turn_exec() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(AntigravityEngine::new()) as Arc<dyn Engine>);
    write_profile_env(
        &rig,
        "antigravity",
        BTreeMap::from([
            ("APP_PROFILE".to_owned(), "p".to_owned()),
            ("GEMINI_API_KEY".to_owned(), "key-test".to_owned()),
            ("HOME".to_owned(), "/tmp/hijack".to_owned()),
            ("AGY_CLI_DISABLE_AUTO_UPDATE".to_owned(), "false".to_owned()),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.engine = "antigravity".to_owned();
    spec.model = Some("gemini-3.6-flash".to_owned());
    spec.profiles = BTreeMap::from([("antigravity".to_owned(), "default".to_owned())]);
    spec.env = BTreeMap::from([("APP_SESSION".to_owned(), "s".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    // No antigravity binary exists in the test bin dir, so the spawn
    // fails after the spec is recorded; the recorded env is the
    // assertion surface.
    wait_until(&rig.store, &sid, |_| !rig.runner.specs().is_empty()).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(env["APP_PROFILE"], "p");
    assert_eq!(env["APP_SESSION"], "s");
    assert_eq!(
        env["GEMINI_API_KEY"], "key-test",
        "the profile's auth key reaches the exec"
    );
    assert_eq!(
        env["HOME"], "/ctx/profile/antigravity",
        "the adapter's value survives a colliding profile key"
    );
    assert_eq!(env["AGY_CLI_DISABLE_AUTO_UPDATE"], "true");
    assert_eq!(env["AGY_CLI_MODEL_API_MAX_RETRIES"], "2");
    assert!(!env[AGENT_TOKEN_ENV].is_empty());
}

/// A rig whose `fake` engine runs under the command guard.
fn guarded_rig(script: &str) -> common_fake::Rig {
    common_fake::rig_with(
        ScriptEngine::new(&[script.to_owned()]),
        ManagerConfig {
            guarded_engines: BTreeSet::from(["fake".to_owned()]),
            ..ManagerConfig::default()
        },
        HarnessConfig::default(),
    )
}

#[tokio::test]
async fn a_guarded_exec_puts_the_guard_ahead_of_the_image_path() {
    let rig = guarded_rig(&lines(&[final_line("done"), EXIT_OK.to_owned()]));
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(
        env["PATH"],
        "/usr/local/lib/ctx/guard:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/ctx/bin"
    );
    assert_eq!(env[GUARD_ENV], "1");
}

#[tokio::test]
async fn a_guarded_exec_puts_the_guard_ahead_of_an_embedder_path() {
    let rig = guarded_rig(&lines(&[final_line("done"), EXIT_OK.to_owned()]));
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([("PATH".to_owned(), "/opt/tools/bin:/usr/bin".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let env = env_of(&rig.runner.specs()[0]);
    assert_eq!(
        env["PATH"],
        "/usr/local/lib/ctx/guard:/opt/tools/bin:/usr/bin"
    );
    assert_eq!(env[GUARD_ENV], "1");
}

/// Writes a kit and a hand-edited profile that both set `CTX_GUARD` to
/// the given value, runs a turn on them, and returns the exec's env.
async fn env_with_embedder_guard(rig: common_fake::Rig, value: &str) -> BTreeMap<String, String> {
    write_kit(
        rig.state_dir(),
        "tools",
        &format!("[env]\n{GUARD_ENV} = \"{value}\"\n"),
    );
    write_profile_env(
        &rig,
        "fake",
        BTreeMap::from([(GUARD_ENV.to_owned(), value.to_owned())]),
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    env_of(&rig.runner.specs()[0])
}

#[tokio::test]
async fn a_kit_or_profile_cannot_switch_the_guard_flag() {
    let script = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let guarded = env_with_embedder_guard(guarded_rig(&script), "0").await;
    assert_eq!(guarded[GUARD_ENV], "1");
    let unguarded = env_with_embedder_guard(rig(&[script]), "1").await;
    assert!(!unguarded.contains_key(GUARD_ENV));
}

#[tokio::test]
async fn a_guarded_exec_env_brings_the_guard_back_after_a_path_reset() {
    let rig = guarded_rig(&lines(&[final_line("done"), EXIT_OK.to_owned()]));
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The image's `/etc/profile` sets `PATH` anew before it sources the
    // profile script.
    let output = std::process::Command::new("/bin/sh")
        .args(["-c", "PATH=/usr/bin:/bin; . \"$0\"; printf %s \"$PATH\""])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../image/ctx-guard.sh"
        ))
        .env_clear()
        .envs(env_of(&rig.runner.specs()[0]))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "/usr/local/lib/ctx/guard:/usr/bin:/bin"
    );
}

#[tokio::test]
async fn an_unguarded_exec_carries_no_path_or_guard_flag() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let env = env_of(&rig.runner.specs()[0]);
    assert!(!env.contains_key("PATH"));
    assert!(!env.contains_key(GUARD_ENV));
}
