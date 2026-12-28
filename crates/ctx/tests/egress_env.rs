//! Base-URL egress admissions and the profile-driven session files:
//! values of adapter-declared base-URL env keys in the profile and
//! session env layers admit their hosts into the session's egress
//! allow surface, the same layers select the codex provider entry
//! authored into `config.toml`, and an applied profile switch
//! recomputes both.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::sync::Arc;

use ctx::engine::Engine;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::harness::HarnessConfig;
use ctx::profiles::{self, ProfileEnv, ProfileKind};
use ctx::session::{ManagerConfig, SessionError};
use ctx::wire::{Event, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, lines, rig_with, wait_state, wait_until, write_kit,
};

/// The base-URL key the fake engine declares in these tests.
const BASE_URL_KEY: &str = "FAKE_BASE_URL";

/// A rig whose fake engine declares [`BASE_URL_KEY`], with one queued
/// completing turn.
fn base_url_rig() -> Rig {
    let script = lines(&[EXIT_OK]);
    rig_with(
        ScriptEngine::new(&[script]).with_base_url_keys(&[BASE_URL_KEY]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

/// Writes the given map as the profile env of `fake/<name>` in the
/// rig's state dir.
fn write_profile_env(rig: &Rig, name: &str, env: BTreeMap<String, String>) {
    profiles::save_env(
        rig.state_dir(),
        "fake",
        name,
        &ProfileEnv {
            env,
            ..ProfileEnv::default()
        },
    )
    .unwrap();
}

fn base_url_env(value: &str) -> BTreeMap<String, String> {
    BTreeMap::from([(BASE_URL_KEY.to_owned(), value.to_owned())])
}

#[tokio::test]
async fn an_https_session_env_base_url_admits_connect_to_its_default_port_only() {
    let rig = base_url_rig();
    let mut spec = create_spec("do it");
    spec.env = base_url_env("https://proxy.example");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("proxy.example", 443).is_ok());
    assert!(policy.check_connect("proxy.example", 8443).is_err());
    assert!(policy.check_connect("other.example", 443).is_err());
}

#[tokio::test]
async fn an_explicit_port_admits_exactly_that_connect_port() {
    let rig = base_url_rig();
    let mut spec = create_spec("do it");
    spec.env = base_url_env("https://proxy.example:8443/v1");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("proxy.example", 8443).is_ok());
    assert!(policy.check_connect("proxy.example", 443).is_err());
}

#[tokio::test]
async fn an_http_base_url_admits_the_forward_path_and_not_connect() {
    let rig = base_url_rig();
    let mut spec = create_spec("do it");
    spec.env = base_url_env("http://plain.example");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_forward("plain.example", 80).is_ok());
    assert!(policy.check_forward("plain.example", 8080).is_ok());
    assert!(policy.check_connect("plain.example", 80).is_err());
    assert!(policy.check_connect("plain.example", 443).is_err());
}

#[tokio::test]
async fn an_unparseable_session_env_base_url_fails_create_naming_the_key() {
    let rig = base_url_rig();
    let mut spec = create_spec("do it");
    spec.env = base_url_env("not a url");
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(matches!(err, SessionError::InvalidEgress { .. }), "{err}");
    assert!(err.to_string().contains(BASE_URL_KEY), "{err}");
}

#[tokio::test]
async fn an_unparseable_profile_env_base_url_admits_nothing_and_the_session_creates() {
    let rig = base_url_rig();
    write_profile_env(&rig, "default", base_url_env("not a url"));
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("proxy.example", 443).is_err());
    assert!(policy.check_forward("proxy.example", 80).is_err());
}

#[tokio::test]
async fn profile_and_session_env_base_urls_both_derive() {
    let rig = base_url_rig();
    write_profile_env(
        &rig,
        "default",
        base_url_env("https://profile-proxy.example"),
    );
    let mut spec = create_spec("do it");
    spec.env = base_url_env("https://session-proxy.example");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("profile-proxy.example", 443).is_ok());
    assert!(policy.check_connect("session-proxy.example", 443).is_ok());
}

#[tokio::test]
async fn an_applied_profile_switch_swaps_the_derived_admissions() {
    let rig = base_url_rig();
    write_profile_env(&rig, "p1", base_url_env("https://old-proxy.example"));
    write_profile_env(&rig, "p2", base_url_env("https://new-proxy.example"));
    let mut spec = create_spec("do it");
    spec.profiles = BTreeMap::from([("fake".to_owned(), "p1".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("old-proxy.example", 443).is_ok());
    assert!(policy.check_connect("new-proxy.example", 443).is_err());

    // No turn is running, so the switch applies before the call returns.
    rig.manager.set_profile(&sid, "fake", "p2").await.unwrap();
    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("new-proxy.example", 443).is_ok());
    assert!(
        policy.check_connect("old-proxy.example", 443).is_err(),
        "the old profile's admission must not linger"
    );
}

#[tokio::test]
async fn a_grok_profile_base_url_derives_an_egress_admission() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[EXIT_OK])]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.manager
        .register_engine(Arc::new(GrokEngine::new()) as Arc<dyn Engine>);
    profiles::save_env(
        rig.state_dir(),
        "grok",
        "work",
        &ProfileEnv {
            kind: ProfileKind::Env,
            env: BTreeMap::from([(
                "GROK_XAI_API_BASE_URL".to_owned(),
                "https://xai-proxy.example".to_owned(),
            )]),
        },
    )
    .unwrap();
    let mut spec = create_spec("do it");
    spec.profiles.insert("grok".to_owned(), "work".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("xai-proxy.example", 443).is_ok());
    assert!(policy.check_connect("xai-proxy.example", 8443).is_err());
    assert!(policy.check_connect("other.example", 443).is_err());
}

#[tokio::test]
async fn an_antigravity_profile_base_url_derives_an_egress_admission() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[EXIT_OK])]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    rig.manager
        .register_engine(Arc::new(AntigravityEngine::new()) as Arc<dyn Engine>);
    profiles::save_env(
        rig.state_dir(),
        "antigravity",
        "work",
        &ProfileEnv {
            kind: ProfileKind::Env,
            env: BTreeMap::from([(
                "GOOGLE_GEMINI_BASE_URL".to_owned(),
                "https://gemini-proxy.example".to_owned(),
            )]),
        },
    )
    .unwrap();
    let mut spec = create_spec("do it");
    spec.profiles
        .insert("antigravity".to_owned(), "work".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("gemini-proxy.example", 443).is_ok());
    assert!(policy.check_connect("gemini-proxy.example", 8443).is_err());
    assert!(policy.check_connect("other.example", 443).is_err());
}

/// The CLI takes the base URL from the config of its turn, so each turn
/// gets the one of the layers that also open the egress for it.
#[tokio::test]
async fn an_opencode_base_url_opens_the_egress_and_reaches_the_turn() {
    const KEY: &str = "OPENROUTER_BASE_URL";
    let env = |url: &str| BTreeMap::from([(KEY.to_owned(), url.to_owned())]);
    let profile = "https://profile-proxy.example/openrouter/v1";
    let session = "https://session-proxy.example/v1";
    for (own, url, host) in [
        (None, profile, "profile-proxy.example"),
        (Some(session), session, "session-proxy.example"),
    ] {
        let keys = OpencodeEngine::new().base_url_keys();
        let engine = ScriptEngine::new(&[lines(&[EXIT_OK])]).with_base_url_keys(keys);
        let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
        write_env_profile(&rig, "default", env(profile));
        let mut spec = create_spec("do it");
        spec.env = own.map(env).unwrap_or_default();
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let turn = &rig.engine.specs()[0];
        assert_eq!(turn.base_url.as_deref(), Some(url));
        let policy = rig.manager.egress_policy(&sid).await.unwrap();
        assert!(policy.check_connect(host, 443).is_ok(), "{host}");
        assert!(policy.check_connect("other.example", 443).is_err());
    }
}

/// A rig whose fake engine authors codex session files, with one
/// queued completing turn per script.
fn codex_files_rig(scripts: &[String]) -> Rig {
    rig_with(
        ScriptEngine::new(scripts).with_codex_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

/// Writes the given map as an env-kind profile `fake/<name>` in the
/// rig's state dir.
fn write_env_profile(rig: &Rig, name: &str, env: BTreeMap<String, String>) {
    profiles::save_env(
        rig.state_dir(),
        "fake",
        name,
        &ProfileEnv {
            kind: ProfileKind::Env,
            env,
        },
    )
    .unwrap();
}

/// The session's authored codex `config.toml` content.
fn authored_config(rig: &Rig, sid: &str) -> String {
    std::fs::read_to_string(
        rig.state_dir()
            .join("sessions")
            .join(sid)
            .join("engine/fake/config.toml"),
    )
    .unwrap()
}

/// The full expected config for an env-kind profile routing to
/// `base_url` under `env_key`.
fn provider_config(env_key: &str, base_url: &str) -> String {
    format!(
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         model_provider = \"ctx\"\n\
         \n\
         [model_providers.ctx]\n\
         name = \"ctx\"\n\
         base_url = \"{base_url}\"\n\
         env_key = \"{env_key}\"\n\
         wire_api = \"responses\"\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    )
}

#[tokio::test]
async fn an_applied_profile_switch_reauthors_the_session_files() {
    let rig = codex_files_rig(&[lines(&[EXIT_OK]), lines(&[EXIT_OK])]);
    write_env_profile(
        &rig,
        "p1",
        BTreeMap::from([("OPENAI_API_KEY".to_owned(), "k1".to_owned())]),
    );
    write_env_profile(
        &rig,
        "p2",
        BTreeMap::from([("CODEX_API_KEY".to_owned(), "k2".to_owned())]),
    );
    let mut spec = create_spec("do it");
    spec.profiles = BTreeMap::from([("fake".to_owned(), "p1".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        authored_config(&rig, &sid),
        provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
    );

    // No turn is running, so the switch applies before the call
    // returns; the files re-author at application, ahead of any next
    // turn.
    rig.manager.set_profile(&sid, "fake", "p2").await.unwrap();
    assert_eq!(
        authored_config(&rig, &sid),
        provider_config("CODEX_API_KEY", "https://api.openai.com/v1")
    );

    // An unwatched next turn runs against the re-authored config as
    // is: nothing rewrites it back to the old profile's entry.
    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            >= 2
    })
    .await;
    assert_eq!(rig.engine.specs().len(), 2, "the second turn should run");
    assert_eq!(
        authored_config(&rig, &sid),
        provider_config("CODEX_API_KEY", "https://api.openai.com/v1")
    );
}

#[tokio::test]
async fn session_env_overrides_profile_env_in_the_authored_provider_entry() {
    let rig = codex_files_rig(&[lines(&[EXIT_OK])]);
    // The profile's own layer would select CODEX_API_KEY (its
    // OPENAI_API_KEY is empty) and route to the profile proxy; the
    // session layer overrides both.
    write_env_profile(
        &rig,
        "default",
        BTreeMap::from([
            ("OPENAI_API_KEY".to_owned(), String::new()),
            ("CODEX_API_KEY".to_owned(), "pk".to_owned()),
            (
                "OPENAI_BASE_URL".to_owned(),
                "https://profile-proxy.example/v1".to_owned(),
            ),
        ]),
    );
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([
        ("OPENAI_API_KEY".to_owned(), "sk".to_owned()),
        (
            "OPENAI_BASE_URL".to_owned(),
            "https://session-proxy.example/v1".to_owned(),
        ),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    assert_eq!(
        authored_config(&rig, &sid),
        provider_config("OPENAI_API_KEY", "https://session-proxy.example/v1")
    );
}

#[tokio::test]
async fn kit_env_never_reaches_the_authored_provider_entry() {
    let rig = codex_files_rig(&[lines(&[EXIT_OK])]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[env]\nCODEX_API_KEY = \"kit-key\"\nOPENAI_BASE_URL = \"https://kit-proxy.example/v1\"\n",
    );
    write_env_profile(&rig, "default", BTreeMap::new());
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The kit's key does not select and its base URL does not route:
    // the entry falls back to the first declared key and the default
    // endpoint.
    assert_eq!(
        authored_config(&rig, &sid),
        provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
    );
}
