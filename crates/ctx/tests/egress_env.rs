//! Base-URL egress admissions: values of adapter-declared base-URL env
//! keys in the profile and session env layers admit their hosts into
//! the session's egress allow surface, recomputed when a profile
//! switch applies.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;

use ctx::harness::HarnessConfig;
use ctx::profiles::{self, ProfileEnv};
use ctx::session::{ManagerConfig, SessionError};
use ctx::wire::SessionState;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{EXIT_OK, Rig, ScriptEngine, create_spec, lines, rig_with, wait_state};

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
