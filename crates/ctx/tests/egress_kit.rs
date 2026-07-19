//! Kit-derived egress admissions: per-server `egress` entries from a
//! session's kit manifest union into the session's egress allow set at
//! create, share the session entry grammar, and stay fixed across
//! profile switches; kit `[env]` base URLs derive no admission.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::error::Error;

use ctx::harness::HarnessConfig;
use ctx::profiles::{self, ProfileEnv};
use ctx::session::{ManagerConfig, SessionError};
use ctx::wire::{EgressSpec, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, lines, rig_with, wait_state, write_kit,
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

/// Creates a session on the named kit and waits for its queued turn.
async fn kitted_session(rig: &Rig, kit: &str) -> String {
    let mut spec = create_spec("do it");
    spec.kit = Some(kit.to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    sid
}

#[tokio::test]
async fn kit_server_egress_entries_admit_their_hosts() {
    let rig = base_url_rig();
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"mcp.exa.example\", \"alt.exa.example:8443\"]\n\n\
         [[mcp]]\nname = \"docs\"\ntransport = \"http\"\nurl = \"https://docs.example/mcp\"\n",
    );
    let sid = kitted_session(&rig, "tools").await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    // A bare entry pins CONNECT to 443 and forwards to any port.
    assert!(policy.check_connect("mcp.exa.example", 443).is_ok());
    assert!(policy.check_connect("mcp.exa.example", 8443).is_err());
    assert!(policy.check_forward("mcp.exa.example", 8080).is_ok());
    // A ported entry admits exactly its CONNECT port.
    assert!(policy.check_connect("alt.exa.example", 8443).is_ok());
    assert!(policy.check_connect("alt.exa.example", 443).is_err());
    assert!(policy.check_connect("other.example", 443).is_err());
    // An http server's url host is admitted only when an egress entry
    // names it.
    assert!(policy.check_connect("docs.example", 443).is_err());
}

#[tokio::test]
async fn kit_and_session_egress_entries_union() {
    let rig = base_url_rig();
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"shared.example\", \"kit-only.example\"]\n",
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    spec.egress = Some(EgressSpec {
        mode: None,
        allow: vec![
            "shared.example".to_owned(),
            "session-only.example".to_owned(),
        ],
        deny: Vec::new(),
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("kit-only.example", 443).is_ok());
    assert!(policy.check_connect("session-only.example", 443).is_ok());
    // An entry both lists carry still pins its bare-entry ports.
    assert!(policy.check_connect("shared.example", 443).is_ok());
    assert!(policy.check_connect("shared.example", 8443).is_err());
}

#[tokio::test]
async fn an_applied_profile_switch_preserves_kit_admissions() {
    let rig = base_url_rig();
    for (name, url) in [
        ("p1", "https://old-proxy.example"),
        ("p2", "https://new-proxy.example"),
    ] {
        profiles::save_env(
            rig.state_dir(),
            "fake",
            name,
            &ProfileEnv {
                env: BTreeMap::from([(BASE_URL_KEY.to_owned(), url.to_owned())]),
                ..ProfileEnv::default()
            },
        )
        .unwrap();
    }
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"mcp.exa.example\"]\n",
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());
    spec.profiles = BTreeMap::from([("fake".to_owned(), "p1".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("mcp.exa.example", 443).is_ok());
    assert!(policy.check_connect("old-proxy.example", 443).is_ok());

    // No turn is running, so the switch applies before the call returns.
    rig.manager.set_profile(&sid, "fake", "p2").await.unwrap();
    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(
        policy.check_connect("mcp.exa.example", 443).is_ok(),
        "the switch recomputes env admissions only; kit entries stay"
    );
    assert!(policy.check_connect("new-proxy.example", 443).is_ok());
    assert!(policy.check_connect("old-proxy.example", 443).is_err());
}

#[tokio::test]
async fn a_kit_edit_after_create_reaches_only_later_sessions() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[EXIT_OK]), lines(&[EXIT_OK])]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"first.example\"]\n",
    );
    let sid = kitted_session(&rig, "tools").await;
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"second.example\"]\n",
    );

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("first.example", 443).is_ok());
    assert!(
        policy.check_connect("second.example", 443).is_err(),
        "the manifest snapshot fixes the union at create"
    );

    let sid = kitted_session(&rig, "tools").await;
    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("second.example", 443).is_ok());
    assert!(policy.check_connect("first.example", 443).is_err());
}

#[tokio::test]
async fn a_kit_env_base_url_is_not_auto_admitted() {
    let rig = base_url_rig();
    write_kit(
        rig.state_dir(),
        "tools",
        "[env]\nFAKE_BASE_URL = \"https://kit-proxy.example\"\n",
    );
    let sid = kitted_session(&rig, "tools").await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("kit-proxy.example", 443).is_err());
    assert!(policy.check_forward("kit-proxy.example", 80).is_err());
}

#[tokio::test]
async fn a_server_egress_entry_admits_a_host_the_kit_env_alone_would_not() {
    let rig = base_url_rig();
    write_kit(
        rig.state_dir(),
        "tools",
        "[env]\nFAKE_BASE_URL = \"https://kit-proxy.example\"\n\n\
         [[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://kit-proxy.example/mcp\"\n\
         egress = [\"kit-proxy.example\"]\n",
    );
    let sid = kitted_session(&rig, "tools").await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("kit-proxy.example", 443).is_ok());
}

#[tokio::test]
async fn an_invalid_kit_egress_entry_fails_create_naming_the_server() {
    let rig = base_url_rig();
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"exa\"\ntransport = \"http\"\nurl = \"https://mcp.exa.example/mcp\"\n\
         egress = [\"https://mcp.exa.example\"]\n",
    );
    let mut spec = create_spec("do it");
    spec.kit = Some("tools".to_owned());

    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(&err, SessionError::InvalidKit { name, .. } if name == "tools"),
        "got {err:?}"
    );
    let source = err.source().expect("the kit error rides the chain");
    assert!(
        source.to_string().contains("mcp server exa"),
        "got {source}"
    );
}
