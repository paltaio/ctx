//! The antigravity adapter: what it declares to the session layer, the
//! settings it writes per profile kind, the login file it reads, and the
//! end of a turn.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::assert_matches;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use ctx::engine::antigravity::{AntigravityEngine, AntigravitySettings};
use ctx::engine::{AuthStatus, Engine, ExecSpec, InputCap, Profile, ProfileAuth, TurnEnd};
use ctx::image::cache::ANTIGRAVITY_PIN;
use ctx::image::config::EngineSettingsConfig;
use ctx::profiles::ProfileKind;
use ctx::wire::Event;
use serde_json::{Value, json};

#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only the turn spec")]
mod common_turn;

const DATA: &str = ".gemini/antigravity-cli";

const TOKEN_FILES: [&str; 3] = [
    "antigravity-oauth-token",
    "antigravity-oauth-token-unified",
    "antigravity-oauth-token-unified-session",
];

fn profile(dir: &Path) -> Profile {
    fs::create_dir_all(dir.join(DATA)).unwrap();
    Profile {
        name: "work".to_owned(),
        dir: dir.to_owned(),
    }
}

fn token_file(profile: &Profile) -> PathBuf {
    profile.dir.join(DATA).join(TOKEN_FILES[0])
}

#[test]
fn the_adapter_declares_its_limits_and_auth_surface() {
    let engine = AntigravityEngine::new();
    assert_eq!(engine.id().as_str(), "antigravity");
    assert_eq!(engine.min_version(), Some(ANTIGRAVITY_PIN));
    assert_eq!(engine.input_cap(), Some(InputCap::Bytes(188_000)));
    assert!(!engine.extra_in_prompt());
    assert!(!engine.guard_verified());
    assert!(!engine.ask_verified());
    assert!(!engine.reports_cost());
    assert_eq!(engine.required_auth_keys(), ["GEMINI_API_KEY"]);
    assert_eq!(engine.base_url_keys(), ["GOOGLE_GEMINI_BASE_URL"]);
}

#[test]
fn the_exec_env_is_reserved_and_the_auth_keys_are_not() {
    let engine = AntigravityEngine::new();
    let reserved: BTreeSet<String> = engine.reserved_env_keys().into_iter().collect();
    let ExecSpec::Sandbox { env, .. } =
        engine.turn_command(&common_turn::spec("gemini-3.6-flash", None))
    else {
        panic!("turns exec in the sandbox");
    };
    for (key, _) in &env {
        assert!(reserved.contains(key), "{key}");
    }
    for key in [
        "AGY_CLI_DISABLE_AUTO_UPDATE",
        "AGY_CLI_AUTO_COMPACT_OVERRIDE",
        "AGY_ADC_AUTH",
        "AGY_UNIFIED_LOGIN",
        "AGY_CLI_MODEL_API_MAX_RETRIES",
    ] {
        assert!(reserved.contains(key), "{key}");
    }
    for key in ["GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL"] {
        assert!(!reserved.contains(key), "{key}");
    }
}

#[test]
fn only_an_env_profile_selects_the_api_key_provider() {
    let settings = |kind: ProfileKind| -> Value {
        let auth = ProfileAuth {
            kind,
            ..ProfileAuth::default()
        };
        let files = AntigravityEngine::new().session_files(Some("prologue"), None, &auth);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].name, format!("{DATA}/settings.json"));
        serde_json::from_str(&files[0].content).unwrap()
    };
    let shared = json!({
        "sharedServer": "off",
        "showFeedbackSurvey": false,
        "useG1Credits": false,
    });
    assert_eq!(settings(ProfileKind::Oauth), shared);
    let mut keyed = shared;
    keyed["modelProvider"] = json!("gemini");
    assert_eq!(settings(ProfileKind::Env), keyed);
}

#[test]
fn deny_keeps_each_named_tool_once() {
    let settings = AntigravitySettings::from_config(&EngineSettingsConfig {
        deny: Some(
            ["search_web", "browser", "search_web"]
                .map(str::to_owned)
                .to_vec(),
        ),
        ..EngineSettingsConfig::default()
    })
    .unwrap();
    assert_eq!(settings.deny(), ["search_web", "browser"]);
    let engine = AntigravityEngine::new().with_settings(settings.clone());
    assert_eq!(engine.settings(), &settings);
}

#[tokio::test]
async fn auth_status_and_account_come_from_the_token_file() {
    let tmp = tempfile::tempdir().unwrap();
    let profile = profile(tmp.path());
    let engine = AntigravityEngine::new();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
    assert_eq!(engine.account(&profile).await.email, None);

    let past = "2020-01-01T00:00:00.002713121Z";
    let future = "2099-01-01T00:00:00Z";
    for (token, status) in [
        (
            json!({"access_token": "a", "refresh_token": "r", "expiry": future}),
            AuthStatus::Authenticated,
        ),
        // The CLI renews a lapsed token in place.
        (
            json!({"access_token": "a", "refresh_token": "r", "expiry": past}),
            AuthStatus::Authenticated,
        ),
        (
            json!({"access_token": "a", "refresh_token": "", "expiry": past}),
            AuthStatus::Expired,
        ),
        (
            json!({"access_token": "a", "expiry": future}),
            AuthStatus::Authenticated,
        ),
        (
            json!({"access_token": "", "expiry": future}),
            AuthStatus::Unauthenticated,
        ),
        (json!(null), AuthStatus::Unauthenticated),
    ] {
        let login = json!({
            "token": token,
            "auth_method": "consumer",
            "id_token_email": "dev@example.com",
        });
        fs::write(token_file(&profile), login.to_string()).unwrap();
        assert_eq!(
            engine.auth_status(&profile).await.unwrap(),
            status,
            "{login}"
        );
        assert_eq!(
            engine.account(&profile).await.email.as_deref(),
            Some("dev@example.com")
        );
    }

    // A torn file is an error that quotes none of its content.
    fs::write(token_file(&profile), r#"{"token":{"access_token":"secret"#).unwrap();
    let err = engine.auth_status(&profile).await.unwrap_err().to_string();
    assert!(
        err.contains("not valid json") && !err.contains("secret"),
        "{err}"
    );
    assert_eq!(engine.account(&profile).await.email, None);
}

#[tokio::test]
async fn logout_removes_every_token_file_and_nothing_else() {
    let tmp = tempfile::tempdir().unwrap();
    let profile = profile(tmp.path());
    let data = profile.dir.join(DATA);
    for name in TOKEN_FILES.into_iter().chain(["installation_id"]) {
        fs::write(data.join(name), "{}").unwrap();
    }
    let engine = AntigravityEngine::new();
    // The second logout finds nothing to remove.
    for _ in 0..2 {
        engine.logout(&profile).await.unwrap();
        let left: Vec<_> = fs::read_dir(&data)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(left, ["installation_id"]);
    }
}

#[test]
fn a_turn_ends_failed_with_its_input_undelivered() {
    let engine = AntigravityEngine::new();
    let spec = common_turn::spec("gemini-3.6-flash", None);
    let mut parser = engine.turn_parser(&spec);
    assert!(!parser.turn_over());
    let events = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    assert_matches!(&events[..], [Event::Log(log)] if log.level == "error");
    assert!(parser.turn_over());
    assert!(parser.take_stdin().is_empty());

    // A stream that ends before the handshake is no better.
    for parser in [parser, engine.turn_parser(&spec)] {
        let outcome = parser.finish();
        assert_eq!(outcome.end, Some(TurnEnd::Failed));
        assert!(outcome.input_undelivered);
    }
}
