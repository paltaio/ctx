//! The grok adapter seam: turn exec construction, the per-turn prompt
//! file, the `--rules` prologue composition, the session-owned
//! `config.toml`, the declared auth and env vocabulary, the profile
//! auth inspection, the scripted login flow, and stream normalization
//! over captured CLI streams.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::assert_matches;
use std::collections::BTreeMap;
use std::fs;

use ctx::engine::claude::is_uuid;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, ForkPrefix, LoginCtx, LoginInputs, LoginSink,
    NativeEnd, NativeOp, NativeQuestion, ProfileAuth, SteerAdvert, SteerClass, StopCause,
    TurnCarry, TurnEnd, TurnOutcome, TurnParser, TurnSpec,
};
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::sandbox::SandboxDriver;
use ctx::wire::Event;
use ctx_adapters::grok::{GrokAcpParser, GrokEngine, GrokParser, run_login_flow};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/login.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_login;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;
use common_driver::FakeDriver;
use common_login::{LOGIN_WAIT, assert_run_dir_cleaned, login_env, login_rig};
use common_turn::{TurnExec, flag_value, sandbox_exec};

const MODEL: &str = "grok-4.5";

const CONFIG_TOML: &str = "\
disable_web_search = true

[cli]
auto_update = false

[models]
session_summary = \"grok-4.5\"

[features]
remote_fetch = false

[compat.claude]
rules = false
hooks = false
skills = false
agents = false
mcps = false
sessions = false

[compat.cursor]
rules = false
skills = false
mcps = false

[marketplace]
default_skills_installs_purged = true
";

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec(MODEL, engine_session)
}

/// An engine-switch carry owed by a turn.
fn owed_carry() -> TurnCarry {
    TurnCarry {
        text: "=== begin inherited context ===".to_owned(),
        send: "hi".to_owned(),
    }
}

#[test]
fn a_first_turn_builds_the_headless_exec() {
    let TurnExec {
        argv,
        env,
        cwd,
        stdin,
    } = sandbox_exec(GrokEngine::new().turn_command(&spec(None)));

    let expected_head = [
        "/ctx/engine-bin/grok/grok",
        "--prompt-file",
        "/ctx/engine/grok/prompt-a1.txt",
        "--output-format",
        "streaming-json",
        "--always-approve",
        "--verbatim",
        "--disable-web-search",
        "--no-wait-for-background",
        "--cwd",
        "/workspace",
        "-m",
        MODEL,
        "-s",
    ];
    assert_eq!(
        argv[..expected_head.len()],
        expected_head.map(str::to_owned)
    );
    assert_eq!(argv.len(), expected_head.len() + 1);
    let session = flag_value(&argv, "-s").unwrap();
    assert!(
        is_uuid(session),
        "the minted session id is a UUID: {session}"
    );

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin, None, "the prompt rides the turn file, never stdin");

    let expected_env = [
        ("HOME", "/ctx/profile/grok"),
        ("GROK_HOME", "/ctx/profile/grok"),
        ("GROK_SUBAGENTS", "0"),
        ("GROK_WORKFLOWS", "0"),
        ("GROK_GOAL", "0"),
        ("GROK_FEEDBACK_ENABLED", "0"),
        ("GROK_TELEMETRY_ENABLED", "0"),
        ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
        ("GROK_TURN_SUMMARY", "0"),
        ("GROK_MAX_RETRIES", "4"),
        ("TERM", "dumb"),
        ("HTTP_PROXY", "http://127.0.0.1:18080"),
        ("HTTPS_PROXY", "http://127.0.0.1:18080"),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("https_proxy", "http://127.0.0.1:18080"),
        ("no_proxy", "127.0.0.1,localhost"),
    ];
    assert_eq!(
        env,
        expected_env
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .to_vec()
    );
}

#[test]
fn fresh_turns_mint_distinct_session_ids() {
    let engine = GrokEngine::new();
    let first = sandbox_exec(engine.turn_command(&spec(None))).argv;
    let second = sandbox_exec(engine.turn_command(&spec(None))).argv;
    let first = flag_value(&first, "-s").unwrap();
    let second = flag_value(&second, "-s").unwrap();
    assert!(is_uuid(first) && is_uuid(second));
    assert_ne!(first, second, "each fresh session mints its own id");
}

#[test]
fn a_resume_turn_replaces_the_minted_session_with_r() {
    let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    let argv = sandbox_exec(GrokEngine::new().turn_command(&spec(Some(stored)))).argv;
    assert_eq!(flag_value(&argv, "-r"), Some(stored));
    assert!(
        !argv.iter().any(|a| a == "-s"),
        "a resume carries no fresh session id: {argv:?}"
    );
}

#[test]
fn effort_rides_only_when_set() {
    let engine = GrokEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(!argv.iter().any(|a| a == "--effort"));

    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(Some("8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e"))
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(flag_value(&argv, "--effort"), Some("high"));
    let effort_at = argv.iter().position(|a| a == "--effort").unwrap();
    let resume_at = argv.iter().position(|a| a == "-r").unwrap();
    assert!(
        effort_at < resume_at,
        "effort precedes the session argument: {argv:?}"
    );
}

#[test]
fn max_turns_carries_the_remaining_allowance_only_when_capped() {
    let engine = GrokEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(!argv.iter().any(|a| a == "--max-turns"));

    let capped = TurnSpec {
        max_turns: Some(3),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&capped)).argv;
    assert_eq!(flag_value(&argv, "--max-turns"), Some("3"));
    assert_eq!(
        argv[argv.len() - 2..],
        ["--max-turns".to_owned(), "3".to_owned()]
    );
}

#[test]
fn the_rules_flag_composes_prologue_and_extra() {
    let engine = GrokEngine::new();

    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(
        !argv.iter().any(|a| a == "--rules"),
        "no prologue and no extra means no --rules: {argv:?}"
    );

    let alone = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&alone)).argv;
    assert_eq!(flag_value(&argv, "--rules"), Some("harness instructions"));

    // The definition's per-agent extra appends after the session's own
    // text inside the same value, on every exec.
    assert!(!engine.extra_in_prompt());
    let both = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(Some("8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e"))
    };
    let argv = sandbox_exec(engine.turn_command(&both)).argv;
    assert_eq!(
        flag_value(&argv, "--rules"),
        Some("harness instructions\n\nPER-AGENT EXTRA")
    );

    let extra_alone = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&extra_alone)).argv;
    assert_eq!(flag_value(&argv, "--rules"), Some("PER-AGENT EXTRA"));
}

#[test]
fn the_prompt_rides_one_turn_file_byte_exact() {
    let engine = GrokEngine::new();
    let prompt = "multi\nline prompt with --flags \n and trailing whitespace  \n\n";
    let turn = TurnSpec {
        prompt: prompt.to_owned(),
        prologue: Some("harness instructions".to_owned()),
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };

    let files = engine.turn_files(&turn);
    let [file] = files.as_slice() else {
        panic!("expected exactly one turn file, got {files:?}");
    };
    assert_eq!(file.name, "prompt-a1.txt");
    assert_eq!(
        file.content, prompt,
        "the prompt is byte-exact; the extra rides --rules, never the file"
    );

    let TurnExec { argv, stdin, .. } = sandbox_exec(engine.turn_command(&turn));
    assert_eq!(stdin, None);
    assert!(!argv.iter().any(|a| a.contains(prompt)));
    assert_eq!(
        flag_value(&argv, "--prompt-file"),
        Some("/ctx/engine/grok/prompt-a1.txt")
    );
}

#[test]
fn the_turn_file_name_and_the_argv_path_derive_from_the_same_agent() {
    let engine = GrokEngine::new();
    for agent in ["a1", "a7", "a12"] {
        let turn = TurnSpec {
            agent: agent.to_owned(),
            ..spec(None)
        };
        let files = engine.turn_files(&turn);
        assert_eq!(files.len(), 1, "{agent}");
        assert_eq!(files[0].name, format!("prompt-{agent}.txt"));
        let argv = sandbox_exec(engine.turn_command(&turn)).argv;
        assert_eq!(
            flag_value(&argv, "--prompt-file"),
            Some(format!("/ctx/engine/grok/{}", files[0].name).as_str()),
            "the declared name and the argv path agree for {agent}"
        );
    }
}

#[test]
fn session_files_author_the_same_config_for_both_kinds() {
    let engine = GrokEngine::new();
    let kit = ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest::default(),
    };
    let env_auth = ProfileAuth {
        kind: ProfileKind::Env,
        env: BTreeMap::from([("XAI_API_KEY".to_owned(), "xai-value".to_owned())]),
    };
    let oauth = ProfileAuth {
        kind: ProfileKind::Oauth,
        env: BTreeMap::new(),
    };
    for auth in [&oauth, &env_auth] {
        let files = engine.session_files(Some("harness instructions"), Some(&kit), auth);
        let [config] = files.as_slice() else {
            panic!("expected only config.toml, got {files:?}");
        };
        assert_eq!(config.name, "config.toml");
        assert_eq!(config.content, CONFIG_TOML);
    }
}

#[test]
fn the_adapter_declares_its_env_key_vocabulary() {
    let engine = GrokEngine::new();

    let mut reserved = engine.reserved_env_keys();
    reserved.sort();
    let mut expected = [
        "HOME",
        "GROK_HOME",
        "GROK_SUBAGENTS",
        "GROK_WORKFLOWS",
        "GROK_GOAL",
        "GROK_FEEDBACK_ENABLED",
        "GROK_TELEMETRY_ENABLED",
        "GROK_TELEMETRY_TRACE_UPLOAD",
        "GROK_TURN_SUMMARY",
        "GROK_MAX_RETRIES",
        "TERM",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "https_proxy",
        "no_proxy",
        "GROK_AUTH",
        "GROK_AUTH_PATH",
        "GROK_AUTH_EARLY_INVALIDATION_SECS",
        "GROK_CONFIG",
        "GROK_CONFIG_PATH",
        "GROK_SANDBOX",
        "GROK_SANDBOX_MODE",
        "GROK_CLI_CHAT_PROXY_BASE_URL",
        "GROK_MODELS_BASE_URL",
        "GROK_MODELS_LIST_URL",
        "GROK_TITLE_REFRESH",
        "GROK_LOG_FILE",
        "GROK_EXIT_TIMEOUT_SECS",
        "GROK_HEADLESS_RETRY_DEADLINE_SECS",
        "GROK_PROMPT_ACK_TIMEOUT_SECS",
        "GROK_AGENT_HOST_BACKEND",
        "GROK_SHARED_DAEMON",
        "GROK_TEST_PROMPT_BLACKHOLE",
        "RUST_LOG",
    ]
    .map(str::to_owned)
    .to_vec();
    expected.sort();
    assert_eq!(reserved, expected);
    assert!(
        !reserved.iter().any(|key| key == "XAI_API_KEY"),
        "the auth key env-kind profiles exist to set must stay unreserved"
    );

    assert_eq!(engine.required_auth_keys(), ["XAI_API_KEY"]);
    assert_eq!(engine.base_url_keys(), ["GROK_XAI_API_BASE_URL"]);
    assert_eq!(
        engine.provider_domains(),
        ["cli-chat-proxy.grok.com", "api.x.ai", "auth.x.ai"]
    );
}

#[test]
fn profiles_support_both_kinds_by_declaration() {
    assert_eq!(
        GrokEngine::new().supported_profile_kinds(),
        [ProfileKind::Oauth, ProfileKind::Env]
    );
}

#[test]
fn the_window_is_the_static_catalog_figure_for_every_model() {
    let engine = GrokEngine::new();
    assert_eq!(engine.context_window(MODEL), Some(500_000));
    assert_eq!(engine.context_window("grok-4.6"), Some(500_000));
    assert!(!engine.runtime_window());
    assert_eq!(engine.input_cap(), None);
    assert_eq!(engine.shell_ceiling_s(120), None);
}

#[test]
fn the_adapter_declares_cost_reporting() {
    assert!(GrokEngine::new().reports_cost());
}

#[test]
fn the_steer_advert_branches_on_the_effective_watched_predicate() {
    let engine = GrokEngine::new();
    let injected = SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    };
    assert_eq!(engine.steer_advert(), injected);
    assert_eq!(engine.turn_steer(&watched_spec(None)), injected);
    // Exec turns and both demotions keep the no-channel advert, so
    // their steers degrade to the send queue.
    assert_eq!(engine.turn_steer(&spec(None)), SteerAdvert::default());
    let carry = TurnSpec {
        carry: Some(owed_carry()),
        ..watched_spec(None)
    };
    assert_eq!(engine.turn_steer(&carry), SteerAdvert::default());
    let oversize = TurnSpec {
        prompt: "p".repeat(96 * 1024 + 1),
        ..watched_spec(None)
    };
    assert_eq!(engine.turn_steer(&oversize), SteerAdvert::default());
}

#[test]
fn the_adapter_declares_no_tool_surface_and_no_kit_skills_dir() {
    let engine = GrokEngine::new();
    assert!(engine.tool_surface().is_none());
    assert_eq!(engine.kit_skills_dir("tools"), None);
}

#[test]
fn native_forks_are_unsupported() {
    let engine = GrokEngine::new();
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(engine.fork_transcript(dir.path(), "abc"), None);
    let prefix = ForkPrefix {
        native_id: "abc".to_owned(),
        path: Path::new("abc.jsonl").to_path_buf(),
        bytes: b"{}\n".to_vec(),
    };
    let Err(EngineError::Unsupported { op }) = engine.plant_fork(&prefix, dir.path()) else {
        panic!("expected unsupported fork planting");
    };
    assert_eq!(op, "fork planting");
}

fn profile_in(dir: &Path) -> ctx::engine::Profile {
    ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.to_owned(),
    }
}

#[tokio::test]
async fn management_surfaces_report_unsupported() {
    let engine = GrokEngine::new();
    assert_eq!(engine.id().as_str(), "grok");
    let dir = tempfile::tempdir().unwrap();
    let profile = profile_in(dir.path());

    let Err(EngineError::Unsupported { op }) = engine.models(&profile).await else {
        panic!("expected unsupported models");
    };
    assert_eq!(op, "models");
    let Err(EngineError::Unsupported { op }) = engine.usage(&profile).await else {
        panic!("expected unsupported usage");
    };
    assert_eq!(op, "usage");
}

#[tokio::test]
async fn health_reports_unsupported() {
    struct NoSandbox;

    #[async_trait::async_trait]
    impl ctx::engine::Sandbox for NoSandbox {
        async fn exec(
            &self,
            _spec: &ctx::engine::ExecSpec,
        ) -> Result<Box<dyn ctx::sandbox::ExecHandle>, ctx::sandbox::SandboxError> {
            unreachable!("health is refused before any exec")
        }
    }

    let Err(EngineError::Unsupported { op }) = GrokEngine::new().health(&NoSandbox).await else {
        panic!("health is not routed yet");
    };
    assert_eq!(op, "health");
}

/// An `auth.json` under the captured single-scope shape, with obviously
/// fake placeholder values.
fn scope_file(expires_at: &str, refresh_token: Option<&str>) -> String {
    let mut entry = serde_json::json!({
        "key": "placeholder-access-token",
        "expires_at": expires_at,
        "email": "dev@example.com",
        "user_id": "placeholder-user",
        "team_id": "placeholder-team",
        "create_time": "2026-01-01T00:00:00.000000000Z",
    });
    if let Some(refresh) = refresh_token {
        entry["refresh_token"] = serde_json::json!(refresh);
    }
    serde_json::json!({ "https://auth.x.ai::placeholder-client-id": entry }).to_string()
}

#[tokio::test]
async fn auth_status_folds_the_scope_entry_through_oauth_status() {
    let dir = tempfile::tempdir().unwrap();
    let engine = GrokEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    // No auth file yet.
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );

    // A live token with a refresh token.
    fs::write(
        &path,
        scope_file(
            "2099-01-01T00:00:00.123456789Z",
            Some("placeholder-refresh"),
        ),
    )
    .unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // A lapsed token with a refresh token is still usable: the engine
    // renews it in place on next use, so this is not a re-login.
    fs::write(
        &path,
        scope_file(
            "2020-01-01T00:00:00.000000001Z",
            Some("placeholder-refresh"),
        ),
    )
    .unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // A lapsed token with no refresh token needs a fresh login.
    fs::write(&path, scope_file("2020-01-01T00:00:00.000000001Z", None)).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // An empty refresh token is not a usable refresh token.
    fs::write(
        &path,
        scope_file("2020-01-01T00:00:00.000000001Z", Some("")),
    )
    .unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // The scope key's client id is opaque: an unrecognized key still
    // reads as the file's single entry.
    let opaque = serde_json::json!({ "opaque-scope-key": {
        "key": "placeholder",
        "expires_at": "2020-01-01T00:00:00.000000001Z",
    }});
    fs::write(&path, opaque.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // An unreadable expiry is not a lapse signal.
    let undated = serde_json::json!({ "https://auth.x.ai::placeholder-client-id": {
        "key": "placeholder",
        "expires_at": "not a date",
    }});
    fs::write(&path, undated.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // A file with no scope entry carries no credentials.
    fs::write(&path, "{}").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
}

#[tokio::test]
async fn a_malformed_auth_file_errors_without_quoting_content() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("auth.json");
    fs::write(
        &path,
        r#"{"https://auth.x.ai::placeholder": {"key": "do-not-leak""#,
    )
    .unwrap();

    let err = GrokEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let rendered = err.to_string();
    assert!(
        !rendered.contains("do-not-leak"),
        "file content leaked: {rendered}"
    );
    assert!(
        rendered.contains(path.to_str().unwrap()),
        "the error names the path: {rendered}"
    );
}

#[tokio::test]
async fn account_reads_only_the_email_from_the_scope_entry() {
    let dir = tempfile::tempdir().unwrap();
    let engine = GrokEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    // No auth file yet: identity unknown.
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // The full entry names only the email: `user_id`, `team_id`, and
    // `create_time` map to no field.
    fs::write(
        &path,
        scope_file(
            "2099-01-01T00:00:00.123456789Z",
            Some("placeholder-refresh"),
        ),
    )
    .unwrap();
    assert_eq!(
        engine.account(&profile).await,
        AccountInfo {
            email: Some("dev@example.com".into()),
            ..AccountInfo::default()
        }
    );

    // An empty email is no email.
    let empty = serde_json::json!({ "https://auth.x.ai::placeholder-client-id": {
        "key": "placeholder",
        "email": "",
    }});
    fs::write(&path, empty.to_string()).unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // Unparseable auth json degrades to unknown, never an error.
    fs::write(&path, "{not json").unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
}

#[tokio::test]
async fn logout_removes_the_credentials_and_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    let engine = GrokEngine::new();
    let profile = profile_in(dir.path());
    let auth = dir.path().join("auth.json");
    let lock = dir.path().join("auth.json.lock");
    let commit_lock = dir.path().join("auth.json.commit.lock");
    fs::write(
        &auth,
        scope_file(
            "2099-01-01T00:00:00.123456789Z",
            Some("placeholder-refresh"),
        ),
    )
    .unwrap();
    fs::write(&lock, "12345:1700000000").unwrap();
    fs::write(&commit_lock, "12345:1700000000").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    engine.logout(&profile).await.unwrap();
    assert!(!auth.exists(), "the auth file survived logout");
    assert!(!lock.exists(), "the lock file survived logout");
    assert!(!commit_lock.exists(), "the commit lock survived logout");
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );

    // Logging out the logged-out profile stays ok.
    engine.logout(&profile).await.unwrap();

    // Locks without credentials are still removed.
    fs::write(&lock, "12345:1700000000").unwrap();
    fs::write(&commit_lock, "12345:1700000000").unwrap();
    engine.logout(&profile).await.unwrap();
    assert!(!lock.exists(), "the lone lock survived logout");
    assert!(
        !commit_lock.exists(),
        "the lone commit lock survived logout"
    );
}

/// A scripted `login --device-auth`: the captured startup burst - the
/// indented verification URL, the confirm line with the code indented
/// on its own line, and the dim-SGR caution line - then a silent poll
/// window for the operator, then a nonzero exit, so only the artifact
/// can settle the flow.
const DEVICE_SCRIPT_SETTLE: &str = "Sign in to Grok\n\
    \x20 https://accounts.x.ai/oauth2/device?user_code=WXYZ-1234\n\
    Confirm this code in your browser:\n\
    \x20 WXYZ-1234\n\
    \u{1b}[2mThis code expires shortly.\u{1b}[0m\n\
    #sleep 2000\n\
    #exit 1\n";

/// A scripted `login --device-auth` that exits clean without ever
/// writing the credential.
const DEVICE_SCRIPT_NO_ARTIFACT: &str = "Sign in to Grok\n\
    \x20 https://accounts.x.ai/oauth2/device?user_code=WXYZ-1234\n\
    Confirm this code in your browser:\n\
    \x20 WXYZ-1234\n\
    \u{1b}[2mThis code expires shortly.\u{1b}[0m\n\
    #exit 0\n";

/// A scripted `login --device-auth` that polls forever.
const DEVICE_SCRIPT_POLLING: &str = "Sign in to Grok\n\
    \x20 https://accounts.x.ai/oauth2/device?user_code=WXYZ-1234\n\
    Confirm this code in your browser:\n\
    \x20 WXYZ-1234\n\
    #sleep 600000\n\
    #exit 0\n";

#[tokio::test]
async fn a_device_auth_flow_prompts_url_and_code_and_settles_on_the_artifact() {
    let mut rig = login_rig(DEVICE_SCRIPT_SETTLE);

    let flow = run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &rig.cancel,
    );
    let feeder = async {
        let prompt = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        assert_eq!(
            prompt.url.as_deref(),
            Some("https://accounts.x.ai/oauth2/device?user_code=WXYZ-1234"),
            "the URL is parsed out of the indented line"
        );
        assert_eq!(prompt.user_code.as_deref(), Some("WXYZ-1234"));
        assert!(!prompt.instructions.is_empty());
        // The operator approves in the browser and the CLI's poll lands
        // the credential; the scripted stand-in cannot write into the
        // profile itself, so the file appears here mid-flow.
        fs::write(
            rig.profile.join("auth.json"),
            scope_file("2099-01-01T00:00:00Z", Some("placeholder-refresh")),
        )
        .unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    let argvs = rig.driver.exec_argvs("sb1");
    assert_eq!(
        argvs,
        vec![
            ["/ctx/engine-bin/grok/grok", "login", "--device-auth"]
                .map(str::to_owned)
                .to_vec()
        ]
    );
    let spec = rig.driver.created.lock().unwrap()[0].clone();
    assert_eq!(
        spec.state_dir_digest, rig.env.state_dir_digest,
        "the disposable login sandbox carries the deployment digest"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn an_exit_without_the_artifact_fails_with_the_output_as_detail() {
    let mut rig = login_rig(DEVICE_SCRIPT_NO_ARTIFACT);

    let flow = run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 0"), "detail: {message}");
    assert!(
        message.contains("This code expires shortly."),
        "the detail carries the last stripped output line: {message}"
    );
    assert!(!message.contains('\u{1b}'), "ANSI leaked: {message}");
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_cancelled_device_auth_flow_destroys_its_sandbox() {
    let mut rig = login_rig(DEVICE_SCRIPT_POLLING);

    let flow = run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        rig.cancel.cancel();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a cancelled login, got {result:?}");
    };
    assert!(message.contains("cancelled"), "detail: {message}");
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

/// The running flow's proxy socket, found through its one run dir
/// under `login/`.
fn login_proxy_socket(state: &Path) -> PathBuf {
    let mut dirs = fs::read_dir(state.join("login")).unwrap();
    let run_dir = dirs.next().expect("one login run dir").unwrap().path();
    assert!(dirs.next().is_none(), "one flow, one run dir");
    run_dir.join("proxy.sock")
}

/// One CONNECT through the login proxy socket, returning the whole
/// response; a refusal closes the connection after the head.
async fn connect_response(socket: &Path, authority: &str) -> String {
    let mut conn = UnixStream::connect(socket).await.unwrap();
    conn.write_all(
        format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
    .await
    .unwrap();
    let mut response = Vec::new();
    conn.read_to_end(&mut response).await.unwrap();
    String::from_utf8_lossy(&response).into_owned()
}

#[tokio::test]
async fn the_login_sandbox_egress_admits_the_auth_domain_alone() {
    let mut rig = login_rig(DEVICE_SCRIPT_POLLING);

    let flow = run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        let socket = login_proxy_socket(rig.state.path());
        // auth.x.ai is on the allowlist: a CONNECT off 443 is refused
        // by port, never by domain, and no dial ever leaves the test.
        let response = timeout(LOGIN_WAIT, connect_response(&socket, "auth.x.ai:8443"))
            .await
            .expect("a response in time");
        assert!(response.starts_with("HTTP/1.1 403"), "{response}");
        assert!(
            response.contains("port 8443 on auth.x.ai is not in the egress allowlist"),
            "{response}"
        );
        // The provider domains stay out of the login allowlist.
        for host in ["cli-chat-proxy.grok.com", "api.x.ai"] {
            let response = timeout(
                LOGIN_WAIT,
                connect_response(&socket, &format!("{host}:443")),
            )
            .await
            .expect("a response in time");
            assert!(response.starts_with("HTTP/1.1 403"), "{host}: {response}");
            assert!(
                response.contains(&format!("domain {host} is not in the egress allowlist")),
                "{host}: {response}"
            );
        }
        rig.cancel.cancel();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    result.expect_err("a cancelled login does not succeed");
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn login_rejects_unknown_methods_and_stays_unsupported_unarmed() {
    let dir = tempfile::tempdir().unwrap();
    let profile = profile_in(dir.path());

    // No login wiring: even the supported method is unsupported.
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = GrokEngine::new()
        .login(LoginCtx {
            profile: &profile,
            method: "device-auth",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login");
    };
    assert_eq!(op, "login");

    // Armed wiring still rejects a method grok does not offer.
    let driver = Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>;
    let engine = GrokEngine::new().with_login(login_env(driver, dir.path()));
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = engine
        .login(LoginCtx {
            profile: &profile,
            method: "api-key",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login method");
    };
    assert_eq!(op, "login method api-key");
}

fn parse_fixture(name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(Box::new(GrokParser::default()), "grok", name)
}

/// Parses a captured resume stream with the engine session the spec
/// carries, the id `end.sessionId` is cross-checked against.
fn parse_fixture_resuming(session: &str, name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(
        Box::new(GrokParser::new(Some(session.to_owned()))),
        "grok",
        name,
    )
}

/// Feeds a captured stream through a fresh parser and returns its
/// occupancy snapshot, read before `finish` consumes the parser.
fn fixture_occupancy(name: &str) -> Option<u64> {
    let mut parser = GrokParser::default();
    for line in std::fs::read_to_string(common_turn::fixture_path("grok", name))
        .unwrap()
        .lines()
    {
        let _ = parser.feed_line(line);
    }
    parser.occupancy()
}

/// The usage fold as `(input_tokens, output_tokens)`.
fn folded(outcome: &TurnOutcome) -> (u64, u64) {
    let usage = outcome.usage.as_ref().unwrap();
    (usage.input_tokens, usage.output_tokens)
}

/// The input tokens and their cached part.
fn input_side(outcome: &TurnOutcome) -> (u64, Option<u64>) {
    let usage = outcome.usage.as_ref().unwrap();
    (usage.input_tokens, usage.cached_input_tokens)
}

#[test]
fn an_exec_turn_reports_its_cached_input() {
    for (name, expected) in [
        ("basic-turn.jsonl", (8990, Some(128))),
        ("multi-tool-turn.jsonl", (44_601, Some(33_664))),
        ("basic-turn-apikey.jsonl", (9278, Some(0))),
    ] {
        assert_eq!(input_side(&parse_fixture(name).1), expected, "{name}");
    }

    let mut parser = GrokParser::default();
    parser.feed_line(
        r#"{"type":"end","stopReason":"end_turn","sessionId":"a1b2","usage":{"input_tokens":10,"output_tokens":2}}"#,
    );
    assert_eq!(input_side(&Box::new(parser).finish()), (10, None));
}

#[test]
fn an_acp_turn_reports_its_cached_input() {
    for (name, expected) in [
        ("basic-turn.jsonl", (9188, Some(128))),
        ("file-write-turn.jsonl", (22_685, Some(256))),
        ("basic-turn-apikey.jsonl", (9476, Some(0))),
    ] {
        let run = drive_capture(&watched_spec(None), name, &[(10, 4)], false);
        assert_eq!(input_side(&run.outcome), expected, "{name}");
    }

    let mut parser = started_acp_drive();
    parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":10,"outputTokens":2}}}}"#,
    );
    assert_eq!(input_side(&Box::new(parser).finish()), (10, None));
}

#[test]
fn the_turn_parser_starts_from_the_spec_session() {
    let engine = GrokEngine::new();
    let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    assert_eq!(
        engine.turn_parser(&spec(Some(stored))).engine_session(),
        Some(stored.to_owned()),
        "a resume parser knows the id before any stream line"
    );
    assert_eq!(
        engine.turn_parser(&spec(None)).engine_session(),
        None,
        "a fresh turn's id arrives only on the end line"
    );
}

#[test]
fn a_basic_turn_concatenates_deltas_and_settles_from_end() {
    let (events, outcome) = parse_fixture("basic-turn.jsonl");

    let [
        Event::Log(first),
        Event::Log(second),
        Event::AgentReasoning(reasoning),
        Event::AgentText(chunk),
        Event::AgentText(whole),
        Event::Log(third),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    for log in [first, second, third] {
        assert_eq!(log.level, "info");
        assert_eq!(log.message, "grok available_commands: 23 tools, 6 commands");
    }
    assert_eq!(
        reasoning.summary,
        "The user wants me to reply with exactly the word \"ok\" and nothing else. No tools.",
        "thought chunks concatenate into one whole summary"
    );
    assert_eq!((chunk.text.as_str(), chunk.r#final), ("ok", Some(false)));
    assert_eq!(
        (whole.text.as_str(), whole.r#final),
        ("ok", Some(true)),
        "the run-ending line flushes the authoritative concatenation"
    );

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("df5ee4b1-d49b-4813-a6fc-8a24c6eb0003")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("ok"));
    assert!(!outcome.lost_session);
    // input 8862 + cache_read 128 + cache_creation 0; output 21 alone,
    // reasoning_tokens 20 being a subset and never an addend.
    assert_eq!(folded(&outcome), (8990, 21));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.006_082_056).abs() < 1e-12, "{cost}");
}

#[test]
fn a_resume_parser_cross_checks_the_end_session_id() {
    let (_, outcome) =
        parse_fixture_resuming("df5ee4b1-d49b-4813-a6fc-8a24c6eb0003", "basic-turn.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("df5ee4b1-d49b-4813-a6fc-8a24c6eb0003")
    );
}

#[test]
fn a_mismatched_end_is_foreign_and_never_adopted() {
    let known = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    let (events, outcome) = parse_fixture_resuming(known, "basic-turn.jsonl");
    let Some(Event::Log(log)) = events.last() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.starts_with("foreign-session engine output:"),
        "{}",
        log.message
    );
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some(known),
        "the known id stands; the foreign one is never adopted"
    );
    assert_eq!(outcome.end, None, "a foreign end classifies nothing");
    assert_eq!(outcome.usage, None, "a foreign end settles nothing");
}

#[test]
fn a_thinking_turn_maps_thought_to_one_reasoning_summary() {
    let (events, outcome) = parse_fixture("thinking-turn.jsonl");

    let reasoning: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentReasoning(r) => Some(r),
            _ => None,
        })
        .collect();
    let [summary] = reasoning.as_slice() else {
        panic!("one whole summary per thought run: {events:?}");
    };
    assert_eq!(
        summary.summary,
        "The user wants me to calculate 17*23, think it through, and reply with just \
         the number. No tools.\n"
    );

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("391"));
    // reasoning_tokens 57 stays inside output_tokens 58.
    assert_eq!(folded(&outcome), (11_043, 58));
    assert_eq!(
        fixture_occupancy("thinking-turn.jsonl"),
        Some(11_043),
        "occupancy is input + cache_read of the usage line"
    );
}

#[test]
fn a_bash_turn_pairs_the_tool_call_with_its_terminal_update() {
    let (events, outcome) = parse_fixture("bash-turn.jsonl");

    let started: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t),
            _ => None,
        })
        .collect();
    let finished: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(t) => Some(t),
            _ => None,
        })
        .collect();
    let ([started], [finished]) = (started.as_slice(), finished.as_slice()) else {
        panic!("one pair; intermediate updates put nothing typed: {events:?}");
    };
    assert_eq!(started.tool, "bash", "run_terminal_command normalizes");
    assert_eq!(
        started.call_id,
        "call-c5983426-dac0-4a05-99b4-c5f5430d082f-0"
    );
    assert_eq!(started.args["command"], "echo ctx-probe-42");
    assert_eq!(
        started.args["description"],
        "Run exact ctx-probe echo command"
    );
    assert_eq!(finished.call_id, started.call_id);
    assert!(finished.ok);
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["content"][0]["content"]["text"], "ctx-probe-42\n");
    assert_eq!(
        result["raw_output"]["output_for_prompt"],
        "exit: 0\nctx-probe-42\n"
    );
    assert_eq!(result["output"], "ctx-probe-42\n");
    assert_eq!(result["exit_code"], 0);

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("done"));
    // end.usage sums the two per-response usage lines: 22023 + 128 + 0.
    assert_eq!(folded(&outcome), (22_151, 70));
    assert_eq!(
        fixture_occupancy("bash-turn.jsonl"),
        Some(11_111),
        "the latest usage line wins: 10983 + 128"
    );
}

#[test]
fn a_nonzero_bash_exit_finishes_the_call_not_ok() {
    let mut parser = GrokParser::default();
    let line = r#"{"type":"tool_call_update","toolCallId":"call-exit1","status":"completed","content":[{"type":"content","content":{"type":"text","text":""}}],"rawOutput":{"type":"Bash","output":[],"output_for_prompt":"exit: 1\n","exit_code":1,"command":"false","truncated":false,"signal":null,"timed_out":false},"locations":[]}"#;
    let events = parser.feed_line(line);
    let [Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(!finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["exit_code"], 1);
}

#[test]
fn a_file_write_carries_the_lock_observer_path() {
    let (events, outcome) = parse_fixture("file-write-turn.jsonl");

    let Some(Event::ToolStarted(started)) =
        events.iter().find(|e| matches!(e, Event::ToolStarted(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "write", "write stays write");
    assert_eq!(started.args["file_path"], "/workspace/probe.txt");
    assert_eq!(started.args["content"], "hello-ctx\n");
    let Some(Event::ToolFinished(finished)) =
        events.iter().find(|e| matches!(e, Event::ToolFinished(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(finished.ok);
    let result = finished.result.as_ref().unwrap();
    assert!(
        result.get("output").is_none() && result.get("exit_code").is_none(),
        "only a terminal command maps output and exit code: {result}"
    );

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (22_177, 56));
    assert_eq!(
        fixture_occupancy("file-write-turn.jsonl"),
        Some(11_124),
        "the second usage line's input 116 + cache_read 11008"
    );
}

#[test]
fn a_file_edit_carries_the_lock_observer_path() {
    let (events, outcome) = parse_fixture("file-edit-turn.jsonl");

    let Some(Event::ToolStarted(started)) =
        events.iter().find(|e| matches!(e, Event::ToolStarted(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "edit", "search_replace normalizes");
    assert_eq!(started.args["file_path"], "/workspace/probe.txt");
    assert_eq!(started.args["old_string"], "hello-ctx");
    assert_eq!(started.args["new_string"], "goodbye-ctx");

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (22_179, 85));
}

#[test]
fn a_multi_tool_turn_pairs_each_call_and_tracks_occupancy() {
    let (events, outcome) = parse_fixture("multi-tool-turn.jsonl");

    let pairs: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(("started", t.call_id.as_str(), t.tool.as_str())),
            Event::ToolFinished(t) => Some(("finished", t.call_id.as_str(), "")),
            _ => None,
        })
        .collect();
    assert_eq!(
        pairs,
        [
            (
                "started",
                "call-eaf3e4ad-5faf-4d0b-9bad-d8baa0640978-0",
                "bash"
            ),
            (
                "finished",
                "call-eaf3e4ad-5faf-4d0b-9bad-d8baa0640978-0",
                ""
            ),
            (
                "started",
                "call-e7a4070f-d8eb-4f89-bf0d-a06a5836a799-1",
                "write"
            ),
            (
                "finished",
                "call-e7a4070f-d8eb-4f89-bf0d-a06a5836a799-1",
                ""
            ),
            (
                "started",
                "call-d9cd8961-a2f4-4aa4-a2db-3209d4d673c9-2",
                "bash"
            ),
            (
                "finished",
                "call-d9cd8961-a2f4-4aa4-a2db-3209d4d673c9-2",
                ""
            ),
        ],
        "three pairs in stream order, each closed by its terminal update"
    );

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    // end.usage sums four responses: 10937 + 33664 + 0 input-side.
    assert_eq!(folded(&outcome), (44_601, 140));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.011_156_488).abs() < 1e-12, "{cost}");
}

#[test]
fn occupancy_reports_the_latest_usage_line() {
    let mut parser = GrokParser::default();
    let mut snapshots = Vec::new();
    for line in std::fs::read_to_string(common_turn::fixture_path("grok", "multi-tool-turn.jsonl"))
        .unwrap()
        .lines()
    {
        let _ = parser.feed_line(line);
        if snapshots.last() != Some(&parser.occupancy()) {
            snapshots.push(parser.occupancy());
        }
    }
    assert_eq!(
        snapshots,
        [None, Some(11_057), Some(11_130), Some(11_186), Some(11_228)],
        "input + cache_read per usage line, latest wins"
    );
}

#[test]
fn resume_turns_keep_the_session_and_advance_occupancy() {
    const SESSION: &str = "41271164-5ac9-48ea-88a3-31d8f24a884d";
    let turns = [
        ("resume-turn-1.jsonl", "saved", 11_039),
        ("resume-turn-2.jsonl", "heliotrope-9", 11_108),
        ("resume-turn-3-new-container.jsonl", "heliotrope-9", 11_168),
    ];
    for (name, text, occupancy) in turns {
        let (_, outcome) = parse_fixture_resuming(SESSION, name);
        assert_eq!(outcome.engine_session.as_deref(), Some(SESSION), "{name}");
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{name}");
        assert_eq!(outcome.final_text.as_deref(), Some(text), "{name}");
        assert!(outcome.usage.unwrap().cost_usd.is_some(), "{name}");
        assert_eq!(fixture_occupancy(name), Some(occupancy), "{name}");
    }
}

#[test]
fn the_apikey_twins_settle_cost_like_the_oauth_captures() {
    let (_, outcome) = parse_fixture("basic-turn-apikey.jsonl");
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("d03fd187-880e-44c1-aad1-8e7a6856dcd9")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (9278, 21));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.018_682).abs() < 1e-12, "{cost}");

    let (_, outcome) = parse_fixture_resuming(
        "da9c155b-56fe-43c4-b500-f3fa6cf4816a",
        "resume-turn-apikey.jsonl",
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (9350, 38));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.003_260_8).abs() < 1e-12, "{cost}");
    assert_eq!(fixture_occupancy("resume-turn-apikey.jsonl"), Some(9350));
}

#[test]
fn an_ask_user_turn_completes_with_the_engine_answering_itself() {
    let (events, outcome) = parse_fixture("ask-user-turn.jsonl");

    let Some(Event::ToolStarted(started)) =
        events.iter().find(|e| matches!(e, Event::ToolStarted(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(
        started.tool, "ask_user_question",
        "unmapped names ride verbatim"
    );
    let Some(Event::ToolFinished(finished)) =
        events.iter().find(|e| matches!(e, Event::ToolFinished(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(
        finished.ok,
        "the synthetic no-operator reply completes, never cancels"
    );
    assert_eq!(
        finished.result.as_ref().unwrap()["content"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .split('.')
            .next(),
        Some("No user is available to answer questions in this non-interactive session")
    );

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (22_274, 307));
    let final_text = outcome.final_text.unwrap();
    assert!(
        final_text.contains("tell me your preferred color"),
        "the last text run is the final message: {final_text}"
    );
}

#[test]
fn the_permission_denial_completes_with_the_failed_tool_event() {
    let (events, outcome) = parse_fixture("permission-denied-turn.jsonl");

    let Some(Event::ToolFinished(finished)) =
        events.iter().find(|e| matches!(e, Event::ToolFinished(_)))
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(!finished.ok);
    assert_eq!(
        finished.error.as_deref(),
        Some("User cancelled the execution for tool `run_terminal_command`")
    );
    assert_eq!(finished.result, None);

    assert_eq!(
        outcome.end,
        Some(TurnEnd::Completed),
        "the engine ended the turn by its own decision; the denial rides the tool event"
    );
    assert!(
        !events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("stopReason")
        )),
        "a discriminated cancelled degrades nothing: {events:?}"
    );
    assert_eq!(outcome.final_text, None);
    assert_eq!(folded(&outcome), (11_038, 51));
}

#[test]
fn stop_cause_classification_exec_and_acp() {
    use TurnEnd::{Completed, Failed, Interrupted};
    use serde_json::json;

    let denial = r#"{"type":"tool_call_update","toolCallId":"c","status":"failed","content":[{"type":"content","content":{"type":"text","text":"User cancelled the execution"}}]}"#;
    let marker = r#"{"type":"max_turns_reached"}"#;
    let text = r#"{"type":"text","data":"done"}"#;
    let tool = r#"{"type":"tool_call","toolCallId":"c","toolName":"read_file"}"#;
    for (first, reason, end, cause) in [
        (Some(denial), "cancelled", Completed, StopCause::Completed),
        (Some(marker), "cancelled", Failed, StopCause::MaxTurns),
        (None, "cancelled", Interrupted, StopCause::Interrupted),
        (None, "max_turn_requests", Failed, StopCause::MaxTurns),
        (Some(text), "end_turn", Completed, StopCause::Completed),
        (Some(tool), "end_turn", Completed, StopCause::Completed),
        (None, "end_turn", Failed, StopCause::EmptyReply),
        (Some(text), "max_tokens", Failed, StopCause::OutputLimit),
        (None, "refusal", Failed, StopCause::Refusal),
        (None, "other", Failed, StopCause::Unknown),
    ] {
        let mut parser = GrokParser::default();
        if let Some(line) = first {
            parser.feed_line(line);
        }
        parser.feed_line(
            &json!({"type":"end","stopReason":reason,"usage":{"output_tokens":2}}).to_string(),
        );
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(end), Some(cause)),
            "{reason}"
        );
    }
    let text = text_chunk_line("done");
    let tool = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call","toolCallId":"c","title":"read_file"}}}"#;
    for (first, reason, category, end, cause) in [
        (
            None,
            "cancelled",
            Some("MidTurnAbort"),
            Interrupted,
            StopCause::Interrupted,
        ),
        (
            None,
            "cancelled",
            Some("PermissionRejected"),
            Completed,
            StopCause::Completed,
        ),
        (None, "cancelled", None, Failed, StopCause::Unknown),
        (None, "cancelled", Some("other"), Failed, StopCause::Unknown),
        (
            Some(text.as_str()),
            "end_turn",
            None,
            Completed,
            StopCause::Completed,
        ),
        (
            Some(tool),
            "end_turn",
            None,
            Completed,
            StopCause::Completed,
        ),
        (None, "end_turn", None, Failed, StopCause::EmptyReply),
        (
            Some(text.as_str()),
            "max_tokens",
            None,
            Failed,
            StopCause::OutputLimit,
        ),
        (None, "refusal", None, Failed, StopCause::Refusal),
        (None, "max_turn_requests", None, Failed, StopCause::MaxTurns),
        (None, "other", None, Failed, StopCause::Unknown),
    ] {
        let mut parser = started_acp_drive();
        if let Some(line) = first {
            parser.feed_line(line);
        }
        let result = json!({"stopReason":reason,"_meta":{"cancellationCategory":category,"usage":{"outputTokens":2}}});
        parser.feed_line(&json!({"jsonrpc":"2.0","id":4,"result":result}).to_string());
        assert!(parser.turn_over());
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(end), Some(cause)),
            "{reason} {category:?}"
        );
        assert_eq!(out.usage.unwrap().output_tokens, 2);
    }
}

#[test]
fn a_max_turns_stop_fails_through_the_bare_marker() {
    let (events, outcome) = parse_fixture("max-turns.jsonl");

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.stop_cause, Some(StopCause::MaxTurns));
    assert!(
        !events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("stopReason")
        )),
        "max_turns_reached discriminates the cancelled end: {events:?}"
    );
    assert_eq!(
        outcome.final_text.as_deref(),
        Some("I'll run the two echo commands in order, then reply.")
    );
    assert_eq!(folded(&outcome), (11_036, 58));

    // The stderr mirror surfaces as a log line and changes nothing.
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in std::fs::read_to_string(common_turn::fixture_path("grok", "max-turns.stderr"))
        .unwrap()
        .lines()
    {
        events.extend(parser.feed_stderr_line(line));
    }
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "grok stderr: Error: max turns reached");
    assert!(!Box::new(parser).finish().lost_session);
}

#[test]
fn an_unknown_stop_fails_and_an_undiscriminated_cancel_interrupts() {
    let end = |reason: &str| {
        format!(
            r#"{{"type":"end","stopReason":"{reason}","sessionId":"a1b2","usage":{{"input_tokens":10,"output_tokens":2,"cache_read_input_tokens":5,"cache_creation_input_tokens":0,"reasoning_tokens":1}},"num_turns":1,"total_cost_usd":0.01}}"#
        )
    };

    // Synthetic: no capture carries an unknown stopReason.
    let mut parser = GrokParser::default();
    let events = parser.feed_line(&end("aborted"));
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "grok end: unmatched stopReason \"aborted\"");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(folded(&outcome), (15, 2));

    // A cancelled with neither discriminator preceding it classifies
    // interrupted with no warning log.
    let mut parser = GrokParser::default();
    let events = parser.feed_line(&end("cancelled"));
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));

    // The discriminator is the immediately preceding line; anything
    // between it and the end clears it.
    let mut parser = GrokParser::default();
    let _ = parser.feed_line(r#"{"type":"max_turns_reached"}"#);
    let _ = parser.feed_line(r#"{"type":"available_commands","tools":[],"commands":[]}"#);
    let events = parser.feed_line(&end("cancelled"));
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));
}

#[test]
fn an_end_with_neither_usage_nor_cost_settles_no_usage() {
    // Synthetic: every capture's end carries both fields.
    let mut parser = GrokParser::default();
    let events = parser
        .feed_line(r#"{"type":"end","stopReason":"end_turn","sessionId":"a1b2","num_turns":1}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("unrecognized engine output"),
        "{log:?}"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.stop_cause, Some(StopCause::EmptyReply));
    assert_eq!(outcome.usage, None);
}

#[test]
fn a_rejected_credential_fails_as_credential_rejected() {
    let (events, outcome) = parse_fixture("error-bad-key.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(
        log.message
            .starts_with("grok turn failed (credential rejected): Not signed in."),
        "{}",
        log.message
    );

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None, "a sole error settles nothing");
    assert!(!outcome.lost_session);

    // The stderr mirror surfaces line by line as warn logs.
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in std::fs::read_to_string(common_turn::fixture_path("grok", "error-bad-key.stderr"))
        .unwrap()
        .lines()
    {
        events.extend(parser.feed_stderr_line(line));
    }
    assert!(
        events.iter().all(|e| matches!(
            e, Event::Log(log) if log.level == "warn" && log.message.starts_with("grok stderr: ")
        )),
        "{events:?}"
    );
    assert!(!Box::new(parser).finish().lost_session);
}

#[test]
fn a_bad_model_fails_offline_with_the_engine_message() {
    let (events, outcome) = parse_fixture("error-bad-model.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "grok turn failed: Couldn't set model 'no-such-model': Invalid params: \
         \"unknown model id\". Run 'grok models' to see available models."
    );
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.engine_session, None, "no end line carries an id");

    // The stderr mirror surfaces line by line as warn logs.
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in std::fs::read_to_string(common_turn::fixture_path("grok", "error-bad-model.stderr"))
        .unwrap()
        .lines()
    {
        events.extend(parser.feed_stderr_line(line));
    }
    assert!(
        events.iter().all(|e| matches!(
            e, Event::Log(log) if log.level == "warn" && log.message.starts_with("grok stderr: ")
        )),
        "{events:?}"
    );
    assert!(!Box::new(parser).finish().lost_session);
}

#[test]
fn a_bad_effort_fails_offline_with_the_engine_message() {
    // Effort is engine-validated per model, so an invalid value is an
    // ordinary failed turn, never a ctx-side rejection.
    let (events, outcome) = parse_fixture("error-bad-effort.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "grok turn failed: --effort/--reasoning-effort: unknown effort level 'bogus'; \
         use one of: xhigh, high, medium, low"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.engine_session, None, "no end line carries an id");

    // The stderr mirror surfaces line by line as warn logs.
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in
        std::fs::read_to_string(common_turn::fixture_path("grok", "error-bad-effort.stderr"))
            .unwrap()
            .lines()
    {
        events.extend(parser.feed_stderr_line(line));
    }
    assert!(
        events.iter().all(|e| matches!(
            e, Event::Log(log) if log.level == "warn" && log.message.starts_with("grok stderr: ")
        )),
        "{events:?}"
    );
    assert!(!Box::new(parser).finish().lost_session);
}

#[test]
fn a_truncated_stream_leaves_the_end_unclassified() {
    for (name, text) in [
        ("interrupt-sigterm.jsonl", "Running that exact command now."),
        ("interrupt-sigkill.jsonl", "Running that command now."),
    ] {
        let (events, outcome) = parse_fixture(name);
        assert!(
            events.iter().any(|e| matches!(e, Event::ToolStarted(_))),
            "{name}: the call opened before the kill: {events:?}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::ToolFinished(_))),
            "{name}: no terminal update ever arrived: {events:?}"
        );
        assert_eq!(
            outcome.end, None,
            "{name}: truncation resolves through the interrupt/death machinery"
        );
        assert_eq!(outcome.usage, None, "{name}: no end means no settlement");
        assert_eq!(
            outcome.engine_session, None,
            "{name}: only the end line carries the id"
        );
        assert_eq!(outcome.final_text.as_deref(), Some(text), "{name}");
        assert_eq!(fixture_occupancy(name), Some(11_037), "{name}");
        assert!(!outcome.lost_session, "{name}");

        // A killed resume still hands back the spec's id.
        let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
        let (_, outcome) = parse_fixture_resuming(stored, name);
        assert_eq!(outcome.engine_session.as_deref(), Some(stored), "{name}");
        assert_eq!(outcome.end, None, "{name}");
    }
}

#[test]
fn a_failed_resume_flags_lost_session_only_for_missing_session_errors() {
    let stored = "d3256dea-fa15-4beb-9b27-4b7048673311";

    for message in [
        format!(
            "No session found with ID: {stored}. Sessions saved to the session registry weren't searched."
        ),
        format!("No saved copy of session {stored} was found remotely."),
    ] {
        let mut parser = GrokParser::new(Some(stored.to_owned()));
        let line = serde_json::json!({"type": "error", "message": message}).to_string();
        let events = parser.feed_line(&line);
        assert_matches!(
            events.as_slice(),
            [Event::Log(log)] if log.level == "error"
        );
        let outcome = Box::new(parser).finish();
        assert!(outcome.lost_session, "{message}");
        assert!(outcome.input_undelivered, "{message}");
        assert_eq!(outcome.end, Some(TurnEnd::Failed));
        assert_eq!(outcome.engine_session.as_deref(), Some(stored));
    }

    // Registry outages and other pre-open restore failures never set
    // lost_session, while still marking input_undelivered.
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let _ = parser.feed_line(
        r#"{"type":"error","message":"Failed to restore session from remote: 503 Service Unavailable"}"#,
    );
    let outcome = Box::new(parser).finish();
    assert!(!outcome.lost_session);
    assert!(outcome.input_undelivered);

    // The old stderr-only line no longer sets lost_session.
    let stderr =
        std::fs::read_to_string(common_turn::fixture_path("grok", "lost-session.stderr")).unwrap();
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    for line in stderr.lines() {
        let _ = parser.feed_stderr_line(line);
    }
    assert!(!Box::new(parser).finish().lost_session);

    // Once the session opened on stdout, a later error never sets
    // lost_session or input_undelivered.
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let _ = parser.feed_line(r#"{"type":"available_commands","tools":[],"commands":[]}"#);
    let _ = parser.feed_line(&format!(
        r#"{{"type":"error","message":"No session found with ID: {stored}"}}"#
    ));
    let outcome = Box::new(parser).finish();
    assert!(!outcome.lost_session);
    assert!(!outcome.input_undelivered);
}

#[test]
fn a_max_turns_stop_at_1_0_116_uses_max_turn_requests() {
    let (events, outcome) = parse_fixture("max-turns-1.0.116.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.stop_cause, Some(StopCause::MaxTurns));
    assert!(
        !events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("stopReason")
        )),
        "max_turns_reached discriminates max_turn_requests: {events:?}"
    );
    assert_eq!(folded(&outcome), (2000, 40));
    assert_eq!(input_side(&outcome), (2000, Some(500)));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.002_469).abs() < 1e-12, "{cost}");
}

#[test]
fn a_sigterm_cancelled_end_classifies_as_interrupted() {
    let (events, outcome) = parse_fixture("interrupt-sigterm-1.0.116.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(outcome.final_text.as_deref(), Some("w0 w1 w2 "));
    assert_eq!(outcome.usage, None);
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::Log(log)
                if log.message.contains("stopReason")
                    || log.message.contains("unrecognized engine output")
        )),
        "a SIGTERM cancelled end degrades nothing: {events:?}"
    );
}

#[test]
fn an_error_line_with_usage_and_cost_settles_them() {
    let mut parser = GrokParser::default();
    let _ = parser.feed_line(r#"{"type":"available_commands","tools":[],"commands":[]}"#);
    let events = parser.feed_line(
        r#"{"type":"error","message":"a turn the agent ran after the prompt failed: API error (status 400 Bad Request): bad","cwd":"/workspace","usage":{"input_tokens":1500,"cache_read_input_tokens":500,"cache_creation_input_tokens":0,"output_tokens":40,"reasoning_tokens":10,"total_tokens":2040},"num_turns":2,"total_cost_usd":0.002469}"#,
    );
    assert_matches!(
        events.as_slice(),
        [Event::Log(log)] if log.level == "error"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(folded(&outcome), (2000, 40));
    assert_eq!(input_side(&outcome), (2000, Some(500)));
    let cost = outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.002_469).abs() < 1e-12, "{cost}");
}

#[test]
fn multiline_stderr_provider_bodies_are_suppressed() {
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in [
        "Error: API error (status 503 Service Unavailable): <html>",
        "BODYMARKER",
        "</html>",
    ] {
        events.extend(parser.feed_stderr_line(line));
    }
    let logs = log_messages(&events);
    assert_eq!(
        logs,
        ["grok stderr: Error: API error (status 503 Service Unavailable)"]
    );
    assert!(
        logs.iter().all(|m| !m.contains("BODYMARKER")),
        "multiline html body leaked: {logs:?}"
    );

    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in [
        "Error: Unauthorized (401) from https://user:SECRETTOKEN@api.x.ai/v1/responses: {",
        "  \"detail\": \"BODYMARKER\"",
        "}",
    ] {
        events.extend(parser.feed_stderr_line(line));
    }
    let logs = log_messages(&events);
    assert_eq!(
        logs,
        ["grok stderr: Error: Unauthorized (401) from https://[redacted]@api.x.ai/v1/responses"]
    );
    assert!(
        logs.iter()
            .all(|m| !m.contains("BODYMARKER") && !m.contains("SECRETTOKEN")),
        "multiline auth body leaked: {logs:?}"
    );

    // A line carrying an API error header inside an already-open body stays suppressed.
    let mut parser = GrokParser::default();
    let mut events = Vec::new();
    for line in [
        "Error: <html>",
        "API error (status 500 Internal Server Error): BODYMARKER",
        "</html>",
    ] {
        events.extend(parser.feed_stderr_line(line));
    }
    let logs = log_messages(&events);
    assert_eq!(logs, ["grok stderr: Error"]);
    assert!(
        logs.iter()
            .all(|m| !m.contains("BODYMARKER") && !m.contains("API error")),
        "inner body line bypassed suppression: {logs:?}"
    );
}

#[test]
fn non_json_provider_bodies_starting_with_brackets_are_dropped() {
    for body in [
        "[Cloudflare] upstream body BODYMARKER",
        "{unquoted: BODYMARKER}",
    ] {
        let mut parser = GrokParser::default();
        let line = serde_json::json!({
            "type": "error",
            "message": format!(
                "Internal error: {}",
                serde_json::json!({
                    "message": format!("API error (status 502 Bad Gateway): {body}"),
                    "http_status": 503,
                })
            ),
        })
        .to_string();
        let events = parser.feed_line(&line);
        let logs = log_messages(&events);
        assert_eq!(
            logs,
            ["grok turn failed: Internal error: API error (status 502 Bad Gateway)"],
            "{body}"
        );
        let outcome = Box::new(parser).finish();
        let detail = outcome.overload.expect("503 sets overload").detail;
        assert_eq!(
            detail, "Internal error: API error (status 502 Bad Gateway)",
            "{body}"
        );
        assert!(!detail.contains("BODYMARKER"), "{body}: {detail}");

        let mut stderr_parser = GrokParser::default();
        let stderr_events = stderr_parser.feed_stderr_line(&format!(
            "Error: API error (status 502 Bad Gateway): {body}"
        ));
        let stderr_logs = log_messages(&stderr_events);
        assert_eq!(
            stderr_logs,
            ["grok stderr: Error: API error (status 502 Bad Gateway)"],
            "{body}"
        );
    }

    // Valid JSON error bodies still keep their error sentence.
    let mut parser = GrokParser::default();
    let line = serde_json::json!({
        "type": "error",
        "message": r#"API error (status 502 Bad Gateway): {"error":{"message":"Bad field"}}"#,
    })
    .to_string();
    let events = parser.feed_line(&line);
    assert_eq!(
        log_messages(&events),
        ["grok turn failed: API error (status 502 Bad Gateway): Bad field"]
    );
}

#[test]
fn background_commands_only_count_as_stopped_when_still_running_at_turn_end() {
    let end_line = r#"{"type":"end","stopReason":"end_turn","sessionId":"c4651906-149e-4a51-a007-7f8db41f2ed8","usage":{"input_tokens":100,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":10},"total_cost_usd":0.001}"#;

    // A background command that completes mid-turn clears before finish().
    let mut parser = GrokParser::default();
    for line in [
        r#"{"type":"tool_call","toolCallId":"call-bg-1","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 1; echo BGOUT","block_until_ms":0},"content":[],"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-1","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-1 started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-1","task_type":"bash","status":"running"},"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-1","status":null,"content":[{"type":"content","content":{"type":"text","text":"BGOUT\n"}}],"rawOutput":{"type":"Bash","exit_code":0,"command":"sleep 1; echo BGOUT"},"locations":[]}"#,
        end_line,
    ] {
        let _ = parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, None);

    // A background command killed mid-turn by kill_command_or_subagent clears before finish().
    let mut parser = GrokParser::default();
    for line in [
        r#"{"type":"tool_call","toolCallId":"call-bg-2","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 60","block_until_ms":0},"content":[],"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-2","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-2 started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-2","task_type":"bash","status":"running"},"locations":[]}"#,
        r#"{"type":"tool_call","toolCallId":"call-kill-1","title":"kill_command_or_subagent","kind":"other","status":"pending","toolName":"kill_command_or_subagent","rawInput":{"task_id":"task-2"},"content":[],"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-kill-1","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Killed"}}],"rawOutput":{"type":"Text"},"locations":[]}"#,
        end_line,
    ] {
        let _ = parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, None);

    // A background command still running at turn end counts as stopped.
    let mut parser = GrokParser::default();
    for line in [
        r#"{"type":"tool_call","toolCallId":"call-bg-done","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"echo ok","block_until_ms":0},"content":[],"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-done","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-done started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-done","task_type":"bash","status":"running"},"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-done","status":null,"content":[{"type":"content","content":{"type":"text","text":"ok\n"}}],"rawOutput":{"type":"Bash","exit_code":0,"command":"echo ok"},"locations":[]}"#,
        r#"{"type":"tool_call","toolCallId":"call-bg-live","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 60","block_until_ms":0},"content":[],"locations":[]}"#,
        r#"{"type":"tool_call_update","toolCallId":"call-bg-live","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-live started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-live","task_type":"bash","status":"running"},"locations":[]}"#,
        end_line,
    ] {
        let _ = parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(1));
}

fn write_fake_grok_wrapper(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;

    let fake_grok = dir.join("fake-grok");
    let captured_args = dir.join("captured-args");
    let captured_base = dir.join("captured-base");
    fs::write(
        &fake_grok,
        format!(
            "#!/bin/sh\n\
             : > '{args}'\n\
             rm -f '{base}'\n\
             while [ \"$#\" -gt 0 ]; do\n\
               printf '%s\\0' \"$1\" >> '{args}'\n\
               if [ \"$1\" = \"--system-prompt-file\" ] && [ \"$#\" -gt 1 ]; then\n\
                 cp -- \"$2\" '{base}'\n\
               fi\n\
               shift\n\
             done\n",
            args = captured_args.display(),
            base = captured_base.display(),
        ),
    )
    .unwrap();
    fs::set_permissions(&fake_grok, fs::Permissions::from_mode(0o755)).unwrap();
    (fake_grok, captured_args, captured_base)
}

fn run_base_prompt_wrapper(
    argv: &[String],
    fake_grok: &Path,
    captured_args: &Path,
    captured_base: &Path,
    stored: &str,
    src: &Path,
    tmp: &Path,
) -> (Vec<String>, Option<String>, Vec<Event>) {
    let out = std::process::Command::new(&argv[0])
        .arg(&argv[1])
        .arg(&argv[2])
        .arg(&argv[3])
        .arg(src)
        .arg(tmp)
        .arg(fake_grok)
        .args(&argv[7..])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "wrapper failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let mut warn_events = Vec::new();
    for line in stderr.lines() {
        warn_events.extend(parser.feed_stderr_line(line));
    }
    let raw_args = fs::read(captured_args).unwrap();
    let recorded: Vec<String> = raw_args
        .split(|&b| b == 0)
        .filter(|chunk| !chunk.is_empty())
        .map(|chunk| String::from_utf8(chunk.to_vec()).unwrap())
        .collect();
    let base_text = fs::read_to_string(captured_base).ok();
    (recorded, base_text, warn_events)
}

fn assert_base_prompt_fallbacks(
    dir: &Path,
    run_wrapper: &impl Fn(&Path, &Path) -> (Vec<String>, Option<String>, Vec<Event>),
) {
    use std::os::unix::fs::symlink;

    let secret = dir.join("host-secret.txt");
    fs::write(&secret, "HOST_SECRET\n<human_rules>\nOLD\n</human_rules>\n").unwrap();
    let link_src = dir.join("symlink_system_prompt.txt");
    symlink(&secret, &link_src).unwrap();
    let big_src = dir.join("big_system_prompt.txt");
    let big = format!(
        "{}\n<human_rules>\nOLD\n</human_rules>\n",
        "a".repeat(1_048_577)
    );
    fs::write(&big_src, big).unwrap();
    let nomarker_src = dir.join("nomarker_system_prompt.txt");
    fs::write(&nomarker_src, "You are Grok.\nNo marker here.\n").unwrap();

    for (name, src, needle) in [
        ("missing", dir.join("missing.txt"), "base prompt"),
        ("symlink", link_src, "symlink"),
        ("oversized", big_src, "1048576"),
        ("no marker", nomarker_src, "<human_rules>"),
    ] {
        let tmp = dir.join(format!("out-{name}.txt"));
        let (recorded, base_text, warns) = run_wrapper(&src, &tmp);
        assert_eq!(
            flag_value(&recorded, "--system-prompt-file"),
            None,
            "{name}"
        );
        assert_eq!(
            flag_value(&recorded, "--rules"),
            Some("NEW PROLOGUE V2\n\nAGENT EXTRA"),
            "{name}"
        );
        assert_eq!(base_text, None, "{name}");
        assert!(!tmp.exists(), "{name}: temp file must not survive");
        assert!(
            warns.iter().any(
                |e| matches!(e, Event::Log(l) if l.level == "warn" && l.message.contains(needle))
            ),
            "{name}: expected warn containing {needle:?}, got {warns:?}"
        );
    }
}

#[test]
fn grok_base_prompt_is_read_in_the_sandbox() {
    use std::os::unix::fs::symlink;

    let engine = GrokEngine::new();
    let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    let resume = TurnSpec {
        agent: "a3".to_owned(),
        prologue: Some("NEW PROLOGUE V2".to_owned()),
        system_prompt_extra: Some("AGENT EXTRA".to_owned()),
        ..spec(Some(stored))
    };
    let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(&resume));
    assert_eq!(argv[0], "sh");
    assert_eq!(argv[1], "-c");
    assert_eq!(argv[3], "_");
    assert_eq!(
        argv[4],
        format!("/ctx/engine/grok/sessions/%2Fworkspace/{stored}/system_prompt.txt")
    );
    assert_eq!(argv[5], "/tmp/ctx-grok-base-a3.txt");
    assert_eq!(argv[6], "/ctx/engine-bin/grok/grok");
    assert!(
        !argv[2].contains(stored),
        "session id interpolated into script"
    );
    assert!(
        !argv[2].contains("NEW PROLOGUE V2"),
        "rules interpolated into script"
    );

    let dir = tempfile::tempdir().unwrap();
    let (fake_grok, captured_args, captured_base) = write_fake_grok_wrapper(dir.path());
    let run_wrapper = |src: &Path, tmp: &Path| {
        run_base_prompt_wrapper(
            &argv,
            &fake_grok,
            &captured_args,
            &captured_base,
            stored,
            src,
            tmp,
        )
    };

    // Valid system_prompt.txt: cuts before <human_rules>, passes both flags,
    // and replaces a pre-existing symlink at tmp without modifying its target.
    let valid_src = dir.path().join("valid_system_prompt.txt");
    fs::write(
        &valid_src,
        "You are Grok.\nBase instructions.\n\n<human_rules>\nOLD PROLOGUE V1\n</human_rules>\n",
    )
    .unwrap();
    let tmp_out = dir.path().join("base-a3.txt");
    let tmp_target = dir.path().join("tmp-sentinel.txt");
    fs::write(&tmp_target, "DO NOT OVERWRITE").unwrap();
    symlink(&tmp_target, &tmp_out).unwrap();

    let (recorded, base_text, warns) = run_wrapper(&valid_src, &tmp_out);
    assert!(warns.is_empty(), "valid file emits no warning: {warns:?}");
    assert_eq!(
        flag_value(&recorded, "--system-prompt-file"),
        Some(tmp_out.to_str().unwrap())
    );
    assert_eq!(
        flag_value(&recorded, "--rules"),
        Some("NEW PROLOGUE V2\n\nAGENT EXTRA")
    );
    let base = base_text.expect("base prompt file passed to grok");
    assert!(
        base.contains("You are Grok.")
            && !base.contains("<human_rules>")
            && !base.contains("OLD PROLOGUE V1"),
        "{base:?}"
    );
    assert_eq!(fs::read_to_string(&tmp_target).unwrap(), "DO NOT OVERWRITE");

    assert_base_prompt_fallbacks(dir.path(), &run_wrapper);
}

/// The CLI takes the effort of a resumed session from its `summary.json`,
/// where a title can quote the key.
#[test]
fn a_resume_without_an_effort_drops_the_sessions_own() {
    let title = r#""generated_title": "set \"reasoning_effort\": \"low\" here""#;
    let stored = format!("{{\n  {title},\n  \"reasoning_effort\": \"low\"\n}}\n");
    let session = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    for effort in [None, Some("high")] {
        let dir = tempfile::tempdir().unwrap();
        let (fake_grok, args, base) = write_fake_grok_wrapper(dir.path());
        let src = dir.path().join("system_prompt.txt");
        fs::write(&src, "You are Grok.\n<human_rules>\nOLD\n</human_rules>\n").unwrap();
        let summary = dir.path().join("summary.json");
        let run = || {
            let resume = TurnSpec {
                prologue: Some("RULES".to_owned()),
                effort: effort.map(str::to_owned),
                ..spec(Some(session))
            };
            let TurnExec { argv, .. } = sandbox_exec(GrokEngine::new().turn_command(&resume));
            let tmp = dir.path().join("base.txt");
            run_base_prompt_wrapper(&argv, &fake_grok, &args, &base, session, &src, &tmp)
        };
        let (_, _, warnings) = run();
        assert_eq!(warnings, [], "no summary to change");
        fs::write(&summary, &stored).unwrap();
        let (recorded, _, warnings) = run();
        assert_eq!(warnings, []);
        assert_eq!(flag_value(&recorded, "--effort"), effort);
        let left: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&summary).unwrap()).unwrap();
        let kept = if effort.is_some() {
            serde_json::json!("low")
        } else {
            serde_json::Value::Null
        };
        assert_eq!(left["reasoning_effort"], kept, "{effort:?}");
        assert_eq!(
            left["generated_title"],
            r#"set "reasoning_effort": "low" here"#
        );
    }
}

#[test]
fn a_prologue_rules_turn_normalizes_like_any_other() {
    let (_, outcome) = parse_fixture("prologue-rules.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("MARKER-77\nHello!"));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("127b2ee3-35ef-44bb-a6b9-601df9462a38")
    );
    assert_eq!(folded(&outcome), (11_059, 39));
}

#[test]
fn unknown_lines_degrade_to_log_without_failing_the_turn() {
    let mut parser = GrokParser::default();
    for line in [
        r#"{"type":"plan","entries":[]}"#,
        r#"{"type":"auto_compact_start"}"#,
        r#"{"type":"image_compressed"}"#,
        "not json at all",
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }
    parser.feed_line(r#"{"type":"text","data":"done"}"#);
    let _ = parser.feed_line(
        r#"{"type":"end","stopReason":"end_turn","sessionId":"a1b2","usage":{"input_tokens":1,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0},"total_cost_usd":0.001}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(
        outcome.end,
        Some(TurnEnd::Completed),
        "degraded lines never fail a turn the engine settles"
    );
}

// The ACP drive for watched turns.

fn watched_spec(engine_session: Option<&str>) -> TurnSpec {
    TurnSpec {
        watched: true,
        ..spec(engine_session)
    }
}

/// Drives a fresh ACP parser through the handshake responses up to
/// the queued `session/prompt`.
fn started_acp_drive() -> GrokAcpParser {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    assert!(
        parser.take_stdin().is_empty(),
        "nothing queues before the initialize response"
    );
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}"#
            )
            .is_empty()
    );
    let frames = parser.take_stdin();
    assert_eq!(
        frames.len(),
        1,
        "the initialize response triggers the session request"
    );
    let new: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(new["method"], "session/new");
    assert_eq!(new["id"], 2);
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1","models":{"currentModelId":"grok-4.5"}}}"#
            )
            .is_empty()
    );
    assert_eq!(parser.engine_session().as_deref(), Some("s-1"));
    let frames = parser.take_stdin();
    assert_eq!(
        frames.len(),
        1,
        "the session response triggers session/prompt"
    );
    let prompt: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(prompt["method"], "session/prompt");
    assert_eq!(prompt["id"], 4);
    assert_eq!(prompt["params"]["sessionId"], "s-1");
    assert_eq!(prompt["params"]["prompt"][0]["type"], "text");
    assert_eq!(prompt["params"]["prompt"][0]["text"], "do the thing");
    assert!(!parser.turn_over());
    parser
}

#[test]
fn a_watched_first_turn_execs_the_agent_drive_with_initialize_on_stdin() {
    let exec = GrokEngine::new().turn_command(&watched_spec(None));
    let ctx::engine::ExecSpec::Sandbox {
        argv,
        cwd,
        stdin,
        interactive,
        ..
    } = exec
    else {
        panic!("watched turns exec in the sandbox");
    };
    assert_eq!(
        argv,
        [
            "/ctx/engine-bin/grok/grok",
            "--deny",
            "scheduler_create",
            "--deny",
            "update_goal",
            "agent",
            "--always-approve",
            "-m",
            MODEL,
            "stdio",
        ]
        .map(str::to_owned)
    );
    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert!(interactive, "the drive keeps stdin open");
    let frames: Vec<serde_json::Value> = stdin
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        frames.len(),
        1,
        "only initialize rides the exec stdin; the session request \
         waits for its response"
    );
    assert_eq!(frames[0]["method"], "initialize");
    assert_eq!(frames[0]["id"], 1);
    assert_eq!(frames[0]["params"]["protocolVersion"], 1);
}

#[test]
fn the_session_request_waits_for_the_initialize_response() {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    assert!(parser.take_stdin().is_empty());
    assert!(
        parser
            .feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#)
            .is_empty()
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let new: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(new["method"], "session/new");
    assert_eq!(new["id"], 2);
    assert_eq!(new["params"]["cwd"], "/workspace");
    assert_eq!(new["params"]["mcpServers"], serde_json::json!([]));
    assert_eq!(
        new["params"]["_meta"],
        serde_json::json!({"yoloMode": true}),
        "a rules-less turn sends exactly the yolo key"
    );
}

#[test]
fn the_watched_argv_orders_agent_flags_before_the_mode() {
    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        prologue: Some("RULES".to_owned()),
        system_prompt_extra: Some("EXTRA".to_owned()),
        ..watched_spec(None)
    };
    let TurnExec { argv, .. } = sandbox_exec(GrokEngine::new().turn_command(&turn));
    assert_eq!(
        argv,
        [
            "/ctx/engine-bin/grok/grok",
            "--deny",
            "scheduler_create",
            "--deny",
            "update_goal",
            "agent",
            "--always-approve",
            "-m",
            MODEL,
            "--effort",
            "high",
            "stdio",
        ]
        .map(str::to_owned)
    );
}

#[test]
fn the_session_new_meta_rules_matches_the_exec_composition() {
    // The drive's rules channel carries byte-for-byte what the exec
    // path passes to --rules: prologue with the per-agent extra
    // appended, one string.
    let engine = GrokEngine::new();
    let watched = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..watched_spec(None)
    };
    let exec = TurnSpec {
        watched: false,
        ..watched.clone()
    };
    let exec_argv = sandbox_exec(engine.turn_command(&exec)).argv;
    let exec_rules = flag_value(&exec_argv, "--rules").unwrap().to_owned();

    let mut parser = GrokAcpParser::new(&watched);
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let frames = parser.take_stdin();
    let new: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(new["method"], "session/new");
    assert_eq!(
        new["params"]["_meta"],
        serde_json::json!({"yoloMode": true, "rules": exec_rules}),
        "_meta carries exactly the yolo key and the exec-composed rules"
    );
    let argv = sandbox_exec(engine.turn_command(&watched)).argv;
    assert!(
        !argv
            .iter()
            .any(|a| a == "--rules" || a == "--disable-web-search"),
        "the agent subcommand takes neither exec hardening flag: {argv:?}"
    );
}

#[test]
fn the_watched_env_leaves_the_subagent_tool_enabled() {
    let TurnExec { env, .. } = sandbox_exec(GrokEngine::new().turn_command(&watched_spec(None)));
    assert!(
        !env.iter().any(|(key, _)| key == "GROK_SUBAGENTS"),
        "watched turns run without the subagent pin: {env:?}"
    );
    for pinned in [
        ("HOME", "/ctx/profile/grok"),
        ("GROK_HOME", "/ctx/profile/grok"),
        ("GROK_WORKFLOWS", "0"),
        ("GROK_GOAL", "0"),
        ("GROK_FEEDBACK_ENABLED", "0"),
        ("GROK_TELEMETRY_ENABLED", "0"),
        ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
        ("GROK_TURN_SUMMARY", "0"),
        ("GROK_MAX_RETRIES", "4"),
        ("TERM", "dumb"),
    ] {
        assert!(
            env.contains(&(pinned.0.to_owned(), pinned.1.to_owned())),
            "missing {pinned:?} in {env:?}"
        );
    }
    assert!(env.iter().any(|(key, _)| key == "https_proxy"));
}

#[test]
fn a_watched_turn_declares_no_turn_files() {
    let engine = GrokEngine::new();
    assert!(engine.turn_files(&watched_spec(None)).is_empty());
}

#[test]
fn the_effective_watched_predicate_measures_the_composed_block() {
    let engine = GrokEngine::new();
    let drive_mode = |t: &TurnSpec| {
        let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(t));
        argv.iter().any(|arg| arg == "agent")
    };

    // Exactly 96 KiB stays watched, with no prompt file.
    let at_limit = TurnSpec {
        prompt: "x".repeat(96 * 1024),
        ..watched_spec(None)
    };
    assert!(drive_mode(&at_limit));
    assert!(engine.turn_files(&at_limit).is_empty());

    // One byte over demotes to the exec path: prompt file, exec argv,
    // and the exec env's subagent pin.
    let over = TurnSpec {
        prompt: "x".repeat(96 * 1024 + 1),
        ..watched_spec(None)
    };
    assert!(!drive_mode(&over));
    assert_eq!(engine.turn_files(&over).len(), 1);
    let TurnExec { env, .. } = sandbox_exec(engine.turn_command(&over));
    assert!(env.contains(&("GROK_SUBAGENTS".to_owned(), "0".to_owned())));

    // The measure is UTF-8 bytes, not characters.
    let multibyte_at_limit = TurnSpec {
        prompt: "\u{e9}".repeat(48 * 1024),
        ..watched_spec(None)
    };
    assert!(drive_mode(&multibyte_at_limit));
    let multibyte_over = TurnSpec {
        prompt: "\u{e9}".repeat(48 * 1024 + 1),
        ..watched_spec(None)
    };
    assert!(!drive_mode(&multibyte_over));

    // A carry replay demotes categorically, whatever its size.
    let carry = TurnSpec {
        carry: Some(owed_carry()),
        ..watched_spec(None)
    };
    assert!(!drive_mode(&carry));
    assert_eq!(engine.turn_files(&carry).len(), 1);

    // An unwatched turn is the exec path.
    assert!(!drive_mode(&spec(None)));
}

#[test]
fn every_watched_resume_demotes_to_the_exec_path() {
    // Rules bind at session/new alone; session/load ignores them. A
    // resume runs the exec path, where --rules re-delivers the current
    // value on every exec.
    let engine = GrokEngine::new();
    let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    let resume = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        ..watched_spec(Some(stored))
    };
    let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(&resume));
    assert_ne!(argv[1], "agent", "the resume runs the exec path");
    assert_eq!(flag_value(&argv, "--rules"), Some("harness instructions"));
    assert_eq!(flag_value(&argv, "-r"), Some(stored));
    assert_eq!(
        engine.turn_files(&resume).len(),
        1,
        "the demoted resume writes its prompt file"
    );

    // The per-agent extra alone rides --rules the same way.
    let extra = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..watched_spec(Some(stored))
    };
    let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(&extra));
    assert_ne!(argv[1], "agent");
    assert_eq!(flag_value(&argv, "--rules"), Some("PER-AGENT EXTRA"));

    // A fresh turn binds its rules at session/new and stays watched.
    let fresh = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        ..watched_spec(None)
    };
    assert!(
        sandbox_exec(engine.turn_command(&fresh))
            .argv
            .iter()
            .any(|arg| arg == "agent")
    );

    // A resume composing no rules runs the exec path too.
    let bare = watched_spec(Some(stored));
    let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(&bare));
    assert_eq!(argv[1], "--prompt-file");
    assert_eq!(flag_value(&argv, "-r"), Some(stored));
    assert_eq!(flag_value(&argv, "--rules"), None);
    assert_eq!(engine.turn_files(&bare).len(), 1);

    // Both resume shapes run the exec parser: no held stdin, no steer
    // advert, and nothing written back after the engine answers.
    let init = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#;
    for resume in [&resume, &bare] {
        assert_eq!(sandbox_exec(engine.turn_command(resume)).stdin, None);
        assert_eq!(engine.turn_steer(resume), SteerAdvert::default());
        let mut parser = engine.turn_parser(resume);
        parser.feed_line(init);
        assert!(
            parser.take_stdin().is_empty(),
            "the exec parser writes nothing"
        );
    }
}

#[test]
fn the_watched_parser_is_the_acp_drive() {
    let engine = GrokEngine::new();
    let mut parser = engine.turn_parser(&watched_spec(None));
    // Only the drive answers the session response with a frame.
    parser.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#);
    assert_eq!(parser.take_stdin().len(), 1);

    let demoted = TurnSpec {
        carry: Some(owed_carry()),
        ..watched_spec(None)
    };
    let mut plain = engine.turn_parser(&demoted);
    plain.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#);
    assert!(plain.take_stdin().is_empty());
}

#[test]
fn the_drive_settles_completed_on_the_prompt_result() {
    let mut parser = started_acp_drive();
    parser.feed_line(&text_chunk_line("done"));
    // The two announcements are cross-checks and settle nothing.
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn","usage":{"inputTokens":9188,"outputTokens":19,"totalTokens":9207,"costUsdTicks":62126160}}}}"#
    );
    assert_eq!(final_texts(&events), ["done"]);
    assert!(log_messages(&events).is_empty());
    assert!(!parser.turn_over());
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session/prompt_complete","params":{"sessionId":"s-1","promptId":"p-1","stopReason":"end_turn","agentResult":null}}"#
            )
            .is_empty()
    );
    assert!(!parser.turn_over());
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","modelId":"grok-4.5","inputTokens":9188,"usage":{"inputTokens":9188,"outputTokens":19,"totalTokens":9207,"costUsdTicks":62126160}}}}"#
            )
            .is_empty(),
        "an agreeing cross-check stays silent"
    );
    assert!(
        parser.turn_over(),
        "the settled drive reports the turn over"
    );
    assert_eq!(
        parser.occupancy(),
        Some(9188),
        "settled from _meta.inputTokens"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.engine_session.as_deref(), Some("s-1"));
    // inputTokens folds alone - the cache read is already inside - and
    // cost is the tick figure over 1e10.
    assert_eq!(folded(&outcome), (9188, 19));
    assert!((outcome.usage.unwrap().cost_usd.unwrap() - 0.006_212_616).abs() < 1e-12);
    assert!(!outcome.lost_session);
}

#[test]
fn a_prompt_result_without_usage_settles_no_usage() {
    // Synthetic: every capture's result carries _meta.usage.
    let mut parser = started_acp_drive();
    let line = r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#;
    let events = parser.feed_line(line);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("unrecognized engine output"),
        "{log:?}"
    );
    assert!(parser.turn_over());
    assert_eq!(parser.occupancy(), None, "no _meta.inputTokens to settle");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.stop_cause, Some(StopCause::EmptyReply));
    assert_eq!(outcome.usage, None);
}

#[test]
fn an_initialize_error_result_fails_the_turn() {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32600,"message":"unsupported protocol"}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one error log, got {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(log.message.contains("initialize"), "{}", log.message);
    assert!(
        log.message.contains("unsupported protocol"),
        "{}",
        log.message
    );
    assert!(parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session);
}

#[test]
fn a_fresh_session_error_result_fails_without_the_lost_flag() {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let events =
        parser.feed_line(r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"boom"}}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one error log, got {events:?}");
    };
    assert!(log.message.contains("session/new"), "{}", log.message);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session);
}

#[test]
fn a_prompt_error_result_fails_the_turn() {
    let mut parser = started_acp_drive();
    let events =
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32603,"message":"boom"}}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one error log, got {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(
        log.message.contains("session/prompt") && log.message.contains("boom"),
        "{}",
        log.message
    );
    assert!(parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None, "no error result settles usage");
    assert!(!outcome.lost_session);
}

#[test]
fn a_stream_ending_without_the_prompt_result_stays_unclassified() {
    let mut parser = started_acp_drive();
    // Even a terminal announcement settles nothing alone: the stream
    // ended without the result, so the truncation machinery owns it.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"end_turn"}}}"#
            )
            .is_empty()
    );
    assert!(!parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, None);
}

#[test]
fn child_frames_are_consumed_untyped() {
    let mut parser = started_acp_drive();
    // Another session's frames ride the same pipe and stay silent.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"child-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hi"}}}}"#
            )
            .is_empty()
    );
    // It never poisoned the cross-check: the clean result stays quiet.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#
            )
            .is_empty()
    );
    let out = Box::new(parser).finish();
    assert_eq!(
        (out.end, out.stop_cause),
        (Some(TurnEnd::Failed), Some(StopCause::EmptyReply))
    );
}

#[test]
fn a_permission_request_under_yolo_is_rejected_once_with_a_warning() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"session/request_permission","params":{"sessionId":"s-1","toolCall":{"toolCallId":"tc-1"},"options":[{"optionId":"allow-1","name":"Allow","kind":"allow_once"},{"optionId":"reject-1","name":"Reject","kind":"reject_once"}]}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one drift warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("permission"), "{}", log.message);
    assert!(log.message.contains("reject_once"), "{}", log.message);
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let reply: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(reply["id"], 0, "the reply echoes the engine's request id");
    assert_eq!(reply["result"]["outcome"]["outcome"], "selected");
    assert_eq!(reply["result"]["outcome"]["optionId"], "reject-1");
    assert!(!parser.turn_over(), "the denial settles through the result");
}

#[test]
fn an_unexpected_client_request_degrades_to_log_unanswered() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/request_credential","params":{"sessionId":"s-1"}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        parser.take_stdin().is_empty(),
        "nothing answers an unmapped request"
    );
    assert!(!parser.turn_over());
}

#[test]
fn an_announced_stop_reason_disagreeing_with_the_result_logs_and_the_result_wins() {
    let mut parser = started_acp_drive();
    parser.feed_line(&text_chunk_line("done"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"cancelled"}}}"#,
    );
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one mismatch warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("\"cancelled\""), "{}", log.message);
    assert!(log.message.contains("\"end_turn\""), "{}", log.message);
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
}

#[test]
fn a_cancelled_result_classifies_by_category() {
    // The drive's own interrupt.
    let mut parser = started_acp_drive();
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled","_meta":{"cancellationCategory":"MidTurnAbort"}}}"#
            )
            .is_empty()
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));

    // A permission denial completes; the denial is the tool's failure.
    let mut parser = started_acp_drive();
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled","_meta":{"cancellationCategory":"PermissionRejected"}}}"#
            )
            .is_empty()
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));

    // A bare cancel leaves the cause unknown.
    let mut parser = started_acp_drive();
    let events =
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("cancelled"), "{}", log.message);
    let out = Box::new(parser).finish();
    assert_eq!(
        (out.end, out.stop_cause),
        (Some(TurnEnd::Failed), Some(StopCause::Unknown))
    );

    let mut parser = started_acp_drive();
    assert!(parser.interrupt());
    assert!(
        parser
            .take_stdin()
            .iter()
            .any(|frame| frame.contains("session/cancel"))
    );
    parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}"#);
    let out = Box::new(parser).finish();
    assert_eq!(
        (out.end, out.stop_cause),
        (Some(TurnEnd::Interrupted), Some(StopCause::Interrupted))
    );
}

#[test]
fn an_unknown_stop_reason_or_category_on_the_result_fails_and_logs() {
    // Synthetic: no capture carries either shape.
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"aborted","_meta":{"usage":{"inputTokens":10,"outputTokens":2,"costUsdTicks":0}}}}"#,
    );
    assert!(
        matches!(events.as_slice(), [Event::Log(log)]
            if log.level == "warn" && log.message.contains("\"aborted\"")),
        "{events:?}"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(folded(&outcome), (10, 2));

    // An unrecognized category leaves the cause unknown too.
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled","_meta":{"cancellationCategory":"SomethingNew"}}}"#,
    );
    assert!(
        matches!(events.as_slice(), [Event::Log(log)]
            if log.level == "warn" && log.message.contains("\"cancelled\"")),
        "{events:?}"
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Failed));
}

/// What one captured drive stream yields when replayed as the turn
/// driver runs it: stdin drained after every line, occupancy sampled
/// after every line, the feed stopping once the parser reports the
/// turn over unless `through` keeps feeding to stream end.
struct DrivenAcp {
    events: Vec<Event>,
    /// Frames the drive queued for stdin, in write order.
    stdin: Vec<String>,
    /// Every distinct occupancy value, in order of first appearance.
    gauge: Vec<u64>,
    /// Native-node ops harvested across the feed, in order.
    ops: Vec<NativeOp>,
    /// Questions surfaced across the feed, in order.
    questions: Vec<NativeQuestion>,
    /// Lines fed.
    fed: usize,
    /// Lines in the capture.
    total: usize,
    /// Each registered call's return, in registration order; `None`
    /// when the feed ended before its line.
    calls: Vec<Option<bool>>,
    outcome: TurnOutcome,
}

/// A mid-stream drive action, issued right before the 0-based numbered
/// line feeds, as the turn driver would issue it between lines.
enum DriveCall {
    Steer(u64, &'static str),
    SteerText(&'static str),
    Answer(&'static str, serde_json::Value),
    Expire(&'static str),
    Interrupt,
}

/// Replays a captured `grok agent stdio` stream through the ACP drive.
/// JSON-RPC request ids are client-chosen, so each capture's response
/// ids map onto the drive's own fixed ids as the line feeds; every
/// other line feeds byte-exact, and responses outside the map exercise
/// the degrade arm.
fn drive_capture(t: &TurnSpec, name: &str, ids: &[(u64, u64)], through: bool) -> DrivenAcp {
    drive_capture_calling(t, name, ids, through, &[])
}

/// [`drive_capture`] with steer and interrupt calls interleaved at
/// fixed line positions.
fn drive_capture_calling(
    t: &TurnSpec,
    name: &str,
    ids: &[(u64, u64)],
    through: bool,
    calls: &[(usize, DriveCall)],
) -> DrivenAcp {
    let mut parser = GrokAcpParser::new(t);
    let text = fs::read_to_string(common_turn::fixture_path("grok-acp", name)).unwrap();
    let mut events = Vec::new();
    let mut stdin = Vec::new();
    let mut gauge: Vec<u64> = Vec::new();
    let mut ops = Vec::new();
    let mut questions = Vec::new();
    let mut fed = 0;
    let mut returned = vec![None; calls.len()];
    for line in text.lines() {
        for (slot, (at, call)) in calls.iter().enumerate() {
            if *at != fed {
                continue;
            }
            returned[slot] = Some(match call {
                DriveCall::Steer(step, message) => parser.steer(*step, message),
                DriveCall::SteerText(text) => parser.steer_text(text),
                DriveCall::Answer(id, answers) => parser.answer_question(id, answers),
                DriveCall::Expire(id) => parser.expire_question(id),
                DriveCall::Interrupt => parser.interrupt(),
            });
            stdin.extend(parser.take_stdin());
        }
        let mut frame: serde_json::Value = serde_json::from_str(line).unwrap();
        let line = if frame.get("method").is_none()
            && let Some(id) = frame.get("id").and_then(serde_json::Value::as_u64)
            && let Some((_, mapped)) = ids.iter().find(|(from, _)| *from == id)
        {
            frame["id"] = serde_json::json!(mapped);
            frame.to_string()
        } else {
            line.to_owned()
        };
        events.extend(parser.feed_line(&line));
        stdin.extend(parser.take_stdin());
        ops.extend(parser.take_native_ops());
        questions.extend(parser.take_questions());
        if let Some(tokens) = parser.occupancy()
            && gauge.last() != Some(&tokens)
        {
            gauge.push(tokens);
        }
        fed += 1;
        if !through && parser.turn_over() {
            break;
        }
    }
    DrivenAcp {
        events,
        stdin,
        gauge,
        ops,
        questions,
        fed,
        total: text.lines().count(),
        calls: returned,
        outcome: common_turn::finish_replay(Box::new(parser)),
    }
}

/// The engine-request replies among the drive's stdin frames: result
/// frames answering a request the engine sent, parsed.
fn reply_frames(stdin: &[String]) -> Vec<serde_json::Value> {
    stdin
        .iter()
        .map(|frame| serde_json::from_str::<serde_json::Value>(frame).unwrap())
        .filter(|frame| frame.get("result").is_some())
        .collect()
}

/// The `agent.text` frames as `(text, final)` pairs.
fn agent_texts(events: &[Event]) -> Vec<(&str, Option<bool>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentText(t) => Some((t.text.as_str(), t.r#final)),
            _ => None,
        })
        .collect()
}

/// The final flushed text runs, in order.
fn final_texts(events: &[Event]) -> Vec<&str> {
    agent_texts(events)
        .into_iter()
        .filter_map(|(text, fin)| (fin == Some(true)).then_some(text))
        .collect()
}

/// The started tools' normalized names, in order.
fn started_tools(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t.tool.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_basic_acp_capture_maps_chunks_and_settles_from_the_result() {
    let run = drive_capture(&watched_spec(None), "basic-turn.jsonl", &[(10, 4)], false);

    assert_eq!(run.fed, run.total, "the result is the capture's last line");
    assert!(
        run.stdin.iter().any(|f| f.contains("\"session/prompt\"")),
        "the session response queued the prompt: {:?}",
        run.stdin
    );

    let reasoning: Vec<_> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::AgentReasoning(r) => Some(r.summary.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasoning,
        ["The user wants me to reply with exactly \"ok\" and not use any tools."],
        "thought chunks concatenate into one whole summary"
    );
    let texts = agent_texts(&run.events);
    let deltas: String = texts
        .iter()
        .filter_map(|(text, fin)| (*fin == Some(false)).then_some(*text))
        .collect();
    assert_eq!(deltas, "ok.", "the deltas concatenate to the run");
    assert_eq!(
        final_texts(&run.events),
        ["ok."],
        "the run-ending line flushes the authoritative concatenation"
    );
    assert!(started_tools(&run.events).is_empty());

    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a02120-4beb-7313-a4ce-3a07b9940d94"),
        "the drive binds the engine-minted id from the session/new result"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("ok."));
    assert!(!run.outcome.lost_session);
    // inputTokens folds alone - the cache read is already inside.
    assert_eq!(folded(&run.outcome), (9188, 19));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.006_212_616).abs() < 1e-12, "{cost}");
    assert_eq!(
        run.gauge,
        [9188],
        "input + cache_read of the one response, unchanged by the settle"
    );
}

#[test]
fn the_apikey_acp_capture_folds_cost_from_ticks() {
    let run = drive_capture(
        &watched_spec(None),
        "basic-turn-apikey.jsonl",
        &[(10, 4)],
        false,
    );

    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a02121-3488-7310-8343-c72e1f9fbf64")
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("ok"));
    assert_eq!(folded(&run.outcome), (9476, 18));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.019_06).abs() < 1e-12, "{cost}");
    assert_eq!(run.gauge, [9476]);
}

#[test]
fn an_acp_file_write_pairs_the_tool_and_carries_the_lock_observer_path() {
    let run = drive_capture(
        &watched_spec(None),
        "file-write-turn.jsonl",
        &[(10, 4)],
        false,
    );

    let started: Vec<_> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t),
            _ => None,
        })
        .collect();
    let finished: Vec<_> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(t) => Some(t),
            _ => None,
        })
        .collect();
    let ([started], [finished]) = (started.as_slice(), finished.as_slice()) else {
        panic!("one pair; delta chunks and intermediate updates put nothing typed");
    };
    assert_eq!(started.tool, "write", "write stays write");
    assert_eq!(
        started.call_id,
        "call-5121a0c0-248f-419e-a158-86156f363fce-0"
    );
    assert_eq!(started.args["file_path"], "/ws/w1/acp-probe.txt");
    assert_eq!(started.args["content"], "hello from acp.\n");
    assert_eq!(finished.call_id, started.call_id);
    assert!(finished.ok);

    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        run.outcome.final_text.as_deref(),
        Some("Created `acp-probe.txt` with exactly:\n\n```\nhello from acp.\n```")
    );
    // The turn sum folds from inputTokens alone; cachedReadTokens
    // rides beside it and never sums on top.
    assert_eq!(folded(&run.outcome), (22_685, 129));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.015_540_992).abs() < 1e-12, "{cost}");
    assert_eq!(
        run.gauge,
        [11_287, 11_398],
        "occupancy refreshes per response; the settle repeats the latest"
    );
}

#[test]
fn an_acp_cancel_settles_interrupted_with_the_billed_usage() {
    let run = drive_capture(
        &watched_spec(None),
        "cancel-tool-turn.jsonl",
        &[(10, 4)],
        false,
    );

    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(
        started_tools(&run.events),
        ["bash"],
        "run_terminal_command normalizes"
    );
    assert!(
        !run.events
            .iter()
            .any(|e| matches!(e, Event::ToolFinished(_))),
        "the cancel outran the terminal update"
    );
    assert_eq!(
        run.outcome.final_text.as_deref(),
        Some("I'll run `sleep 20`, then reply exactly as requested.")
    );
    // The spent response is billed and reported even on a cancel.
    assert_eq!(folded(&run.outcome), (9191, 64));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.006_380_44).abs() < 1e-12, "{cost}");
    assert_eq!(run.gauge, [9191]);
}

#[test]
fn a_cancel_before_any_response_settles_no_usage_and_never_moves_the_gauge() {
    let run = drive_capture(
        &watched_spec(None),
        "cancel-timing-sweep.jsonl",
        &[(20, 4)],
        false,
    );

    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(
        run.outcome.usage, None,
        "no model response completed; nothing fabricates a zero settlement"
    );
    assert!(
        run.gauge.is_empty(),
        "the result's stale totalTokens never moves the gauge: {:?}",
        run.gauge
    );
    assert!(
        !run.events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("stopReason")
        )),
        "a MidTurnAbort cancel is a matched shape: {:?}",
        run.events
    );
    assert!(run.fed < run.total);
}

#[test]
fn a_truncated_acp_stream_stays_unclassified() {
    for (name, occupancy, text) in [
        (
            "interrupt-sigterm.jsonl",
            9195,
            "I'll run `sleep 30` now and reply with exactly `done` when it finishes.",
        ),
        (
            "interrupt-sigkill.jsonl",
            11_220,
            "I'll run `sleep 30` now, then reply with exactly `done` when it finishes.",
        ),
        (
            "interrupt-stdin-eof.jsonl",
            11_220,
            "I'll run `sleep 30` now and reply with exactly `done` when it finishes.",
        ),
    ] {
        let run = drive_capture(&watched_spec(None), name, &[], false);
        assert_eq!(run.fed, run.total, "{name}: no settle ever arrived");
        assert_eq!(
            run.outcome.end, None,
            "{name}: truncation resolves through the interrupt/death machinery"
        );
        assert_eq!(run.outcome.usage, None, "{name}");
        assert_eq!(started_tools(&run.events), ["bash"], "{name}");
        assert!(
            !run.events
                .iter()
                .any(|e| matches!(e, Event::ToolFinished(_))),
            "{name}: no terminal update ever arrived"
        );
        assert_eq!(run.outcome.final_text.as_deref(), Some(text), "{name}");
        assert_eq!(run.gauge, [occupancy], "{name}");
        assert!(!run.outcome.lost_session, "{name}");
    }
}

#[test]
fn a_queued_second_prompt_stays_outside_the_settled_turn() {
    let turn = watched_spec(None);
    let ids = [(100, 2), (10, 4)];
    let run = drive_capture(&turn, "queue-second-prompt.jsonl", &ids, false);

    assert!(run.fed < run.total);
    assert_eq!(folded(&run.outcome), (18_458, 77));
    assert_eq!(run.outcome.final_text.as_deref(), Some("done"));
    assert_eq!(run.gauge, [9191, 9267]);
    assert!(
        !run.events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("_x.ai/queue/changed")
        )),
        "the queue frames stay silent"
    );

    // Feeding to stream end crosses the settle: the second prompt's
    // frames degrade and settle nothing.
    let through = drive_capture(&turn, "queue-second-prompt.jsonl", &ids, true);
    assert_eq!(through.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&through.outcome), (18_458, 77));
    assert_eq!(through.outcome.final_text.as_deref(), Some("done"));
    assert_eq!(
        through.gauge, run.gauge,
        "a post-settle response_completed never moves the gauge"
    );
    assert!(
        !agent_texts(&through.events)
            .iter()
            .any(|(text, _)| text.contains("bravo")),
        "the second prompt's chunks never map to typed events"
    );
}

#[test]
fn a_cancel_promoting_a_queued_prompt_stays_outside_the_settled_turn() {
    // The capture queued a second prompt and cancelled: the cancel
    // ended only the running entry and promoted the queued one. The
    // drive never queues a second prompt, so its own turn settles
    // interrupted at the cancelled result and the promoted turn's
    // frames are post-settle noise.
    let turn = watched_spec(None);
    let ids = [(100, 2), (12, 4)];
    let run = drive_capture(&turn, "queue-cancel-promotes.jsonl", &ids, false);

    assert!(run.fed < run.total);
    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(started_tools(&run.events), ["bash"]);
    assert!(
        !run.events
            .iter()
            .any(|e| matches!(e, Event::ToolFinished(_))),
        "the cancel outran the terminal update"
    );
    assert_eq!(
        run.outcome.final_text, None,
        "no text ran before the cancel"
    );
    assert_eq!(folded(&run.outcome), (11_256, 51));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.002_505_256).abs() < 1e-12, "{cost}");
    assert_eq!(run.gauge, [11_256]);
    let prompts = run
        .stdin
        .iter()
        .filter(|f| f.contains("\"session/prompt\""))
        .count();
    assert_eq!(prompts, 1, "one prompt per process, never a queue");
    assert!(
        !run.stdin.iter().any(|f| f.contains("session/cancel")),
        "the capture's cancel was the probe's, not the drive's"
    );

    // Feeding to stream end crosses the promotion: the promoted
    // turn's frames and result degrade and settle nothing.
    let through = drive_capture(&turn, "queue-cancel-promotes.jsonl", &ids, true);
    assert_eq!(through.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(folded(&through.outcome), (11_256, 51));
    assert_eq!(
        through.gauge, run.gauge,
        "the promoted turn's response_completed never moves the gauge"
    );
    assert!(
        log_messages(&through.events)
            .iter()
            .any(|m| m.contains("\"id\":13")),
        "the promoted prompt's result degrades"
    );
    assert!(
        !agent_texts(&through.events)
            .iter()
            .any(|(text, _)| text.contains("charlie")),
        "the promoted turn's chunks never map to typed events"
    );
}

#[test]
fn a_subagent_turn_is_child_proof() {
    const CHILD: &str = "01a02162-de51-7773-a36d-17fbb1114bfc";
    let run = drive_capture(
        &watched_spec(None),
        "subagent-turn.jsonl",
        &[(100, 4)],
        false,
    );

    assert_eq!(
        run.gauge,
        [10_407, 10_670, 10_970],
        "child response_completed frames never move the parent's gauge"
    );
    // The parent figure already includes the child; nothing sums the
    // child's own turn_completed on top.
    assert_eq!(folded(&run.outcome), (43_435, 350));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.019_966_024).abs() < 1e-12, "{cost}");
    assert_eq!(
        started_tools(&run.events),
        ["spawn_subagent", "get_command_or_subagent_output"],
        "the child's own tool calls ride its session and stay untyped"
    );
    assert!(
        !agent_texts(&run.events)
            .iter()
            .any(|(text, _)| text.contains("with exactly: `done`")),
        "the child's chunks never map to the parent's text"
    );
    assert_eq!(
        run.outcome.final_text.as_deref(),
        Some("The subagent created `/ws/wsub/sub.txt` containing exactly `done`.")
    );
    for name in ["subagent_spawned", "subagent_progress", "subagent_finished"] {
        assert!(
            !run.events.iter().any(|e| matches!(
                e, Event::Log(log) if log.message.contains(name)
            )),
            "{name} maps to native ops, never degraded"
        );
    }
    // The lifecycle notifications map to native-node ops: the spawn
    // opens the node keyed by the child session id, progress rides a
    // node-attributed task update, and the finish closes it completed
    // carrying the output.
    let [open, started, progress, finished, close] = run.ops.as_slice() else {
        panic!("expected the five lifecycle ops, got {:?}", run.ops);
    };
    let NativeOp::Open {
        key,
        parent,
        name,
        model,
        turn_live,
        ..
    } = open
    else {
        panic!("expected the node open first, got {open:?}");
    };
    assert_eq!(key, CHILD);
    assert_eq!(parent, &None);
    assert_eq!(name.as_deref(), Some("Write sub.txt with done"));
    assert_eq!(model.as_deref(), Some("grok-4.5"));
    assert!(*turn_live, "the child runs from the spawn");
    let NativeOp::Update { key, update } = started else {
        panic!("expected the started update, got {started:?}");
    };
    assert_eq!(key, CHILD);
    assert_eq!(update.phase, ctx::wire::TaskPhase::Started);
    assert_eq!(update.status.as_deref(), Some("general-purpose"));
    assert_eq!(
        update.description.as_deref(),
        Some("Write sub.txt with done")
    );
    let NativeOp::Update { update, .. } = progress else {
        panic!("expected the progress update, got {progress:?}");
    };
    assert_eq!(update.phase, ctx::wire::TaskPhase::Updated);
    let usage = update.usage.as_ref().unwrap();
    assert_eq!(
        (usage.tokens, usage.tool_uses, usage.duration_ms),
        (5798, 1, 2031)
    );
    let NativeOp::Update { update, .. } = finished else {
        panic!("expected the finished update, got {finished:?}");
    };
    assert_eq!(update.phase, ctx::wire::TaskPhase::Finished);
    assert_eq!(update.status.as_deref(), Some("completed"));
    assert_eq!(
        update.summary.as_deref(),
        Some("Created `/ws/wsub/sub.txt` with exactly: `done`")
    );
    let usage = update.usage.as_ref().unwrap();
    assert_eq!(
        (usage.tokens, usage.tool_uses, usage.duration_ms),
        (5762, 1, 2600)
    );
    assert_eq!(
        close,
        &NativeOp::Close {
            key: CHILD.to_owned(),
            end: NativeEnd::Completed {
                message: Some("Created `/ws/wsub/sub.txt` with exactly: `done`".to_owned()),
            },
        }
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn the_depth_cap_keeps_the_tree_one_level_and_a_child_ask_carries_its_node() {
    const CHILD: &str = "01a0216a-b535-7502-87d7-baf4422099d3";
    let run = drive_capture(&watched_spec(None), "subagent-depth-cap.jsonl", &[], false);

    assert_eq!(run.fed, run.total, "the capture ends without a settle");
    let opens: Vec<&str> = run
        .ops
        .iter()
        .filter_map(|op| match op {
            NativeOp::Open { key, .. } => Some(key.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(opens, [CHILD], "depth caps at 1: no grandchild node opens");
    assert!(
        !run.ops
            .iter()
            .any(|op| matches!(op, NativeOp::Close { .. })),
        "the truncated capture closes nothing; the session layer orphans the key"
    );
    // The child, denied its own spawn tool, asks through the same pipe
    // with its own sessionId; the form carries the node key so the
    // question attributes to the child's node, never the root.
    let [question] = run.questions.as_slice() else {
        panic!("expected the child's ask alone, got {:?}", run.questions);
    };
    assert_eq!(question.node.as_deref(), Some(CHILD));
    assert_eq!(
        question.id,
        "call-0af40191-263c-47fe-a43d-c985d86ad788-12.0"
    );
    assert_eq!(
        question.questions[0].prompt,
        "spawn_subagent is not in my tool list (likely depth-limited). How should I proceed?"
    );
    assert_eq!(
        run.outcome.end, None,
        "no result arrived; the end stays unclassified for the truncation machinery"
    );
}

#[test]
fn an_answered_option_ask_surfaces_the_form_and_replies_the_label() {
    let run = drive_capture_calling(
        &watched_spec(None),
        "ask-answered-option.jsonl",
        &[(100, 4)],
        false,
        &[(
            64,
            DriveCall::Answer(
                "call-5d48c4b0-c06b-425a-8770-320942749eb9-0.0",
                serde_json::json!({
                    "What color do you prefer?": {"selected": ["Blue"], "source": "operator"}
                }),
            ),
        )],
    );

    assert_eq!(run.calls, [Some(true)]);
    let [question] = run.questions.as_slice() else {
        panic!("expected one question, got {:?}", run.questions);
    };
    assert_eq!(question.id, "call-5d48c4b0-c06b-425a-8770-320942749eb9-0.0");
    assert_eq!(question.node, None, "the turn's own session asks");
    let [spec] = question.questions.as_slice() else {
        panic!("one entry, one form of one question");
    };
    assert_eq!(spec.prompt, "What color do you prefer?");
    assert_eq!(spec.id, spec.prompt, "answers key on the question text");
    let options = spec.options.as_ref().unwrap();
    let labels: Vec<&str> = options.iter().map(|o| o.label.as_str()).collect();
    assert_eq!(
        labels,
        [
            "Blue (Recommended)",
            "Red",
            "Green",
            "Yellow",
            "Purple",
            "Black",
            "White"
        ]
    );
    assert!(
        options.iter().all(|o| o.detail.is_none()),
        "option descriptions stay raw-log-only"
    );
    assert_eq!(spec.allow_other, Some(true), "free text rides one channel");
    assert_eq!(spec.multi, None, "multiSelect null maps to absent");
    assert_eq!(spec.freeform, None);
    assert_eq!(
        reply_frames(&run.stdin),
        [serde_json::json!({
            "jsonrpc": "2.0",
            "id": 0,
            "result": {"outcome": "accepted", "answers": {"What color do you prefer?": "Blue"}},
        })],
        "the answer map goes out verbatim, keyed by the question text"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_free_text_answer_rides_the_same_channel_as_the_labels() {
    let run = drive_capture_calling(
        &watched_spec(None),
        "ask-answered-freetext.jsonl",
        &[(100, 4)],
        false,
        &[(
            56,
            DriveCall::Answer(
                "call-29d4539d-8ce1-4b43-8ea2-86c23ea1425a-0.0",
                serde_json::json!({
                    "What color do you prefer?": {
                        "other": "chartreuse, and nothing else",
                        "source": "operator",
                    }
                }),
            ),
        )],
    );

    assert_eq!(run.calls, [Some(true)]);
    assert_eq!(
        reply_frames(&run.stdin),
        [serde_json::json!({
            "jsonrpc": "2.0",
            "id": 0,
            "result": {
                "outcome": "accepted",
                "answers": {"What color do you prefer?": "chartreuse, and nothing else"},
            },
        })]
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn an_expired_ask_replies_cancelled_and_the_turn_runs_on() {
    let ask_id = "call-b2d572a8-18ee-4003-a032-8f9f864e8efe-0.0";
    let run = drive_capture_calling(
        &watched_spec(None),
        "ask-outcome-cancelled.jsonl",
        &[(100, 4)],
        false,
        &[
            (56, DriveCall::Expire(ask_id)),
            // The expiry dropped the record; a late resolution targets
            // a dead id.
            (60, DriveCall::Expire(ask_id)),
        ],
    );

    assert_eq!(run.calls, [Some(true), Some(false)]);
    assert_eq!(
        reply_frames(&run.stdin),
        [serde_json::json!({
            "jsonrpc": "2.0",
            "id": 0,
            "result": {"outcome": "cancelled"},
        })]
    );
    // The engine completes the tool with the declined message and runs
    // to end_turn; the turn clock stood behind the park.
    assert!(
        run.events.iter().any(|e| matches!(
            e,
            Event::ToolFinished(f) if f.ok
                && serde_json::to_string(f.result.as_ref().unwrap())
                    .unwrap()
                    .contains("User declined to answer")
        )),
        "the declined completion closes the ask's tool pair"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn the_engine_side_timeout_closes_the_ask_through_interaction_resolved() {
    // The operator belt (GROK_ASK_USER_QUESTION_TIMEOUT_SECS) declined
    // both asks engine-side: no cancellation for the outstanding
    // request ever arrives - interaction_resolved is the only close
    // signal - so a later resolution targets a dead id and drops.
    let run = drive_capture_calling(
        &watched_spec(None),
        "ask-timeout-declined.jsonl",
        &[(100, 4)],
        false,
        &[
            (
                60,
                DriveCall::Answer(
                    "call-8641c339-39f1-4831-b452-85a5308dbe88-0.0",
                    serde_json::json!({"What color do you prefer?": {"selected": ["Blue"]}}),
                ),
            ),
            (
                124,
                DriveCall::Answer(
                    "call-2052972a-0f21-4b37-8148-2b7a594b164e-1.0",
                    serde_json::json!({"Which color do you prefer?": {"selected": ["Blue"]}}),
                ),
            ),
        ],
    );

    assert_eq!(run.calls, [Some(false), Some(false)]);
    assert_eq!(run.questions.len(), 2, "both asks surfaced before closing");
    assert!(
        reply_frames(&run.stdin).is_empty(),
        "nothing answers a closed request"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn an_interrupt_with_an_outstanding_ask_sends_the_cancel_and_no_answer() {
    let run = drive_capture_calling(
        &watched_spec(None),
        "ask-unanswered-cancel.jsonl",
        &[(100, 4)],
        false,
        &[(59, DriveCall::Interrupt)],
    );

    assert_eq!(run.calls, [Some(true)]);
    assert_eq!(run.questions.len(), 1, "the parked ask surfaced");
    assert!(
        reply_frames(&run.stdin).is_empty(),
        "no cancelled answer rides an interrupt; the cancel itself resolves the park"
    );
    assert!(
        run.stdin.iter().any(|f| f.contains("\"session/cancel\"")),
        "the interrupt is the bare cancel notification"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
}

#[test]
fn invalid_ask_replies_fail_the_tool_with_the_deserializer_text_and_the_turn_survives() {
    let run = drive_capture(
        &watched_spec(None),
        "ask-invalid-response-variants.jsonl",
        &[(100, 4)],
        false,
    );

    assert_eq!(run.questions.len(), 3, "each retried ask surfaces again");
    let failures: Vec<&str> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(f) if !f.ok => f.error.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(failures.len(), 3, "each bad reply fails its tool call");
    assert!(
        failures
            .iter()
            .all(|error| error.contains("invalid response to user question")),
        "the deserializer text reaches the model: {failures:?}"
    );
    assert_eq!(
        run.outcome.end,
        Some(TurnEnd::Completed),
        "the turn survives every malformed reply"
    );
}

#[test]
fn the_perm_allow_capture_answers_the_drift_with_its_reject_once_option() {
    let run = drive_capture(&watched_spec(None), "perm-allow.jsonl", &[(100, 4)], false);

    assert_eq!(
        reply_frames(&run.stdin),
        [serde_json::json!({
            "jsonrpc": "2.0",
            "id": 0,
            "result": {"outcome": {"outcome": "selected", "optionId": "reject-once"}},
        })],
        "the drift answer selects the capture's own reject_once option"
    );
    assert!(
        run.events.iter().any(|e| matches!(
            e,
            Event::Log(log) if log.level == "warn" && log.message.contains("yolo posture")
        )),
        "the warning names the drift"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn the_perm_deny_capture_settles_completed_with_the_denial_visible() {
    let run = drive_capture(&watched_spec(None), "perm-deny.jsonl", &[(100, 4)], false);

    assert_eq!(
        reply_frames(&run.stdin),
        [serde_json::json!({
            "jsonrpc": "2.0",
            "id": 0,
            "result": {"outcome": {"outcome": "selected", "optionId": "reject-once"}},
        })]
    );
    // Rejection terminates the prompt: cancelled/PermissionRejected
    // classifies completed, the denial visible on the stream.
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&run.outcome), (11_225, 59));
}

#[test]
fn an_unanswered_permission_park_clears_through_the_cancel() {
    let run = drive_capture(
        &watched_spec(None),
        "perm-unanswered-cancel.jsonl",
        &[(100, 4)],
        false,
    );

    // The drift answer still goes out; the capture's park was cleared
    // by session/cancel, and MidTurnAbort settles interrupted.
    assert_eq!(reply_frames(&run.stdin).len(), 1);
    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
}

#[test]
fn either_suppression_arm_alone_keeps_the_permission_round_trip_off() {
    // One capture ran with --always-approve alone, the other with
    // _meta.yoloMode alone: under either, no session/request_permission
    // ever arrives - the tool runs straight through, bracketed only by
    // the pending_interaction/interaction_resolved notifications the
    // drive consumes untyped.
    for (name, path, fold, cost_usd, gauge) in [
        (
            "perm-suppressed-flag.jsonl",
            "/ws/wp/mode-flag.txt",
            (22_533, 75),
            0.010_444_528,
            [11_225, 11_308],
        ),
        (
            "perm-suppressed-yolo.jsonl",
            "/ws/wp/mode-yolo.txt",
            (22_522, 50),
            0.015_268_992,
            [11_226, 11_296],
        ),
    ] {
        let run = drive_capture(&watched_spec(None), name, &[(100, 4)], false);

        assert!(
            reply_frames(&run.stdin).is_empty(),
            "{name}: nothing answers a request that never arrives"
        );
        assert!(
            !log_messages(&run.events)
                .iter()
                .any(|m| m.contains("yolo posture")),
            "{name}: a suppressed round trip is no drift"
        );
        assert!(
            !log_messages(&run.events)
                .iter()
                .any(|m| m.contains("pending_interaction") || m.contains("interaction_resolved")),
            "{name}: the interaction brackets are consumed untyped"
        );
        let Some(Event::ToolStarted(started)) = run
            .events
            .iter()
            .find(|e| matches!(e, Event::ToolStarted(_)))
        else {
            panic!("{name}: the tool ran unprompted: {:?}", run.events);
        };
        assert_eq!(started.tool, "write", "{name}");
        assert_eq!(started.args["file_path"], path, "{name}");
        assert!(
            run.events
                .iter()
                .any(|e| matches!(e, Event::ToolFinished(f) if f.ok)),
            "{name}: the tool completed without a round trip"
        );
        assert_eq!(run.outcome.end, Some(TurnEnd::Completed), "{name}");
        assert_eq!(run.outcome.final_text.as_deref(), Some("done"), "{name}");
        assert_eq!(folded(&run.outcome), fold, "{name}");
        let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
        assert!((cost - cost_usd).abs() < 1e-12, "{name}: {cost}");
        assert_eq!(run.gauge, gauge, "{name}");
    }
}

#[test]
fn the_handshake_capture_binds_the_session_and_maps_nothing_typed() {
    let run = drive_capture(&watched_spec(None), "handshake-default.jsonl", &[], false);

    assert_eq!(run.fed, run.total);
    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a02121-97a3-7832-bd6c-d2dae7ce426f")
    );
    assert!(run.stdin.iter().any(|f| f.contains("\"session/prompt\"")));
    assert!(
        run.events.iter().all(|e| matches!(e, Event::Log(_))),
        "the handshake surface maps nothing typed: {:?}",
        run.events
    );
    assert!(
        run.events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.starts_with("grok available_commands_update:")
        )),
        "the constant inventory drops to a compact log"
    );
    assert_eq!(run.outcome.end, None, "no turn ran");
}

/// The watched baseline toolset: the default `grok-build-plan` list
/// with `spawn_subagent`, present because the drive's env leaves
/// `GROK_SUBAGENTS` unset and `config.toml` disables `send_feedback`
/// and `web_search`.
const WATCHED_TOOLSET: [&str; 24] = [
    "run_terminal_command",
    "read_file",
    "search_replace",
    "list_dir",
    "grep",
    "kill_command_or_subagent",
    "todo_write",
    "get_command_or_subagent_output",
    "spawn_subagent",
    "scheduler_create",
    "scheduler_delete",
    "scheduler_list",
    "monitor",
    "search_tool",
    "use_tool",
    "update_goal",
    "enter_plan_mode",
    "exit_plan_mode",
    "ask_user_question",
    "image_gen",
    "image_edit",
    "image_to_video",
    "reference_to_video",
    "write",
];

/// One `available_commands_update` frame carrying the given tool
/// inventory in `_meta.tools`.
fn commands_update_line(tools: &[&str]) -> String {
    serde_json::json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [],
                "_meta": {"tools": tools},
            },
        },
    })
    .to_string()
}

#[test]
fn the_baseline_toolset_inventory_stays_silent() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(&commands_update_line(&WATCHED_TOOLSET));
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected the standing inventory log alone, got {events:?}");
    };
    assert_eq!(log.level, "info");
    assert!(
        log.message.starts_with("grok available_commands_update:"),
        "{log:?}"
    );
}

#[test]
fn a_divergent_toolset_inventory_warns_naming_the_delta() {
    let mut parser = started_acp_drive();
    let mut tools: Vec<&str> = WATCHED_TOOLSET
        .iter()
        .copied()
        .filter(|name| *name != "image_gen")
        .collect();
    tools.push("web_search");
    let events = parser.feed_line(&commands_update_line(&tools));
    let [Event::Log(warn), Event::Log(info)] = events.as_slice() else {
        panic!("expected the delta warning and the standing log, got {events:?}");
    };
    assert_eq!(warn.level, "warn");
    assert!(
        warn.message.contains("missing [\"image_gen\"]")
            && warn.message.contains("unexpected [\"web_search\"]"),
        "the warning names the delta: {}",
        warn.message
    );
    assert_eq!(info.level, "info");
    // Log-only: the divergence never classifies or ends the turn.
    assert!(!parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, None);
}

/// One `agent_message_chunk` of the turn's own session.
fn text_chunk_line(text: &str) -> String {
    serde_json::json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text},
            },
        },
    })
    .to_string()
}

/// The captured status frames, each rebound to the started drive's
/// session id where it names one, so none reads as a foreign frame.
fn status_chatter_frames() -> Vec<String> {
    let text = fs::read_to_string(common_turn::fixture_path(
        "grok-acp",
        "status-chatter-frames.jsonl",
    ))
    .unwrap();
    text.lines()
        .map(|line| {
            let mut frame: serde_json::Value = serde_json::from_str(line).unwrap();
            if let Some(session) = frame.pointer_mut("/params/sessionId")
                && session.is_string()
            {
                *session = serde_json::json!("s-1");
            }
            frame.to_string()
        })
        .collect()
}

/// Whether a captured status frame tracks background command state
/// (handled by the settle rule rather than pure status chatter).
fn is_background_task_frame(frame: &str) -> bool {
    frame.contains(r#""method":"_x.ai/task_backgrounded""#)
        || frame.contains(r#""method":"_x.ai/task_completed""#)
        || frame.contains(r#""sessionUpdate":"background_tasks""#)
}

#[test]
fn status_chatter_stays_silent_inside_a_text_run_and_after_the_settle() {
    let frames: Vec<String> = status_chatter_frames()
        .into_iter()
        .filter(|frame| !is_background_task_frame(frame))
        .collect();
    assert_eq!(frames.len(), 11);
    for frame in &frames {
        let mut parser = started_acp_drive();
        let opened = parser.feed_line(&text_chunk_line("Hel"));
        assert_eq!(agent_texts(&opened), [("Hel", Some(false))]);

        let events = parser.feed_line(frame);
        assert!(
            events.is_empty(),
            "the frame emits nothing and flushes no run: {frame} -> {events:?}"
        );

        let closed = parser.feed_line(&text_chunk_line("lo"));
        assert_eq!(agent_texts(&closed), [("lo", Some(false))]);
        let settled = parser.feed_line(
            r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":100}}}}"#,
        );
        assert_eq!(
            final_texts(&settled),
            ["Hello"],
            "the run spans the frame: {frame}"
        );
        assert!(parser.turn_over());

        let late = parser.feed_line(frame);
        assert!(
            late.is_empty(),
            "the frame stays silent after the settle: {frame} -> {late:?}"
        );
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, Some(TurnEnd::Completed));
        assert_eq!(outcome.final_text.as_deref(), Some("Hello"));
    }
}

#[test]
fn status_chatter_stays_silent_before_the_session_binds() {
    let frames: Vec<String> = status_chatter_frames()
        .into_iter()
        .filter(|frame| !is_background_task_frame(frame))
        .collect();
    for frame in &frames {
        let mut parser = GrokAcpParser::new(&watched_spec(None));
        assert!(
            parser
                .feed_line(
                    r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}"#
                )
                .is_empty()
        );
        assert_eq!(parser.take_stdin().len(), 1);

        let events = parser.feed_line(frame);
        assert!(
            events.is_empty(),
            "the frame emits nothing before the session binds: {frame} -> {events:?}"
        );

        assert!(
            parser
                .feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#)
                .is_empty()
        );
        assert_eq!(parser.engine_session().as_deref(), Some("s-1"));
        let prompt: serde_json::Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
        assert_eq!(prompt["method"], "session/prompt", "{frame}");
    }
}

/// The engine's answer to its own internal skills reload, captured
/// mid-turn after a file write.
const SKILLS_RELOAD_RESPONSE: &str =
    r#"{"jsonrpc":"2.0","id":"skills-reload","result":{"result":{"reloaded":1}}}"#;

#[test]
fn a_response_to_an_engine_internal_request_stays_silent() {
    let mut parser = started_acp_drive();
    let opened = parser.feed_line(&text_chunk_line("Hel"));
    assert_eq!(agent_texts(&opened), [("Hel", Some(false))]);

    let events = parser.feed_line(SKILLS_RELOAD_RESPONSE);
    assert!(
        events.is_empty(),
        "the response emits nothing and flushes no run: {events:?}"
    );
    let failed = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":"skills-reload","error":{"code":-32603,"message":"boom"}}"#,
    );
    assert!(failed.is_empty(), "{failed:?}");
    assert!(!parser.turn_over());

    let closed = parser.feed_line(&text_chunk_line("lo"));
    assert_eq!(agent_texts(&closed), [("lo", Some(false))]);
    let settled = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":100}}}}"#,
    );
    assert_eq!(final_texts(&settled), ["Hello"]);
    assert!(parser.turn_over());

    let late = parser.feed_line(SKILLS_RELOAD_RESPONSE);
    assert!(
        late.is_empty(),
        "the response stays silent after the settle: {late:?}"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("Hello"));
}

#[test]
fn integer_response_ids_still_route_past_an_engine_internal_response() {
    let mut parser = started_acp_drive();
    assert!(parser.feed_line(SKILLS_RELOAD_RESPONSE).is_empty());

    let stray = parser.feed_line(r#"{"jsonrpc":"2.0","id":9,"result":{}}"#);
    let [Event::Log(log)] = stray.as_slice() else {
        panic!("an integer id the drive never issued degrades, got {stray:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(!parser.turn_over());

    let events =
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32603,"message":"boom"}}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one error log, got {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(log.message.contains("session/prompt"), "{}", log.message);
    assert!(parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
}

#[test]
fn a_completed_background_task_drives_the_settle_rule_without_splitting_the_run() {
    let frames = status_chatter_frames();
    let [bg_frame] = frames
        .iter()
        .filter(|frame| frame.contains(r#""method":"_x.ai/task_backgrounded""#))
        .collect::<Vec<_>>()[..]
    else {
        panic!("the capture holds one task_backgrounded frame");
    };
    let [done_frame] = frames
        .iter()
        .filter(|frame| frame.contains(r#""method":"_x.ai/task_completed""#))
        .collect::<Vec<_>>()[..]
    else {
        panic!("the capture holds one task_completed frame");
    };
    let mut parser = started_acp_drive();
    let opened = parser.feed_line(&text_chunk_line("Hel"));
    assert_eq!(agent_texts(&opened), [("Hel", Some(false))]);

    assert!(parser.feed_line(bg_frame).is_empty());
    assert!(parser.feed_line(done_frame).is_empty());

    let closed = parser.feed_line(&text_chunk_line("lo"));
    assert_eq!(agent_texts(&closed), [("lo", Some(false))]);
    let settled = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":100}}}}"#,
    );
    assert_eq!(final_texts(&settled), ["Hello"]);
    assert!(parser.turn_over());

    assert!(parser.feed_line(done_frame).is_empty());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("Hello"));
}

#[test]
fn a_live_shell_turn_with_status_chatter_degrades_nothing() {
    let run = drive_capture(
        &watched_spec(None),
        "shell-turn-status-chatter.jsonl",
        &[],
        true,
    );

    assert_eq!(run.fed, run.total);
    let degraded: Vec<&str> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::Log(log)
                if log.level == "warn"
                    && !log.message.contains("grok watched toolset diverges") =>
            {
                Some(log.message.as_str())
            }
            _ => None,
        })
        .collect();
    assert!(degraded.is_empty(), "no frame degrades: {degraded:?}");
    assert_eq!(
        final_texts(&run.events),
        ["Running the requested shell command.", "done"]
    );
    assert_eq!(started_tools(&run.events), ["bash"]);
    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a0f928-05f2-76a1-8bc6-aff3093a0d93")
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("done"));
}

#[test]
fn an_mcp_elicitation_request_is_answered_cancel() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":7,"method":"_x.ai/mcp/elicit","params":{"sessionId":"s-1","serverName":"forms","message":"Pick a branch","requestedSchema":{"type":"object","properties":{"branch":{"type":"string"}}}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log, got {events:?}");
    };
    assert_eq!(log.level, "info");
    let replies = reply_frames(&parser.take_stdin());
    assert_eq!(
        replies,
        [serde_json::json!({"jsonrpc": "2.0", "id": 7, "result": {"outcome": "cancel"}})]
    );
    assert!(!parser.turn_over(), "the reply never settles the turn");
}

#[test]
fn the_flag_bound_handshake_sends_no_model_pin() {
    // The model and effort ride the agent flags alone: session/new
    // reports them bound, and the drive issues no set_model.
    let run = drive_capture(
        &watched_spec(None),
        "handshake-flags-vs-meta.jsonl",
        &[],
        false,
    );

    assert_eq!(run.fed, run.total);
    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a02121-a252-78b1-b1f0-9de0dd232077")
    );
    assert!(
        !run.stdin.iter().any(|f| f.contains("session/set_model")),
        "the argv is the one model channel: {:?}",
        run.stdin
    );
    assert!(run.stdin.iter().any(|f| f.contains("\"session/prompt\"")));
    assert!(
        run.events.iter().all(|e| matches!(e, Event::Log(_))),
        "the handshake maps nothing typed: {:?}",
        run.events
    );
    assert_eq!(run.outcome.end, None, "no turn ran");
}

#[test]
fn a_session_new_meta_model_stays_ignored_and_nothing_chases_it() {
    // The capture's session/new carried a _meta model pin the engine
    // ignored: the session came up on the process default grok-4.6
    // and the turn ran and settled there. The drive sends no _meta
    // model, issues no set_model on a fresh session, and no
    // model_changed ever fires at session start.
    let run = drive_capture(
        &watched_spec(None),
        "handshake-meta-model-ignored.jsonl",
        &[(10, 4)],
        false,
    );

    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("01a02121-d32b-7710-8186-ed43e59c9776")
    );
    assert!(
        !run.stdin.iter().any(|f| f.contains("session/set_model")),
        "the argv is the one model channel: {:?}",
        run.stdin
    );
    assert!(
        !log_messages(&run.events)
            .iter()
            .any(|m| m.contains("model_changed")),
        "no model_changed fires at session start"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("ok"));
    assert_eq!(folded(&run.outcome), (12_213, 25));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.004_177_92).abs() < 1e-12, "{cost}");
    assert_eq!(run.gauge, [12_213]);
}

#[test]
fn model_stops_clear_pending_retries() {
    for (status, kind) in [(429, "rate_limited"), (529, "api")] {
        let retry = serde_json::json!({"jsonrpc":"2.0","method":"_x.ai/session_notification",
            "params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying",
            "attempt":1,"max_retries":15,"reason":format!("API error (status {status}): busy"),
            "error_type":kind}}})
        .to_string();
        let mut parser = started_acp_drive();
        parser.feed_line(&retry);
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{}}"#);
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(StopCause::Unknown));
        assert_eq!((out.rate_limit, out.overload), (None, None));
        for (stop, cause) in [
            ("refusal", StopCause::Refusal),
            ("max_tokens", StopCause::OutputLimit),
            ("end_turn", StopCause::EmptyReply),
        ] {
            let mut parser = started_acp_drive();
            parser.feed_line(&retry);
            parser.feed_line(
                &serde_json::json!({"jsonrpc":"2.0","id":4,"result":{"stopReason":stop}})
                    .to_string(),
            );
            let out = Box::new(parser).finish();
            assert_eq!(out.stop_cause, Some(cause));
            assert_eq!(
                (out.rate_limit, out.overload),
                (None, None),
                "{status} {stop}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn blank_text_with_a_running_task_never_counts_as_an_answer() {
    for blank in ["", " \t"] {
        let mut parser = started_acp_drive();
        parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#);
        parser.feed_line(&text_chunk_line(blank));
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
        assert!(!parser.answer_waiting());
        assert!(parser.on_ceiling().is_none());
        tokio::time::advance(std::time::Duration::from_secs(5)).await;
        parser.on_deadline();
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(StopCause::EmptyReply));
        assert_eq!(out.stopped_commands, None);
    }
}

#[test]
fn retry_state_maps_only_rate_limited_and_clears_on_other_causes() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":15,"reason":"API error (status 429 Too Many Requests): Too many requests for team","error_type":"rate_limited"}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(
        log.message,
        "grok rate limited: API error (status 429 Too Many Requests) (attempt 1 of 15)"
    );
    assert!(!parser.turn_over(), "the signal never classifies");
    let outcome = Box::new(parser).finish();
    assert_eq!((outcome.end, outcome.stop_cause), (None, None));
    assert_eq!(
        outcome.rate_limit,
        Some(ctx::engine::RateLimitSignal {
            reset_unix: None,
            detail: "API error (status 429 Too Many Requests)".to_owned(),
        })
    );

    // Non-rate-limited causes never raise rate_limit, and clear an earlier one.
    let non_rate_causes = [
        r#"{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":50,"reason":"API error (status 500 Internal Server Error): internal","error_type":"api"}"#,
        r#"{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":50,"reason":"API error (status 502 Bad Gateway): bad gateway","error_type":"api"}"#,
        r#"{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":50,"reason":"request error: Connection refused","error_type":"http"}"#,
        r#"{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":3,"reason":"Response stalled; retrying request","error_type":"idle_timeout"}"#,
        r#"{"sessionUpdate":"retry_state","type":"failed","error_type":"api","message":"API error (status 400 Bad Request): bad"}"#,
        r#"{"sessionUpdate":"retry_state","type":"failed","error_type":"auth","message":"Unauthorized (401) from https://api.x.ai/v1/responses: no"}"#,
        r#"{"sessionUpdate":"retry_state","type":"failed","error_type":"context_length","message":"API error (status 400 Bad Request): too long"}"#,
    ];
    for cause in non_rate_causes {
        let mut parser = started_acp_drive();
        let _ = parser.feed_line(
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":15,"reason":"API error (status 429 Too Many Requests): slow","error_type":"rate_limited"}}}"#,
        );
        let line = format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"s-1","update":{cause}}}}}"#
        );
        let events = parser.feed_line(&line);
        assert_eq!(events.len(), 1, "{cause}: {events:?}");
        let outcome = Box::new(parser).finish();
        assert_eq!(
            outcome.rate_limit, None,
            "{cause} must clear prior rate_limit signal"
        );
        assert_eq!(
            outcome.overload, None,
            "{cause} must not set overload signal"
        );
    }

    // 503 and 529 final failures set overload and clear rate_limit.
    for status in [503_u64, 529] {
        let mut parser = started_acp_drive();
        let _ = parser.feed_line(
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":15,"reason":"API error (status 429 Too Many Requests): slow","error_type":"rate_limited"}}}"#,
        );
        let _ = parser.feed_line(&format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"s-1","update":{{"sessionUpdate":"retry_state","type":"failed","error_type":"api","message":"API error (status {status} Overloaded): busy"}}}}}}"#
        ));
        let _ = parser.feed_line(&format!(
            r#"{{"jsonrpc":"2.0","id":4,"error":{{"code":-32603,"message":"Internal error","data":{{"message":"API error (status {status} Overloaded): busy","http_status":{status}}}}}}}"#
        ));
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, Some(TurnEnd::Failed));
        assert_eq!(outcome.rate_limit, None, "mutually exclusive with overload");
        assert!(
            outcome.overload.is_some(),
            "status {status} must raise overload"
        );
    }
}

#[test]
fn acp_auto_compact_completed_maps_to_compaction_and_cached_tokens() {
    let text = fs::read_to_string(common_turn::fixture_path(
        "grok-acp",
        "auto-compact-1.0.116.jsonl",
    ))
    .unwrap();
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    let mut compactions = Vec::new();
    let mut events = Vec::new();
    for line in text.lines() {
        events.extend(parser.feed_line(line));
        let _ = parser.take_stdin();
        compactions.extend(parser.take_compactions());
    }
    assert_eq!(
        compactions,
        [ctx::engine::Compaction {
            tokens_before: 450_022,
            tokens_after: 450_020,
            trigger: None,
        }]
    );
    let warnings: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l)
                if l.level == "warn" && !l.message.contains("grok watched toolset diverges") =>
            {
                Some(l.message.as_str())
            }
            _ => None,
        })
        .collect();
    assert!(
        warnings.is_empty(),
        "1.0.116 compact capture degrades nothing: {warnings:?}"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    let usage = outcome.usage.expect("usage settled");
    assert_eq!(usage.input_tokens, 452_000);
    assert_eq!(usage.cached_input_tokens, Some(113_000));
    assert_eq!(usage.output_tokens, 40);
}

#[derive(serde::Deserialize)]
struct TimedSettleFrame {
    t: f64,
    dir: String,
    frame: serde_json::Value,
}

async fn advance_settle_clock(
    parser: &mut GrokAcpParser,
    start: tokio::time::Instant,
    target: f64,
    events: &mut Vec<Event>,
    settles: &mut usize,
    was_over: &mut bool,
) {
    loop {
        let now_s = start.elapsed().as_secs_f64();
        let target_inst = start + std::time::Duration::from_secs_f64(target);
        if let Some(dl) = parser.deadline()
            && dl <= target_inst
        {
            let now = tokio::time::Instant::now();
            if dl > now {
                tokio::time::advance(dl - now).await;
            }
            events.extend(parser.on_deadline());
            if parser.turn_over() && !*was_over {
                *settles += 1;
                *was_over = true;
            }
            continue;
        }
        if target > now_s {
            tokio::time::advance(std::time::Duration::from_secs_f64(target - now_s)).await;
        }
        break;
    }
}

fn settle_capture(file: &str) -> Vec<TimedSettleFrame> {
    let path = common_turn::fixture_path("grok-acp/settle", file);
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

async fn replay_settle_capture(
    file: &str,
    expect_wake_before_settle: bool,
) -> (TurnOutcome, Vec<Event>, usize, usize) {
    replay_settle_frames(file, &settle_capture(file), expect_wake_before_settle).await
}

async fn replay_settle_frames(
    file: &str,
    entries: &[TimedSettleFrame],
    expect_wake_before_settle: bool,
) -> (TurnOutcome, Vec<Event>, usize, usize) {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    let mut events = Vec::new();
    let mut settles = 0;
    let mut was_over = false;
    let mut wakes_seen = 0;
    let mut cursor = 0.0_f64;
    let start = tokio::time::Instant::now();

    for entry in entries {
        let target = entry.t.max(cursor);
        advance_settle_clock(
            &mut parser,
            start,
            target,
            &mut events,
            &mut settles,
            &mut was_over,
        )
        .await;
        cursor = target;

        if entry.dir == "out" {
            if entry
                .frame
                .get("method")
                .and_then(serde_json::Value::as_str)
                == Some("_x.ai/interject")
            {
                let text = entry.frame["params"]["text"].as_str().unwrap_or("steer");
                assert!(
                    parser.steer_text(text),
                    "{file}: steer in wait must be accepted at t={}",
                    entry.t
                );
                let _ = parser.take_stdin();
            }
            continue;
        }

        let mut frame = entry.frame.clone();
        if frame.get("method").is_none()
            && frame.get("id").and_then(serde_json::Value::as_u64) == Some(101)
        {
            frame["id"] = serde_json::json!(1_000_001);
        }
        if frame.get("method").and_then(serde_json::Value::as_str) == Some("_x.ai/queue/changed")
            && let Some(pid) = frame["params"]
                .get("runningPromptId")
                .and_then(serde_json::Value::as_str)
            && (pid.starts_with("subagent-completed-")
                || pid.starts_with("task-completed-")
                || pid.starts_with("interject-fallback-"))
        {
            if expect_wake_before_settle {
                assert!(
                    !parser.turn_over(),
                    "{file}: settled prematurely before wake {pid} at t={}",
                    entry.t
                );
            }
            if !parser.turn_over() {
                wakes_seen += 1;
            }
        }
        events.extend(parser.feed_line(&frame.to_string()));
        let _ = parser.take_stdin();
        if parser.turn_over() && !was_over {
            settles += 1;
            was_over = true;
        }
    }
    for _ in 0..8 {
        if parser.turn_over() {
            break;
        }
        let Some(dl) = parser.deadline() else {
            break;
        };
        let now = tokio::time::Instant::now();
        if dl > now {
            tokio::time::advance(dl - now).await;
        }
        events.extend(parser.on_deadline());
        if parser.turn_over() && !was_over {
            settles += 1;
            was_over = true;
        }
    }
    assert!(
        parser.turn_over(),
        "{file}: parser never settled after replay"
    );
    (Box::new(parser).finish(), events, settles, wakes_seen)
}

#[tokio::test(start_paused = true)]
async fn settle_captures_replay_without_premature_settles_or_dropped_wakes() {
    for (file, min_wakes, expect_warn) in [
        ("plain-5.jsonl", 2, false),
        ("ties-4.jsonl", 3, false),
        ("steer-5.jsonl", 3, false),
        ("kid-bgshell.jsonl", 2, false),
        ("wake-fail400.jsonl", 1, true),
        ("sh-yield5.jsonl", 1, false),
    ] {
        let (outcome, events, settles, wakes_seen) = replay_settle_capture(file, true).await;
        assert_eq!(settles, 1, "{file}: expected exactly one settle");
        assert!(
            wakes_seen >= min_wakes,
            "{file}: expected at least {min_wakes} wakes before settle, saw {wakes_seen}"
        );
        assert_eq!(
            outcome.end,
            Some(TurnEnd::Completed),
            "{file}: expected Completed outcome"
        );
        let usage = outcome.usage.expect("summed usage");
        assert!(
            usage.input_tokens >= 2000,
            "{file}: expected summed usage across prompt + wakes, got {usage:?}"
        );
        assert!(
            usage.cached_input_tokens.is_some(),
            "{file}: expected cached_input_tokens"
        );
        if expect_warn {
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    Event::Log(l) if l.level == "warn" && l.message.contains("wake turn failed")
                )),
                "{file}: expected wake failure warning, got {events:?}"
            );
            assert!(
                outcome.final_text.is_some(),
                "{file}: wake error must keep the initial answer"
            );
        }
    }

    // sh-5.jsonl runs a 5.1 s requested background command, so the 5 s
    // requested-command deadline fires before its 6.1 s completion and
    // settles once with stopped_commands = 1.
    let (sh5_outcome, _, sh5_settles, sh5_wakes) = replay_settle_capture("sh-5.jsonl", false).await;
    assert_eq!(sh5_settles, 1);
    assert_eq!(sh5_wakes, 0);
    assert_eq!(sh5_outcome.end, Some(TurnEnd::Completed));
    assert_eq!(sh5_outcome.stopped_commands, Some(1));

    // Truncating sh-5 (requested) vs sh-yield5 (timeout) right after id=4
    // verifies the 5 s vs 600 s shell deadlines and stopped_commands count.
    for (file, expected_secs) in [("sh-5.jsonl", 5_u64), ("sh-yield5.jsonl", 600_u64)] {
        let path = common_turn::fixture_path("grok-acp/settle", file);
        let text = fs::read_to_string(path).unwrap();
        let mut parser = GrokAcpParser::new(&watched_spec(None));
        for line in text.lines() {
            let entry: TimedSettleFrame = serde_json::from_str(line).unwrap();
            if entry.dir != "in" {
                continue;
            }
            let _ = parser.feed_line(&entry.frame.to_string());
            let _ = parser.take_stdin();
            if entry.frame.get("id").and_then(serde_json::Value::as_u64) == Some(4) {
                break;
            }
        }
        assert!(
            !parser.turn_over(),
            "{file}: must hold open while shell runs"
        );
        assert!(parser.background_wait(), "{file}: background_wait active");
        assert!(parser.answer_waiting(), "{file}: answer_waiting active");
        let dl = parser.deadline().expect("shell deadline armed");
        let delta = dl.saturating_duration_since(tokio::time::Instant::now());
        assert_eq!(
            delta,
            std::time::Duration::from_secs(expected_secs),
            "{file}: expected {expected_secs}s shell deadline"
        );
        tokio::time::advance(std::time::Duration::from_secs(expected_secs)).await;
        let _ = parser.on_deadline();
        assert!(parser.turn_over(), "{file}: settles when deadline fires");
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, Some(TurnEnd::Completed));
        assert_eq!(outcome.stopped_commands, Some(1));
    }
}

/// A wake that fails after it streamed some text leaves the answer before it
/// as the last final message.
#[tokio::test(start_paused = true)]
async fn a_failed_wake_leaves_the_answer_as_the_last_final_text() {
    for stop_reason in [
        "error",
        "rate_limit",
        "max_tokens",
        "refusal",
        "max_turn_requests",
        "other",
    ] {
        let file = "wake-fail400.jsonl";
        let mut entries = settle_capture(file);
        let failed = entries
            .iter()
            .rposition(|e| e.frame["params"]["update"]["sessionUpdate"] == "turn_completed")
            .unwrap();
        assert_eq!(
            entries[failed].frame["params"]["update"]["stop_reason"],
            "error"
        );
        entries[failed].frame["params"]["update"]["stop_reason"] = stop_reason.into();
        let partial = TimedSettleFrame {
            t: entries[failed].t,
            dir: "in".to_owned(),
            frame: serde_json::json!({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": entries[failed].frame["params"]["sessionId"],
                "update": {"sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "I will now"}}}}),
        };
        entries.insert(failed, partial);
        entries.insert(
            failed + 1,
            TimedSettleFrame {
                t: entries[failed].t,
                dir: "in".to_owned(),
                frame: serde_json::json!({"jsonrpc":"2.0","method":"session/update","params":{
                    "sessionId":entries[failed].frame["params"]["sessionId"],
                    "update":{"sessionUpdate":"tool_call","toolCallId":"c","title":"read_file"}}}),
            },
        );
        let (outcome, events, ..) = replay_settle_frames(file, &entries, true).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{stop_reason}");
        assert_eq!((outcome.rate_limit, outcome.overload), (None, None));
        assert_eq!(
            outcome.final_text.as_deref(),
            Some("THE ANSWER"),
            "{stop_reason}"
        );
        let last = events.iter().rev().find_map(|e| match e {
            Event::AgentText(t) if t.r#final == Some(true) => Some(t.text.as_str()),
            _ => None,
        });
        assert_eq!(last, Some("THE ANSWER"), "{stop_reason}");
    }
}

const FALLBACK_START: &str = r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-1","runningText":"again"}}"#;

fn fallback_turn(prompt_answered: bool) -> GrokAcpParser {
    let mut parser = started_acp_drive();
    parser.feed_line(&text_chunk_line("THE ANSWER"));
    assert!(parser.steer_text("again"));
    parser.take_stdin();
    parser.feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#);
    if prompt_answered {
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    }
    parser.feed_line(FALLBACK_START);
    parser
}

fn fallback_end(stop: &str, error: serde_json::Value) -> String {
    turn_end(Some("interject-fallback-1"), stop, error)
}

fn turn_end(prompt: Option<&str>, stop: &str, error: serde_json::Value) -> String {
    let mut update = serde_json::json!({"sessionUpdate":"turn_completed","stop_reason":stop,
        "usage":{"inputTokens":10,"outputTokens":2}});
    if let Some(id) = prompt {
        update["prompt_id"] = id.into();
    }
    if !error.is_null() {
        update["error"] = error;
    }
    serde_json::json!({"jsonrpc":"2.0","method":"_x.ai/session_notification",
        "params":{"sessionId":"s-1","update":update}})
    .to_string()
}

#[test]
fn duplicate_fallback_completion_before_the_prompt_result_counts_once() {
    let mut parser = fallback_turn(false);
    parser.feed_line(&text_chunk_line("second"));
    let done = fallback_end("end_turn", serde_json::Value::Null);
    assert_eq!(final_texts(&parser.feed_line(&done)), ["second"]);
    parser.feed_line(&done);
    assert!(!parser.turn_over());
    parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":100,"outputTokens":20}}}}"#);
    assert!(parser.turn_over());
    let out = Box::new(parser).finish();
    assert_eq!(
        (out.stop_cause, folded(&out)),
        (Some(StopCause::Completed), (110, 22))
    );
}

#[test]
fn duplicate_fallback_completion_while_a_task_runs_counts_once() {
    let mut parser = fallback_turn(true);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#);
    parser.feed_line(&text_chunk_line("second"));
    let done = fallback_end("end_turn", serde_json::Value::Null);
    assert_eq!(final_texts(&parser.feed_line(&done)), ["second"]);
    assert!(!parser.turn_over());
    parser.feed_line(&done);
    parser.feed_line(FALLBACK_START);
    parser.feed_line(&done);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":false}}"#);
    assert!(parser.turn_over());
    let out = Box::new(parser).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(
        (out.stop_cause, folded(&out)),
        (Some(StopCause::Completed), (10, 2))
    );
}

#[test]
fn a_wake_error_does_not_inherit_the_initial_prompts_rate_limit() {
    let mut parser = started_acp_drive();
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","error_type":"rate_limited","reason":"API error (status 429): slow"}}}"#);
    parser.feed_line(&turn_end(Some("p-1"), "end_turn", serde_json::Value::Null));
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":true}}"#);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"task-completed-sh-1"}}"#);
    parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    assert!(!parser.turn_over());
    parser.feed_line(&turn_end(
        Some("task-completed-sh-1"),
        "error",
        serde_json::Value::Null,
    ));
    assert!(parser.turn_over());
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::Error));
    assert_eq!((out.rate_limit, out.overload), (None, None));
}

#[test]
fn running_fallback_faults_survive_only_a_successful_prompt_result() {
    for (stop, cause) in [
        ("max_tokens", StopCause::OutputLimit),
        ("end_turn", StopCause::Error),
    ] {
        let faults = [429, 529].map(|status| {
            let mut parser = fallback_turn(false);
            parser.feed_line(
                &serde_json::json!({"jsonrpc":"2.0","method":"_x.ai/session_notification",
                    "params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state",
                        "type":"failed","is_rate_limited":status == 429,
                        "message":format!("API error (status {status}): busy")}}})
                .to_string(),
            );
            parser.feed_line(
                &serde_json::json!({"jsonrpc":"2.0","id":4,"result":{"stopReason":stop}})
                    .to_string(),
            );
            assert_eq!(parser.turn_over(), stop == "max_tokens");
            parser.feed_line(&fallback_end("error", serde_json::Value::Null));
            let out = Box::new(parser).finish();
            assert_eq!(out.stop_cause, Some(cause));
            (out.rate_limit.is_some(), out.overload.is_some())
        });
        let keep = stop == "end_turn";
        assert_eq!(faults, [(keep, false), (false, keep)]);
    }
}

#[test]
fn a_fallback_without_a_completion_id_still_fails_the_turn() {
    let mut parser = fallback_turn(true);
    parser.feed_line(&turn_end(None, "error", serde_json::Value::Null));
    assert_eq!(parser.unconfirmed_steers(), [0]);
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::Error));
}

#[test]
fn a_fallback_without_a_completion_id_still_confirms_the_steer() {
    let mut parser = fallback_turn(true);
    parser.feed_line(&text_chunk_line("second"));
    parser.feed_line(&turn_end(None, "end_turn", serde_json::Value::Null));
    assert!(parser.unconfirmed_steers().is_empty());
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::Completed));
    assert_eq!(out.final_text.as_deref(), Some("second"));
}

#[test]
fn a_stray_completion_without_a_running_prompt_adds_no_usage() {
    let mut parser = fallback_turn(false);
    parser.feed_line(&text_chunk_line("second"));
    parser.feed_line(&fallback_end("end_turn", serde_json::Value::Null));
    let stray = turn_end(None, "end_turn", serde_json::Value::Null);
    let events = parser.feed_line(&stray);
    parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    let out = Box::new(parser).finish();
    assert_eq!(folded(&out), (10, 2));
    assert!(events.is_empty());
    assert_eq!(out.stop_cause, Some(StopCause::Completed));
}

#[test]
fn a_wake_publishes_its_final_messages_together_only_on_success() {
    for stop in ["end_turn", "error"] {
        let mut parser = fallback_turn(true);
        let mut live = Vec::new();
        for (text, update) in [
            (
                "first",
                serde_json::json!({"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"thinking"}}),
            ),
            (
                "second",
                serde_json::json!({"sessionUpdate":"tool_call","toolCallId":"c","title":"read_file"}),
            ),
            (
                "third",
                serde_json::json!({"sessionUpdate":"tool_call_update","toolCallId":"c","status":"completed"}),
            ),
            (
                "fourth",
                serde_json::json!({"sessionUpdate":"response_completed","usage":{"output_tokens":2}}),
            ),
        ] {
            live.extend(parser.feed_line(&text_chunk_line(text)));
            live.extend(
                parser.feed_line(
                    &serde_json::json!({"jsonrpc":"2.0","method":"session/update",
                    "params":{"sessionId":"s-1","update":update}})
                    .to_string(),
                ),
            );
        }
        live.extend(parser.feed_line(&text_chunk_line("last")));
        assert!(final_texts(&live).is_empty());
        assert_eq!(agent_texts(&live).len(), 5);
        assert!(live.iter().any(|e| matches!(e, Event::AgentReasoning(_))));
        assert!(live.iter().any(|e| matches!(e, Event::ToolStarted(_))));
        assert!(live.iter().any(|e| matches!(e, Event::ToolFinished(_))));
        let events = parser.feed_line(&fallback_end(stop, serde_json::Value::Null));
        let out = Box::new(parser).finish();
        if stop == "end_turn" {
            assert_eq!(
                final_texts(&events),
                ["first", "second", "third", "fourth", "last"]
            );
            assert_eq!(out.final_text.as_deref(), Some("last"));
        } else {
            assert!(final_texts(&events).is_empty());
            assert_eq!(out.final_text.as_deref(), Some("THE ANSWER"));
        }
    }
}

#[test]
fn a_long_wake_keeps_the_latest_final_text_and_streams_every_delta() {
    let mut parser = fallback_turn(true);
    for index in 0..6 {
        let text = index.to_string().repeat(1024 * 1024);
        let events = parser.feed_line(&text_chunk_line(&text));
        assert_eq!(agent_texts(&events), [(text.as_str(), Some(false))]);
        let events = parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"output_tokens":2}}}}"#);
        assert!(final_texts(&events).is_empty());
    }
    let events = parser.feed_line(&fallback_end("end_turn", serde_json::Value::Null));
    let finals = final_texts(&events);
    assert!(finals.len() < 6);
    assert_eq!(
        finals.last().copied(),
        Some("5".repeat(1024 * 1024).as_str())
    );
    assert_eq!(
        Box::new(parser).finish().final_text.as_deref(),
        finals.last().copied()
    );
}

#[test]
fn a_failed_fallback_keeps_only_terminal_provider_limits() {
    for status in [429, 503, 529, 400] {
        let mut parser = fallback_turn(true);
        parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"failed","error_type":"rate_limited","message":"too many requests"}}}"#);
        let error = serde_json::json!({"message":"failed","data":{"http_status":status}});
        parser.feed_line(&fallback_end("error", error));
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(StopCause::Error));
        assert_eq!(out.rate_limit.is_some(), status == 429, "{status}");
        assert_eq!(
            out.overload.is_some(),
            matches!(status, 503 | 529),
            "{status}"
        );
    }
    let mut parser = fallback_turn(true);
    parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"failed","error_type":"rate_limited","message":"too many requests"}}}"#);
    parser.feed_line(&fallback_end("error", serde_json::Value::Null));
    assert!(Box::new(parser).finish().rate_limit.is_some());

    let mut parser = fallback_turn(true);
    parser.feed_line(&fallback_end("rate_limit", serde_json::Value::Null));
    assert!(Box::new(parser).finish().rate_limit.is_some());
}

#[test]
fn a_failed_fallback_reads_inline_provider_status_without_a_structured_code() {
    for status in [429, 503, 529, 400] {
        let mut parser = fallback_turn(true);
        let error = serde_json::json!({"message":format!("API error (status {status}): failed")});
        parser.feed_line(&fallback_end("error", error));
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(StopCause::Error));
        assert_eq!(out.rate_limit.is_some(), status == 429, "{status}");
        assert_eq!(
            out.overload.is_some(),
            matches!(status, 503 | 529),
            "{status}"
        );
    }
}

#[test]
fn a_failed_fallback_waits_for_prompt_usage_and_stop() {
    for (stop, cause) in [
        ("end_turn", StopCause::Error),
        ("max_tokens", StopCause::OutputLimit),
    ] {
        let mut parser = fallback_turn(false);
        let error = serde_json::json!({"message":"busy","data":{"http_status":529}});
        let failed = fallback_end("error", error);
        parser.feed_line(&failed);
        assert!(!parser.turn_over());
        parser.feed_line(&failed);
        parser.feed_line(&text_chunk_line("late"));
        assert!(!parser.turn_over());
        parser.feed_line(
            &serde_json::json!({"jsonrpc":"2.0","id":4,"result":{"stopReason":stop,
                "_meta":{"usage":{"inputTokens":100,"outputTokens":20}}}})
            .to_string(),
        );
        assert!(parser.turn_over());
        let out = Box::new(parser).finish();
        assert_eq!(folded(&out), (110, 22));
        assert_eq!(out.end, Some(TurnEnd::Failed));
        assert_eq!(out.stop_cause, Some(cause));
        assert_eq!(out.overload.is_some(), stop == "end_turn");
        assert_eq!(out.final_text.as_deref(), Some("THE ANSWER"));
    }
}

#[test]
fn a_tool_call_consumes_the_steer_even_if_the_fallback_fails() {
    let mut parser = fallback_turn(true);
    parser.feed_line(&text_chunk_line("partial"));
    let events = parser.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call","toolCallId":"c","title":"write_file"}}}"#);
    assert!(events.iter().any(|e| matches!(e, Event::ToolStarted(_))));
    assert!(parser.unconfirmed_steers().is_empty());
    parser.feed_line(&fallback_end("error", serde_json::Value::Null));
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::Error));
    assert_eq!(out.final_text.as_deref(), Some("THE ANSWER"));
}

#[test]
fn a_failed_fallback_confirms_only_a_consumed_steer_and_keeps_partial_text_out() {
    for (stop, cause) in [
        ("max_tokens", StopCause::OutputLimit),
        ("refusal", StopCause::Refusal),
        ("max_turn_requests", StopCause::MaxTurns),
        ("other", StopCause::Unknown),
        ("end_turn", StopCause::EmptyReply),
    ] {
        let mut parser = fallback_turn(true);
        if stop != "end_turn" {
            parser.feed_line(&text_chunk_line("partial"));
            let events = parser.feed_line(r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"output_tokens":2}}}}"#);
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, Event::AgentText(t) if t.r#final == Some(true)))
            );
        }
        parser.feed_line(&fallback_end(stop, serde_json::Value::Null));
        assert!(parser.turn_over());
        if stop == "end_turn" {
            assert_eq!(parser.unconfirmed_steers(), [0]);
        } else {
            assert!(parser.unconfirmed_steers().is_empty());
        }
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(TurnEnd::Failed), Some(cause))
        );
        assert_eq!(out.final_text.as_deref(), Some("THE ANSWER"));
    }
}

#[test]
fn an_interjection_echo_is_consumed_as_drive_bookkeeping() {
    let mut parser = started_acp_drive();
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"switch to the other file"}}"#
            )
            .is_empty(),
        "ctx authored the text; the echo maps nothing"
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    let out = Box::new(parser).finish();
    assert_eq!(
        (out.end, out.stop_cause),
        (Some(TurnEnd::Failed), Some(StopCause::EmptyReply))
    );
}

#[test]
fn an_announced_usage_disagreeing_with_the_result_logs_and_the_result_wins() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"end_turn","usage":{"inputTokens":100,"outputTokens":1}}}}"#,
    );
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":9188,"outputTokens":19,"costUsdTicks":62126160}}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one mismatch warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("the result wins"), "{}", log.message);
    let outcome = Box::new(parser).finish();
    assert_eq!(folded(&outcome), (9188, 19), "the result's figures settle");
}

#[test]
fn unknown_drive_frames_degrade_to_log() {
    let mut parser = started_acp_drive();
    for line in [
        r#"{"jsonrpc":"2.0","method":"_x.ai/unmapped/update","params":{"tips":null}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"plan","entries":[]}}}"#,
        "not json at all",
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
    }
    parser.feed_line(&text_chunk_line("done"));
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    assert_eq!(
        Box::new(parser).finish().end,
        Some(TurnEnd::Completed),
        "degraded frames never fail a turn the engine settles"
    );
}

/// The `agent.text`-free log messages of a run's events.
fn log_messages(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(log) => Some(log.message.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_steer_before_the_prompt_send_falls_back_to_the_queue() {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    assert!(!parser.steer_text("early"));
    assert!(!parser.steer(1, "early"));
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let _ = parser.take_stdin();
    assert!(!parser.steer_text("still early"), "no prompt sent yet");
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#);
    assert!(parser.steer_text("now"), "the prompt send opens the gate");
    let frames = parser.take_stdin();
    let [prompt, interject] = frames.as_slice() else {
        panic!("expected the prompt then the interject, got {frames:?}");
    };
    assert!(prompt.contains("\"session/prompt\""));
    let interject: serde_json::Value = serde_json::from_str(interject).unwrap();
    assert_eq!(interject["method"], "_x.ai/interject");
    assert_eq!(interject["id"], 1_000_001);
    assert_eq!(interject["params"]["sessionId"], "s-1");
    assert_eq!(interject["params"]["text"], "now");
}

#[test]
fn a_ladder_step_rides_interject_and_the_queued_ack_marks_it_steered() {
    let mut parser = started_acp_drive();
    assert!(parser.steer(3, "wrap up"));
    let frames = parser.take_stdin();
    let [frame] = frames.as_slice() else {
        panic!("expected one interject, got {frames:?}");
    };
    let frame: serde_json::Value = serde_json::from_str(frame).unwrap();
    assert_eq!(frame["method"], "_x.ai/interject");
    assert_eq!(frame["id"], 103, "the step numbers its own request id");
    assert_eq!(frame["params"]["sessionId"], "s-1");
    assert_eq!(frame["params"]["text"], "wrap up");
    assert_eq!(parser.steered(), 0, "steered only once the engine acks");
    assert!(
        parser
            .feed_line(r#"{"jsonrpc":"2.0","id":103,"result":{"result":{"status":"queued"}}}"#)
            .is_empty(),
        "the double-nested queued ack is consumed"
    );
    assert_eq!(parser.steered(), 3);
}

#[test]
fn the_gate_closes_at_the_first_terminal_announcement_and_logs_undelivered() {
    // turn_completed closes the gate: the steer no model call followed
    // is logged undelivered, and later steers refuse.
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("too late to drain"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"end_turn"}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one undelivered warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("undelivered") && log.message.contains("injected text"),
        "{}",
        log.message
    );
    assert!(!parser.steer_text("after close"));
    assert!(!parser.steer(1, "after close"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !log_messages(&events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "the close logged each steer once: {events:?}"
    );

    // prompt_complete alone closes it too.
    let mut parser = started_acp_drive();
    assert!(parser.steer(2, "step"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/prompt_complete","params":{"sessionId":"s-1","promptId":"p-1","stopReason":"end_turn","agentResult":null}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one undelivered warning, got {events:?}");
    };
    assert!(
        log.message.contains("undelivered") && log.message.contains("ladder step 2"),
        "{}",
        log.message
    );
    assert!(!parser.steer_text("after close"));
    assert_eq!(
        parser.steered(),
        2,
        "the log is the whole record; the boundary fallback stays off"
    );

    // And the result, when it lands first.
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("never drained"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    assert!(
        log_messages(&events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "the settle closes an open gate: {events:?}"
    );
}

#[test]
fn a_steer_a_model_call_follows_counts_delivered() {
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("focus"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"focus"}}"#,
    );
    // First response_completed finishes the initial in-flight model call; the
    // second model call consumes and confirms the interjection.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":8000,"output_tokens":20,"cache_read_input_tokens":100}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":9000,"output_tokens":20,"cache_read_input_tokens":100}}}}"#,
    );
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"end_turn"}}}"#,
    );
    assert!(
        !log_messages(&events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "a completed model call consumed the interjection: {events:?}"
    );
}

#[test]
fn a_rejected_interject_logs_and_leaves_the_step_unacknowledged() {
    let mut parser = started_acp_drive();
    assert!(parser.steer(2, "step"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32601,"message":"Method not found"}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one rejection warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("interject rejected"),
        "{}",
        log.message
    );
    assert_eq!(parser.steered(), 0, "the step re-delivers at the boundary");
    parser.feed_line(&text_chunk_line("done"));
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","stop_reason":"end_turn"}}}"#,
    );
    assert!(
        !log_messages(&events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "a refused interject was never in flight: {events:?}"
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    assert_eq!(
        Box::new(parser).finish().end,
        Some(TurnEnd::Completed),
        "the rejection never fails the turn"
    );
}

#[test]
fn an_interrupt_sends_the_cancel_notification_and_never_answers_an_ask() {
    let mut parser = started_acp_drive();
    // An outstanding native ask parks the engine turn; the drive
    // leaves the request unanswered.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/ask_user_question","params":{"sessionId":"s-1","toolCallId":"tc-1","questions":[{"question":"Proceed?","options":[],"multiSelect":false}]}}"#,
    );
    assert!(
        parser.take_stdin().is_empty(),
        "no answer for the parked ask"
    );
    assert!(parser.interrupt());
    let frames = parser.take_stdin();
    let [cancel] = frames.as_slice() else {
        panic!("expected the cancel alone, got {frames:?}");
    };
    let cancel: serde_json::Value = serde_json::from_str(cancel).unwrap();
    assert_eq!(
        cancel,
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": "s-1"},
        }),
        "a notification - no id - with no answer riding along"
    );
    // Repeats fire without checking turn state; the engine treats
    // cancels as idempotent.
    assert!(parser.interrupt());
    assert!(parser.interrupt());
    assert_eq!(parser.take_stdin().len(), 2);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled","_meta":{"cancellationCategory":"MidTurnAbort","usage":{"inputTokens":9000,"outputTokens":20,"costUsdTicks":100}}}}"#,
    );
    assert!(parser.turn_over());
    assert!(
        !parser.interrupt(),
        "a settled turn ends through the caller"
    );
    assert!(
        !parser.expire_question("tc-1.0"),
        "the terminal set dropped the outstanding record"
    );
    assert!(parser.take_stdin().is_empty());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));
}

#[test]
fn a_child_sessions_interaction_resolved_closes_the_childs_ask() {
    let mut parser = started_acp_drive();
    // A child's ask rides the parent pipe under the child's own
    // sessionId; the surfaced form carries the child's node key.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/ask_user_question","params":{"sessionId":"s-child","toolCallId":"tc-child","questions":[{"question":"Proceed?","options":[],"multiSelect":false}]}}"#,
    );
    let questions = parser.take_questions();
    let [question] = questions.as_slice() else {
        panic!("expected the child's ask alone, got {questions:?}");
    };
    assert_eq!(question.id, "tc-child.0");
    assert_eq!(question.node.as_deref(), Some("s-child"));
    // The close rides the child's sessionId too: the record drops
    // before the foreign-session consumption skips the frame.
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-child","update":{"sessionUpdate":"interaction_resolved","tool_call_id":"tc-child"}}}"#,
    );
    assert!(
        events.is_empty(),
        "a child frame is consumed untyped: {events:?}"
    );
    assert_eq!(parser.take_closed_questions(), ["tc-child.0"]);
    assert!(parser.take_closed_questions().is_empty(), "reported once");
    assert!(
        !parser.answer_question("tc-child.0", &serde_json::json!({"Proceed?": "yes"})),
        "a resolution after the close targets a dead id"
    );
    assert!(
        parser.take_stdin().is_empty(),
        "nothing answers a closed request"
    );
}

#[test]
fn a_closed_ask_reports_only_its_unanswered_entries() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/ask_user_question","params":{"sessionId":"s-1","toolCallId":"tc-1","questions":[{"question":"First?","options":[]},{"question":"Second?","options":[]}]}}"#,
    );
    assert_eq!(parser.take_questions().len(), 2);
    assert!(parser.answer_question("tc-1.0", &serde_json::json!({"First?": {"text": "yes"}})));
    let resolved = |call: &str| {
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"s-1","update":{{"sessionUpdate":"interaction_resolved","tool_call_id":"{call}"}}}}}}"#
        )
    };
    let _ = parser.feed_line(&resolved("tc-other"));
    assert!(parser.take_closed_questions().is_empty());
    let _ = parser.feed_line(&resolved("tc-1"));
    assert_eq!(parser.take_closed_questions(), ["tc-1.1"]);
}

#[test]
fn an_interrupt_before_a_session_binds_falls_back_to_termination() {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    assert!(!parser.interrupt());
    assert!(parser.take_stdin().is_empty());
}

#[test]
fn model_auto_switched_degrades_to_log() {
    let mut parser = started_acp_drive();
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"model_auto_switched","model_id":"grok-4.6"}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("model_auto_switched"),
        "{}",
        log.message
    );
}

#[test]
fn a_mid_turn_steer_rides_interject_and_drains_at_the_next_model_call() {
    // The capture's ack answers id 101; ladder step 1 rides
    // STEER_ID_BASE + 1, so the ack maps without an id entry.
    let run = drive_capture_calling(
        &watched_spec(None),
        "interject-midturn.jsonl",
        &[(100, 2), (10, 4)],
        false,
        &[(
            70,
            DriveCall::Steer(1, "stop counting and reply exactly: interjected"),
        )],
    );

    assert_eq!(run.calls, [Some(true)], "the steer fired and was accepted");
    let interjects: Vec<serde_json::Value> = run
        .stdin
        .iter()
        .filter(|f| f.contains("_x.ai/interject"))
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    let [interject] = interjects.as_slice() else {
        panic!("expected one interject, got {:?}", run.stdin);
    };
    assert_eq!(interject["id"], 101);
    assert_eq!(
        interject["params"]["sessionId"],
        "01a02139-7289-7393-a9a6-2ea02e82ba66"
    );
    let logs = log_messages(&run.events);
    assert!(
        !logs.iter().any(|m| m.contains("\"id\":101")),
        "the queued ack is consumed, not degraded"
    );
    assert!(
        !logs.iter().any(|m| m.contains("session/interjection")),
        "the echo is drive bookkeeping"
    );
    assert!(
        !logs.iter().any(|m| m.contains("undelivered")),
        "the model call after the tool result drained it"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("interjected"));
    assert_eq!(folded(&run.outcome), (22_745, 160));
}

#[test]
fn double_interjects_ride_in_order_and_the_cancel_race_stays_outside() {
    let turn = watched_spec(None);
    let ids = [(100, 2), (12, 4)];
    let calls = [
        (69, DriveCall::Steer(1, "also remember the word plum")),
        (71, DriveCall::Steer(2, "stop counting and reply")),
    ];
    let run = drive_capture_calling(
        &turn,
        "interject-double-then-cancel.jsonl",
        &ids,
        false,
        &calls,
    );

    assert_eq!(
        run.calls,
        [Some(true), Some(true)],
        "both steers fired and were accepted"
    );
    let steer_ids: Vec<u64> = run
        .stdin
        .iter()
        .filter(|f| f.contains("_x.ai/interject"))
        .map(|f| {
            serde_json::from_str::<serde_json::Value>(f).unwrap()["id"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(steer_ids, [101, 102], "both queued, in send order");
    assert!(
        !log_messages(&run.events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "the drain model call followed both"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&run.outcome), (22_788, 181));
    assert!(
        run.fed < run.total,
        "the interject-vs-cancel session follows"
    );

    // Feeding to stream end crosses into the capture's second session -
    // its interjection echo, MidTurnAbort terminal set, and result are
    // foreign or post-settle and never reopen the turn.
    let through = drive_capture_calling(
        &turn,
        "interject-double-then-cancel.jsonl",
        &ids,
        true,
        &calls,
    );
    assert_eq!(through.calls, [Some(true), Some(true)]);
    assert_eq!(through.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&through.outcome), (22_788, 181));
}

#[test]
fn steers_outside_a_running_turn_refuse_and_the_gate_holds_at_turn_end() {
    // The capture is the idle-interject fabrication: an interject with
    // no turn running made the engine run a whole model turn under a
    // synthetic prompt id. The drive never sends one - steers refuse
    // before the prompt and after the first terminal announcement.
    let calls = [
        (0, DriveCall::SteerText("before anything")),
        (125, DriveCall::SteerText("after the turn ended")),
    ];
    let run = drive_capture_calling(
        &watched_spec(None),
        "interject-idle-fallback.jsonl",
        &[(100, 2), (11, 4)],
        false,
        &calls,
    );

    assert_eq!(
        run.calls,
        [Some(false), Some(false)],
        "both steers fired and refused"
    );
    assert!(
        !run.stdin.iter().any(|f| f.contains("_x.ai/interject")),
        "a refused steer queues nothing: {:?}",
        run.stdin
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&run.outcome), (11_402, 35));
}

#[test]
fn the_queue_steer_conversion_shape_stays_unreachable_and_degrades() {
    let run = drive_capture(
        &watched_spec(None),
        "queue-steer-mode.jsonl",
        &[(100, 2), (10, 4)],
        false,
    );

    // The engine's steer-mode conversion of a queued prompt answers
    // the queued request cancelled with no category and zero tokens;
    // ctx never queues a second prompt, so the capture's converted
    // response sits outside the drive's id space and degrades.
    let logs = log_messages(&run.events);
    assert!(
        logs.iter().any(|m| m.contains("\"id\":11")),
        "the converted prompt's response degrades: {logs:?}"
    );
    assert!(
        !logs.iter().any(|m| m.contains("session/interjection")),
        "the conversion's interjection echo is consumed"
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&run.outcome), (18_504, 120));
}

#[test]
fn an_interrupt_mid_capture_settles_midturnabort_and_repeats_stay_idempotent() {
    let turn = watched_spec(None);
    let calls = [(40, DriveCall::Interrupt), (42, DriveCall::Interrupt)];
    let run = drive_capture_calling(
        &turn,
        "cancel-repeat-race-idle.jsonl",
        &[(10, 4)],
        false,
        &calls,
    );

    assert_eq!(
        run.calls,
        [Some(true), Some(true)],
        "both interrupts fired and were accepted"
    );
    let cancels: Vec<serde_json::Value> = run
        .stdin
        .iter()
        .filter(|f| f.contains("session/cancel"))
        .map(|f| serde_json::from_str(f).unwrap())
        .collect();
    assert_eq!(cancels.len(), 2, "repeats fire without checking");
    for cancel in &cancels {
        assert_eq!(
            *cancel,
            serde_json::json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": "01a02134-d0d5-7f60-8601-476e823dbbd2"},
            })
        );
    }
    assert!(
        !run.stdin.iter().any(|f| f.contains("outcome")),
        "the pending interaction gets no answer: {:?}",
        run.stdin
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(folded(&run.outcome), (11_256, 63));
    assert!(run.fed < run.total);

    // The capture's idle re-cancels and follow-up turns stay outside
    // the settled turn.
    let through = drive_capture_calling(
        &turn,
        "cancel-repeat-race-idle.jsonl",
        &[(10, 4)],
        true,
        &calls,
    );
    assert_eq!(through.calls, [Some(true), Some(true)]);
    assert_eq!(through.outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(folded(&through.outcome), (11_256, 63));
}

#[tokio::test(start_paused = true)]
async fn shell_deadline_expired_during_owed_wake_settles_after_wake_grace() {
    let mut parser = started_acp_drive();
    parser.feed_line(&text_chunk_line("done"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-2","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!parser.turn_over());
    assert!(parser.background_wait());
    let start = tokio::time::Instant::now();
    assert_eq!(
        parser.deadline(),
        Some(start + std::time::Duration::from_secs(5))
    );

    tokio::time::advance(std::time::Duration::from_millis(4500)).await;
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-2","will_wake":true}}"#,
    );
    assert_eq!(
        parser.deadline(),
        Some(start + std::time::Duration::from_secs(5)),
        "shell deadline arrives before the 1 s wake grace"
    );

    tokio::time::advance(std::time::Duration::from_millis(500)).await;
    let _ = parser.on_deadline();
    assert!(
        !parser.turn_over(),
        "owed wake still holds the turn open until T+5.5s"
    );
    assert_eq!(
        parser.deadline(),
        Some(start + std::time::Duration::from_millis(5500)),
        "wake deadline remains armed after shell deadline expires"
    );

    tokio::time::advance(std::time::Duration::from_millis(500)).await;
    let _ = parser.on_deadline();
    assert!(
        parser.turn_over(),
        "turn settles once wake grace clears owed wakes after shell expiry"
    );
    assert!(parser.deadline().is_none());
    assert!(!parser.background_wait());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(1));
}

#[tokio::test(start_paused = true)]
async fn interrupt_racing_prompt_result_settles_interrupted() {
    // Interrupt while Active, then id=4 arrives with stopReason end_turn
    // before session/cancel is processed.
    let mut parser = started_acp_drive();
    assert!(parser.interrupt());
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    assert!(frames[0].contains("session/cancel"));

    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert!(parser.deadline().is_none());
    assert!(!parser.steer_text("after interrupt"));
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Interrupted));

    // Interrupt while a wake turn is already running ahead of id=4 arms
    // the 2 s cancel deadline and settles interrupted when it expires.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":true}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"subagent-completed-kid-1"}}"#,
    );
    assert!(parser.interrupt());
    let _ = parser.take_stdin();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!parser.turn_over());
    let dl = parser.deadline().expect("cancel deadline armed");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(2)
    );
    tokio::time::advance(std::time::Duration::from_secs(2)).await;
    let _ = parser.on_deadline();
    assert!(parser.turn_over());
    assert!(parser.deadline().is_none());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));
}

#[test]
fn unacknowledged_steer_survives_inflight_response_completed_and_requeues_on_reject() {
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("late steer"));
    let _ = parser.take_stdin();
    // Already-in-flight response_completed arrives before the engine
    // reads or replies to the _x.ai/interject request.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    // Engine then rejects the interject.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":1000001,"error":{"code":-32600,"message":"turn already ended"}}"#,
    );
    assert_eq!(parser.unconfirmed_steers(), vec![0]);

    // Once acknowledged and echoed via `_x.ai/session/interjection` during TTFT
    // of the initial model call, the in-flight response_completed does not
    // confirm it; the next model call's response_completed does.
    let mut acked = started_acp_drive();
    assert!(acked.steer_text("delivered steer"));
    let _ = acked.take_stdin();
    let _ = acked
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = acked.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"delivered steer"}}"#,
    );
    let _ = acked.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    assert_eq!(acked.unconfirmed_steers(), vec![0]);
    let _ = acked.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":12,"cache_read_input_tokens":0}}}}"#,
    );
    assert!(acked.unconfirmed_steers().is_empty());
}

#[test]
fn settling_via_last_background_item_closes_gate_and_drains_pending_steers() {
    // Settling via subagent_finished(will_wake: false).
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/ask_user_question","params":{"sessionId":"s-1","toolCallId":"tc-1","questions":[{"question":"Proceed?","options":[],"multiSelect":false}]}}"#,
    );
    assert!(parser.steer(2, "wrap up"));
    let _ = parser.take_stdin();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!parser.turn_over());
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":false}}}"#,
    );
    assert!(parser.turn_over());
    assert_eq!(parser.steered(), 2);
    assert!(
        log_messages(&events)
            .iter()
            .any(|m| m.contains("grok steer undelivered") && m.contains("ladder step 2")),
        "settling via subagent_finished must drain pending steers: {events:?}"
    );
    assert!(
        !parser.answer_question("tc-1.0", &serde_json::json!({"Proceed?": "yes"})),
        "close_gate drops outstanding asks"
    );

    // Settling via task_completed(will_wake: false).
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    assert!(parser.steer(3, "finish up"));
    let _ = parser.take_stdin();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!parser.turn_over());
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":false}}"#,
    );
    assert!(parser.turn_over());
    assert_eq!(parser.steered(), 3);
    assert!(
        log_messages(&events)
            .iter()
            .any(|m| m.contains("grok steer undelivered") && m.contains("ladder step 3")),
        "settling via task_completed must drain pending steers: {events:?}"
    );
}

#[test]
fn transient_retry_faults_clear_after_model_progress() {
    let retries = [
        (
            "429",
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":15,"reason":"API error (status 429 Too Many Requests): slow","error_type":"rate_limited"}}}"#,
        ),
        (
            "503",
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":15,"reason":"API error (status 503 Service Unavailable): overloaded","error_type":"api"}}}"#,
        ),
    ];
    let progress_frames = [
        ("agent_message_chunk", text_chunk_line("resumed")),
        (
            "agent_thought_chunk",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"thinking"}}}}"#.to_owned(),
        ),
        (
            "tool_call_delta_chunk",
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call_delta_chunk","tool_call_id":"call-1","tool_index":0,"name":"read_file"}}}"#.to_owned(),
        ),
        (
            "tool_call",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call","toolCallId":"call-1","title":"read_file","rawInput":{"path":"a.rs"},"_meta":{"x.ai/tool":{"name":"read_file"}}}}}"#.to_owned(),
        ),
        (
            "response_completed",
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#.to_owned(),
        ),
    ];
    for (fault_name, retry_frame) in retries {
        for (progress_name, progress_frame) in &progress_frames {
            let mut parser = started_acp_drive();
            let _ = parser.feed_line(retry_frame);
            let _ = parser.feed_line(progress_frame);
            let outcome = Box::new(parser).finish();
            assert!(
                outcome.rate_limit.is_none() && outcome.overload.is_none(),
                "{fault_name} followed by {progress_name} must clear transient signals: {outcome:?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn steer_sent_during_running_fallback_or_child_wake_is_not_dropped() {
    // Part 1: steer #2 sent after response_completed of interject-fallback-1
    // is neither confirmed nor wiped by turn_completed(interject-fallback-1).
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.steer_text("first steer"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"first steer"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-1","runningText":"first steer"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":false}}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("reply 1"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    assert!(parser.unconfirmed_steers().is_empty());

    // Steer #2 arrives and is acknowledged before turn_completed(interject-fallback-1).
    assert!(parser.steer_text("second steer"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000002,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-1","stop_reason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "turn must not settle while steer #2 waits for interject-fallback-2"
    );
    assert_eq!(parser.unconfirmed_steers(), vec![1]);
    assert!(parser.deadline().is_some(), "1 s wake grace must be armed");

    // Now interject-fallback-2 runs and completes steer #2.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"second steer"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-2","runningText":"second steer"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("reply 2"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-2","stop_reason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert!(parser.unconfirmed_steers().is_empty());

    // Part 2: steer sent after response_completed of a child wake
    // (subagent-completed-kid-1) holds the 1 s grace until interject-fallback-1
    // starts, and requeues if the turn ends before it starts.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":true}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"subagent-completed-kid-1"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("wake reply"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    assert!(parser.steer_text("after child wake"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"subagent-completed-kid-1","stop_reason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "child wake completion must not drop a queued steer"
    );
    assert_eq!(parser.unconfirmed_steers(), vec![0]);
    let dl = parser.deadline().expect("1 s wake grace armed");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );
    // If no fallback turn ever starts, wake grace settles and keeps steer
    // unconfirmed for requeue.
    tokio::time::advance(std::time::Duration::from_secs(1)).await;
    let _ = parser.on_deadline();
    assert!(parser.turn_over());
    assert_eq!(parser.unconfirmed_steers(), vec![0]);
}

#[test]
fn acknowledged_steer_during_inflight_model_call_is_not_falsely_confirmed() {
    // Case A (TTFT before first chunk): steer acknowledged without
    // `_x.ai/session/interjection` is not confirmed by an in-flight
    // `response_completed`.
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("change direction"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    assert_eq!(
        parser.unconfirmed_steers(),
        vec![0],
        "in-flight response_completed without interjection receipt must not confirm steer"
    );

    // Case B (already streaming chunks): even if `_x.ai/session/interjection`
    // arrives mid-stream, the already-streaming model call's
    // `response_completed` must not confirm it; only the next model call does.
    let mut streaming = started_acp_drive();
    let _ = streaming.feed_line(&text_chunk_line("streaming now"));
    assert!(streaming.steer_text("mid-stream steer"));
    let _ = streaming.take_stdin();
    let _ = streaming
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = streaming.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"mid-stream steer"}}"#,
    );
    let _ = streaming.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    assert_eq!(
        streaming.unconfirmed_steers(),
        vec![0],
        "already-streaming model call did not receive the mid-stream steer"
    );
    // Next model call completes and confirms it.
    let _ = streaming.feed_line(&text_chunk_line("acknowledged steer"));
    let _ = streaming.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":15,"cache_read_input_tokens":0}}}}"#,
    );
    assert!(streaming.unconfirmed_steers().is_empty());
}

#[tokio::test(start_paused = true)]
async fn cross_phase_steer_rejection_preserves_post_answer_wait_steer() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    // Steer A sent during Active.
    assert!(parser.steer_text("steer A"));
    let _ = parser.take_stdin();
    // Enter Answered while kid-1 holds the turn open.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    // Steer B sent during Answered.
    assert!(parser.steer_text("steer B"));
    let _ = parser.take_stdin();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":false}}}"#,
    );
    assert!(!parser.turn_over());
    let deadline_before = parser.deadline().expect("wake deadline armed for steer B");

    // Reject Steer A (sent during Active): must not decrement Steer B's wait.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":1000001,"error":{"code":-32600,"message":"too late"}}"#,
    );
    assert!(!parser.turn_over(), "steer B must still hold turn open");
    assert_eq!(parser.deadline(), Some(deadline_before));
    assert_eq!(parser.unconfirmed_steers(), vec![0, 1]);
}

#[tokio::test(start_paused = true)]
async fn steer_sent_during_initial_completed_holds_turn_open_past_prompt_result() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    // During InitialCompleted: steer sent, then non-waking task finishes before id: 4.
    assert!(parser.steer_text("steer during initial completed"));
    let _ = parser.take_stdin();
    assert!(
        parser.deadline().is_none(),
        "wake deadline must not arm before Answered"
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":false}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "steer sent during InitialCompleted must prevent premature settle on id: 4"
    );
    let dl = parser.deadline().expect("1 s wake grace armed on Answered");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );
}

#[tokio::test(start_paused = true)]
async fn background_tasks_completed_snapshot_ahead_of_task_completed_holds_wake() {
    // Part 1 (ties-4 ordering): sh-1 killed (will_wake: false), then
    // background_tasks([sh-1: killed, sh-2: completed]) arrives before
    // task_completed(sh-2, will_wake: true).
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-2","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":false}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"background_tasks","tasks":[{"task_id":"sh-1","status":"killed"},{"task_id":"sh-2","status":"completed"}]}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "completed snapshot for sh-2 must owe its wake instead of settling prematurely"
    );
    assert!(parser.deadline().is_some());
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-2","will_wake":true}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"task-completed-sh-2"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("sh-2 wake answer"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"task-completed-sh-2","stop_reason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert_eq!(
        Box::new(parser).finish().final_text.as_deref(),
        Some("sh-2 wake answer")
    );

    // Part 2: single-task completed snapshot ahead of task_completed(will_wake: true).
    let mut single = started_acp_drive();
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"background_tasks","tasks":[{"task_id":"sh-1","status":"completed"}]}}}"#,
    );
    assert!(!single.turn_over());
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":true}}"#,
    );
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"task-completed-sh-1"}}"#,
    );
    let _ = single.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"task-completed-sh-1","stop_reason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(single.turn_over());

    // Part 3: non-waking completed snapshot without a wake settles after 1 s WAKE_GRACE.
    let mut non_waking = started_acp_drive();
    non_waking.feed_line(&text_chunk_line("done"));
    let _ = non_waking.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = non_waking.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = non_waking.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = non_waking.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"background_tasks","tasks":[{"task_id":"sh-1","status":"completed"}]}}}"#,
    );
    assert!(!non_waking.turn_over());
    let dl = non_waking.deadline().expect("1 s wake grace armed");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );
    tokio::time::advance(std::time::Duration::from_secs(1)).await;
    let _ = non_waking.on_deadline();
    assert!(non_waking.turn_over());
    assert_eq!(Box::new(non_waking).finish().end, Some(TurnEnd::Completed));
}

#[test]
fn prompt_result_after_wake_start_does_not_truncate_wake_text() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("Initial"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":true}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"task-completed-sh-1"}}"#,
    );
    let mut wake_events = parser.feed_line(&text_chunk_line("Part 1 "));
    // id: 4 lands mid-wake: must not flush the wake's buffered text run.
    wake_events.extend(parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","promptId":"p-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    ));
    wake_events.extend(parser.feed_line(&text_chunk_line("Part 2")));
    wake_events.extend(parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"task-completed-sh-1","stop_reason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    ));
    assert!(parser.turn_over());
    let finals: Vec<&str> = wake_events
        .iter()
        .filter_map(|e| match e {
            Event::AgentText(t) if t.r#final == Some(true) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(finals, vec!["Part 1 Part 2"]);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.final_text.as_deref(), Some("Part 1 Part 2"));
}

#[tokio::test(start_paused = true)]
async fn late_frame_while_answered_idle_restarts_shell_deadline_and_wake_guards_hold() {
    // Late model/tool frames arriving during Answered with running == None
    // must restart the 5 s shell_deadline rather than leaving deadline == None.
    let late_frames = [
        ("agent_message_chunk", text_chunk_line("late text")),
        (
            "agent_thought_chunk",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"late thought"}}}}"#.to_owned(),
        ),
        (
            "tool_call",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call","toolCallId":"call-late","title":"read_file","rawInput":{"path":"a.rs"},"_meta":{"x.ai/tool":{"name":"read_file"}}}}}"#.to_owned(),
        ),
    ];
    for (name, frame) in late_frames {
        let mut parser = started_acp_drive();
        let _ = parser.feed_line(
            r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
        );
        let _ = parser.feed_line(
            r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
        );
        let _ = parser.feed_line(
            r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
        );
        tokio::time::advance(std::time::Duration::from_secs(4)).await;
        let _ = parser.feed_line(&frame);
        let dl = parser
            .deadline()
            .unwrap_or_else(|| panic!("{name}: shell_deadline must restart, not vanish"));
        assert_eq!(
            dl.saturating_duration_since(tokio::time::Instant::now()),
            std::time::Duration::from_secs(5),
            "{name}: expected fresh 5 s shell_deadline"
        );
    }

    // arm_wake_deadline must not arm before Answered or when interrupted.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":true}}}"#,
    );
    assert!(
        parser.deadline().is_none(),
        "owed wake during InitialCompleted must not arm wake_deadline before id: 4"
    );
    assert!(parser.interrupt());
    let _ = parser.take_stdin();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":true}}"#,
    );
    assert!(
        parser.deadline().is_none(),
        "interrupted parser must not arm wake_deadline"
    );
}

#[test]
fn classify_rpc_error_clears_stale_faults_and_detects_inline_overload() {
    // Transient 429 followed by id: 4 JSON-RPC error without http_status clears
    // stale rate_limit rather than misclassifying the fatal error.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"retrying","attempt":1,"max_retries":4,"reason":"API error (status 429 Too Many Requests): slow","error_type":"rate_limited"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32602,"message":"proxy refused connection"}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(
        outcome.rate_limit.is_none() && outcome.overload.is_none(),
        "stale rate_limit must be cleared on unrelated RPC error without http_status: {outcome:?}"
    );

    // Inline 503 error without structured data.http_status raises overload.
    let mut overload_parser = started_acp_drive();
    let _ = overload_parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32000,"message":"API error (status 503 Service Unavailable): backend busy"}}"#,
    );
    let outcome = Box::new(overload_parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.rate_limit.is_none());
    assert!(
        outcome.overload.is_some(),
        "inline 503 without http_status must raise overload: {outcome:?}"
    );
}

#[test]
fn wake_ttft_interjection_is_not_confirmed_by_inflight_wake_response() {
    // Reproduces a steer arriving during a wake turn's TTFT before any chunk:
    // queue/changed starts the wake, the interjection echoes immediately, and
    // the in-flight wake model call finishes before EOF.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":true}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"subagent-completed-kid-1"}}"#,
    );
    // Steer arrives during wake TTFT (before any agent_message_chunk).
    assert!(parser.steer_text("STEERTEXT"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"STEERTEXT"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("wake output without steer"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":150,"output_tokens":12,"cache_read_input_tokens":0}}}}"#,
    );
    // EOF before a follow-up model call sees the steer.
    assert_eq!(
        parser.unconfirmed_steers(),
        vec![0],
        "wake TTFT interjection must remain unconfirmed after the in-flight wake response"
    );
}

#[test]
fn tool_only_response_interjection_is_not_confirmed_by_same_call() {
    // Model call #1 finishes, a tool runs and completes, then model call #2
    // emits only tool_call_delta_chunk (no text/thought chunks). An
    // interjection arriving during tool_call_delta_chunk must not be confirmed
    // by that same model call's response_completed.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call_delta_chunk","tool_call_id":"call-2","tool_index":0,"name":"run_terminal_command"}}}"#,
    );
    assert!(parser.steer_text("tool-only steer"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"tool-only steer"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":15,"cache_read_input_tokens":0}}}}"#,
    );
    assert_eq!(
        parser.unconfirmed_steers(),
        vec![0],
        "interjection during tool_call_delta_chunk must not confirm on that same call"
    );
}

#[test]
fn tool_execution_window_interjection_confirms_on_next_model_call() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call","toolCallId":"call-sleep","title":"run_terminal_command","rawInput":{"command":"sleep 5"},"_meta":{"x.ai/tool":{"name":"run_terminal_command"}}}}}"#,
    );
    // Steer #0 arrives while the tool executes (model call is idle).
    assert!(parser.steer_text("stop sleeping"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"stop sleeping"}}"#,
    );
    // Tool finishes: grok immediately starts the next model call.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"tool_call_update","toolCallId":"call-sleep","status":"completed","content":[{"type":"content","content":{"type":"text","text":""}}],"rawOutput":{"type":"Bash","exit_code":0}}}}"#,
    );
    // Steer #1 arrives after tool completion (during next model call TTFT).
    assert!(parser.steer_text("post-tool ttft steer"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000002,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"post-tool ttft steer"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":140,"output_tokens":15,"cache_read_input_tokens":0}}}}"#,
    );
    // Steer #0 (from tool window) is confirmed; Steer #1 (from TTFT) is not.
    assert_eq!(parser.unconfirmed_steers(), vec![1]);
    // Following model call confirms Steer #1 as well.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":160,"output_tokens":15,"cache_read_input_tokens":0}}}}"#,
    );
    assert!(parser.unconfirmed_steers().is_empty());
}

#[tokio::test(start_paused = true)]
async fn double_idle_interjections_bind_one_per_fallback_turn_by_running_text() {
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    // Two steers arrive while idle in Answered and both echo before fallback-1 starts.
    assert!(parser.steer_text("steer 1"));
    assert!(parser.steer_text("steer 2"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"steer 1"}}"#,
    );
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000002,"result":{"result":{"status":"queued"}}}"#);
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{"sessionId":"s-1","text":"steer 2"}}"#,
    );

    // Fallback turn 1 starts for "steer 1" only.
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-1","runningText":"steer 1"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":10,"tokens_used":10,"output":"done","will_wake":false}}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("reply to steer 1"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-1","stop_reason":"end_turn","usage":{"inputTokens":120,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "steer 2 must remain in wait_steers after interject-fallback-1 finishes"
    );
    assert_eq!(parser.unconfirmed_steers(), vec![1]);
    let dl = parser.deadline().expect("1 s wake grace armed for steer 2");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );

    // Fallback turn 2 starts and completes "steer 2".
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-2","runningText":"steer 2"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("reply to steer 2"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":140,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-2","stop_reason":"end_turn","usage":{"inputTokens":140,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert!(parser.unconfirmed_steers().is_empty());
}

#[tokio::test(start_paused = true)]
async fn active_phase_steer_followed_by_pre_result_fallback_confirms_without_duplicate() {
    // Part 1: active-phase steer acknowledged before turn_completed("p-1")
    // promotes to wait_steers, keeps gate open, confirms via interject-fallback-1,
    // and settles once after fallback completes.
    let mut parser = started_acp_drive();
    assert!(parser.steer_text("check foo"));
    let _ = parser.take_stdin();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    assert!(
        !log_messages(&events)
            .iter()
            .any(|m| m.contains("undelivered")),
        "acknowledged active-phase steer must hold gate open across turn_completed: {events:?}"
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-1","runningText":"check foo"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","promptId":"p-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "id: 4 must not settle while fallback runs"
    );
    let _ = parser.feed_line(&text_chunk_line("checked foo"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-1","stop_reason":"end_turn","usage":{"inputTokens":120,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert!(parser.unconfirmed_steers().is_empty());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));

    // Part 2: unacknowledged active-phase steer where turn_completed closes
    // the gate, yet interject-fallback-1 still starts ahead of id: 4;
    // pending_injects remains decoupled and confirms without duplicate.
    let mut closed_early = started_acp_drive();
    assert!(closed_early.steer_text("check bar"));
    let _ = closed_early.take_stdin();
    let _ = closed_early.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = closed_early.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"interject-fallback-1","runningText":"check bar"}}"#,
    );
    let _ = closed_early.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","promptId":"p-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!closed_early.turn_over());
    let _ = closed_early.feed_line(&text_chunk_line("checked bar"));
    let _ = closed_early.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"response_completed","usage":{"input_tokens":120,"output_tokens":10,"cache_read_input_tokens":0}}}}"#,
    );
    let _ = closed_early.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"interject-fallback-1","stop_reason":"end_turn","usage":{"inputTokens":120,"outputTokens":10,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(closed_early.turn_over());
    assert!(closed_early.unconfirmed_steers().is_empty());

    // Part 3: acknowledged active-phase steer when id: 4 arrives before
    // queue/changed("interject-fallback-1") holds the 1 s WAKE_GRACE.
    let mut grace = started_acp_drive();
    assert!(grace.steer_text("check grace"));
    let _ = grace.take_stdin();
    let _ = grace
        .feed_line(r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#);
    let _ = grace.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = grace.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","promptId":"p-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    assert!(!grace.turn_over());
    let dl = grace.deadline().expect("1 s wake grace armed after id: 4");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );
}

#[tokio::test(start_paused = true)]
async fn background_tasks_failed_snapshot_ahead_of_task_completed_holds_wake() {
    // Part 1: non-zero exit command reported as "failed" in background_tasks
    // ahead of task_completed(will_wake: true) holds WAKE_GRACE and wakes.
    let mut parser = started_acp_drive();
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"background_tasks","tasks":[{"task_id":"sh-1","status":"failed","exit_code":4}]}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "failed task snapshot must owe its wake instead of settling early"
    );
    let dl = parser.deadline().expect("1 s wake grace armed");
    assert_eq!(
        dl.saturating_duration_since(tokio::time::Instant::now()),
        std::time::Duration::from_secs(1)
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":true}}"#,
    );
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{"sessionId":"s-1","entries":[],"runningPromptId":"task-completed-sh-1"}}"#,
    );
    let _ = parser.feed_line(&text_chunk_line("handled exit 4"));
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"task-completed-sh-1","stop_reason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"cachedReadTokens":0,"costUsdTicks":0}}}}"#,
    );
    assert!(parser.turn_over());
    assert_eq!(
        Box::new(parser).finish().final_text.as_deref(),
        Some("handled exit 4")
    );

    // Part 2: task_completed(will_wake: false) clears the owed wake from a
    // prior "failed" snapshot and settles immediately.
    let mut cleared = started_acp_drive();
    cleared.feed_line(&text_chunk_line("done"));
    let _ = cleared.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{"sessionId":"s-1","task_id":"sh-1","background_reason":"requested"}}"#,
    );
    let _ = cleared.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn"}}}"#,
    );
    let _ = cleared.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"s-1","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12,"costUsdTicks":0}}}}"#,
    );
    let _ = cleared.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"background_tasks","tasks":[{"task_id":"sh-1","status":"failed","exit_code":4}]}}}"#,
    );
    assert!(!cleared.turn_over());
    let _ = cleared.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{"sessionId":"s-1","task_id":"sh-1","will_wake":false}}"#,
    );
    assert!(
        cleared.turn_over(),
        "explicit will_wake: false must clear the owed wake and settle immediately"
    );
    assert_eq!(Box::new(cleared).finish().end, Some(TurnEnd::Completed));
}

#[test]
fn fallback_cancellation_obeys_the_prompt_cancellation_categories() {
    for answered in [false, true] {
        for (category, interrupted, cause) in [
            (None, false, StopCause::Unknown),
            (None, true, StopCause::Interrupted),
            (Some("other"), false, StopCause::Unknown),
            (Some("MidTurnAbort"), false, StopCause::Interrupted),
            (Some("PermissionRejected"), false, StopCause::Completed),
        ] {
            let mut parser = fallback_turn(answered);
            if interrupted {
                assert!(parser.interrupt());
            }
            let mut frame: serde_json::Value =
                serde_json::from_str(&fallback_end("cancelled", serde_json::Value::Null)).unwrap();
            if let Some(category) = category {
                frame["params"]["update"]["cancellationCategory"] = category.into();
            }
            parser.feed_line(&frame.to_string());
            if !answered {
                assert!(!parser.turn_over());
                parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":100,"outputTokens":20}}}}"#);
            }
            assert!(parser.turn_over());
            assert_eq!(
                parser.unconfirmed_steers().is_empty(),
                cause == StopCause::Completed
            );
            let out = Box::new(parser).finish();
            assert_eq!(out.stop_cause, Some(cause));
            assert_eq!(folded(&out), if answered { (10, 2) } else { (110, 22) });
        }
    }
}

#[test]
fn eof_keeps_the_failed_fallback_before_the_prompt_result() {
    let mut parser = fallback_turn(false);
    parser.feed_line(&fallback_end("max_tokens", serde_json::Value::Null));
    assert!(!parser.turn_over());
    assert_eq!(parser.unconfirmed_steers(), [0]);
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::OutputLimit));
    assert_eq!(out.end, Some(TurnEnd::Failed));
    assert_eq!(folded(&out), (10, 2));
    assert_eq!(out.final_text.as_deref(), Some("THE ANSWER"));
}

#[test]
fn fallback_stops_during_a_budget_interrupt() {
    for (stop, cause) in [
        ("refusal", StopCause::Refusal),
        ("max_tokens", StopCause::OutputLimit),
        ("max_turn_requests", StopCause::MaxTurns),
        ("other", StopCause::Unknown),
        ("cancelled", StopCause::Interrupted),
    ] {
        let mut parser = fallback_turn(true);
        assert!(parser.interrupt());
        parser.feed_line(&fallback_end(stop, serde_json::Value::Null));
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(cause), "{stop}");
        assert_eq!(folded(&out), (10, 2));
    }
}
