//! The grok adapter seam: turn exec construction, the per-turn prompt
//! file, the `--rules` prologue composition, the session-owned
//! `config.toml`, the declared auth and env vocabulary, the profile
//! auth inspection, the scripted login flow, and stream normalization
//! over captured CLI streams.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::fs;

use ctx::engine::claude::is_uuid;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, ForkPrefix, LoginCtx, LoginInputs, LoginSink,
    ProfileAuth, SteerAdvert, TurnEnd, TurnOutcome, TurnParser, TurnSpec,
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
[cli]
auto_update = false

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
        ("GROK_FEEDBACK_ENABLED", "0"),
        ("GROK_TELEMETRY_ENABLED", "0"),
        ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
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
        "GROK_FEEDBACK_ENABLED",
        "GROK_TELEMETRY_ENABLED",
        "GROK_TELEMETRY_TRACE_UPLOAD",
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
        "GROK_CLI_CHAT_PROXY_BASE_URL",
        "GROK_MODELS_BASE_URL",
        "GROK_MODELS_LIST_URL",
        "GROK_TITLE_REFRESH",
        "GROK_LOG_FILE",
        "GROK_EXIT_TIMEOUT_SECS",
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
    assert_eq!(engine.input_char_cap(), None);
    assert_eq!(engine.shell_ceiling_s(120), None);
}

#[test]
fn the_adapter_declares_cost_reporting() {
    assert!(GrokEngine::new().reports_cost());
}

#[test]
fn the_advert_carries_no_steer_channel_on_either_kind() {
    let engine = GrokEngine::new();
    assert_eq!(engine.steer_advert(), SteerAdvert::default());
    assert_eq!(engine.turn_steer(&spec(None)), SteerAdvert::default());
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
    fs::write(
        &auth,
        scope_file(
            "2099-01-01T00:00:00.123456789Z",
            Some("placeholder-refresh"),
        ),
    )
    .unwrap();
    fs::write(&lock, "12345:1700000000").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    engine.logout(&profile).await.unwrap();
    assert!(!auth.exists(), "the auth file survived logout");
    assert!(!lock.exists(), "the lock file survived logout");
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );

    // Logging out the logged-out profile stays ok.
    engine.logout(&profile).await.unwrap();

    // A lock without credentials is still removed.
    fs::write(&lock, "12345:1700000000").unwrap();
    engine.logout(&profile).await.unwrap();
    assert!(!lock.exists(), "the lone lock survived logout");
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
        fs::write(rig.profile.join("auth.json"), b"{\"k\":\"placeholder\"}").unwrap();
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
fn a_max_turns_stop_completes_through_the_bare_marker() {
    let (events, outcome) = parse_fixture("max-turns.jsonl");

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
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
fn an_undiscriminated_or_unknown_stop_reason_completes_and_logs() {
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
    assert_eq!(
        log.message,
        "grok end: unmatched stopReason \"aborted\" classified completed"
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&outcome), (15, 2));

    // A cancelled with neither discriminator preceding it.
    let mut parser = GrokParser::default();
    let events = parser.feed_line(&end("cancelled"));
    assert!(
        matches!(events.as_slice(), [Event::Log(log)] if log.message.contains("\"cancelled\"")),
        "{events:?}"
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));

    // The discriminator is the immediately preceding line; anything
    // between it and the end clears it.
    let mut parser = GrokParser::default();
    let _ = parser.feed_line(r#"{"type":"max_turns_reached"}"#);
    let _ = parser.feed_line(r#"{"type":"available_commands","tools":[],"commands":[]}"#);
    let events = parser.feed_line(&end("cancelled"));
    assert!(
        matches!(events.as_slice(), [Event::Log(log)] if log.message.contains("stopReason")),
        "{events:?}"
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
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
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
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
fn a_failed_resume_flags_lost_session_from_stderr_alone() {
    let stored = "d3256dea-fa15-4beb-9b27-4b7048673311";
    let stderr =
        std::fs::read_to_string(common_turn::fixture_path("grok", "lost-session.stderr")).unwrap();

    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let mut events = Vec::new();
    for line in stderr.lines() {
        events.extend(parser.feed_stderr_line(line));
    }
    assert_eq!(events.len(), 3, "each noise line surfaces: {events:?}");
    let Some(Event::Log(log)) = events.last() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(
        log.message
            .contains("Failed to restore session from remote")
            && log.message.contains("404 Not Found"),
        "{}",
        log.message
    );
    let outcome = Box::new(parser).finish();
    assert!(outcome.lost_session);
    assert_eq!(outcome.end, None, "the exit code carries the failure");
    assert_eq!(outcome.engine_session.as_deref(), Some(stored));

    // The same line arrives ANSI-colored in the wild.
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let _ = parser.feed_stderr_line(
        "\u{1b}[31mError: Failed to restore session from remote: boom 404 Not Found\u{1b}[0m",
    );
    assert!(Box::new(parser).finish().lost_session);

    // The same text never counts once stdout carried an owned event.
    let mut parser = GrokParser::new(Some(stored.to_owned()));
    let _ = parser.feed_line(r#"{"type":"available_commands","tools":[],"commands":[]}"#);
    for line in stderr.lines() {
        let _ = parser.feed_stderr_line(line);
    }
    assert!(!Box::new(parser).finish().lost_session);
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

/// Drives a fresh ACP parser through the pipelined handshake responses
/// up to the queued `session/prompt`.
fn started_acp_drive() -> GrokAcpParser {
    let mut parser = GrokAcpParser::new(&watched_spec(None));
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}"#
            )
            .is_empty()
    );
    assert!(
        parser.take_stdin().is_empty(),
        "the session request rides the pipelined exec stdin"
    );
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
fn a_watched_first_turn_execs_the_agent_drive_with_the_handshake_pipelined() {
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
            "agent",
            "--always-approve",
            "-m",
            MODEL,
            "--disable-web-search",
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
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0]["method"], "initialize");
    assert_eq!(frames[0]["id"], 1);
    assert_eq!(frames[0]["params"]["protocolVersion"], 1);
    assert_eq!(frames[1]["method"], "session/new");
    assert_eq!(frames[1]["id"], 2);
    assert_eq!(frames[1]["params"]["cwd"], "/workspace");
    assert_eq!(frames[1]["params"]["mcpServers"], serde_json::json!([]));
    assert_eq!(frames[1]["params"]["_meta"]["yoloMode"], true);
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
            "agent",
            "--always-approve",
            "-m",
            MODEL,
            "--effort",
            "high",
            "--rules",
            "RULES\n\nEXTRA",
            "--disable-web-search",
            "stdio",
        ]
        .map(str::to_owned)
    );
}

#[test]
fn a_watched_resume_pipelines_session_load() {
    let stdin = sandbox_exec(GrokEngine::new().turn_command(&watched_spec(Some("s-9"))))
        .stdin
        .unwrap();
    let load: serde_json::Value = serde_json::from_str(stdin.lines().nth(1).unwrap()).unwrap();
    assert_eq!(load["method"], "session/load");
    assert_eq!(load["id"], 2);
    assert_eq!(load["params"]["sessionId"], "s-9");
    assert_eq!(load["params"]["cwd"], "/workspace");
    assert_eq!(load["params"]["mcpServers"], serde_json::json!([]));
    assert!(
        load["params"].get("_meta").is_none(),
        "the load carries no yolo meta: {load}"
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
        ("GROK_FEEDBACK_ENABLED", "0"),
        ("GROK_TELEMETRY_ENABLED", "0"),
        ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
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
    assert!(engine.turn_files(&watched_spec(Some("s-9"))).is_empty());
}

#[test]
fn the_effective_watched_predicate_measures_the_composed_block() {
    let engine = GrokEngine::new();
    let drive_mode = |t: &TurnSpec| {
        let TurnExec { argv, .. } = sandbox_exec(engine.turn_command(t));
        argv[1] == "agent"
    };

    // Exactly 24576 bytes stays watched, with no prompt file.
    let at_limit = TurnSpec {
        prompt: "x".repeat(24576),
        ..watched_spec(None)
    };
    assert!(drive_mode(&at_limit));
    assert!(engine.turn_files(&at_limit).is_empty());

    // One byte over demotes to the exec path: prompt file, exec argv,
    // and the exec env's subagent pin.
    let over = TurnSpec {
        prompt: "x".repeat(24577),
        ..watched_spec(None)
    };
    assert!(!drive_mode(&over));
    assert_eq!(engine.turn_files(&over).len(), 1);
    let TurnExec { env, .. } = sandbox_exec(engine.turn_command(&over));
    assert!(env.contains(&("GROK_SUBAGENTS".to_owned(), "0".to_owned())));

    // The measure is UTF-8 bytes, not characters.
    let multibyte_at_limit = TurnSpec {
        prompt: "\u{e9}".repeat(12288),
        ..watched_spec(None)
    };
    assert!(drive_mode(&multibyte_at_limit));
    let multibyte_over = TurnSpec {
        prompt: "\u{e9}".repeat(12289),
        ..watched_spec(None)
    };
    assert!(!drive_mode(&multibyte_over));

    // A carry replay demotes categorically, whatever its size.
    let carry = TurnSpec {
        carry: true,
        ..watched_spec(None)
    };
    assert!(!drive_mode(&carry));
    assert_eq!(engine.turn_files(&carry).len(), 1);

    // An unwatched turn is the exec path.
    assert!(!drive_mode(&spec(None)));
}

#[test]
fn the_watched_parser_is_the_acp_drive() {
    let engine = GrokEngine::new();
    let mut parser = engine.turn_parser(&watched_spec(None));
    // Only the drive answers the session response with a frame.
    parser.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#);
    assert_eq!(parser.take_stdin().len(), 1);

    let demoted = TurnSpec {
        carry: true,
        ..watched_spec(None)
    };
    let mut plain = engine.turn_parser(&demoted);
    plain.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s-1"}}"#);
    assert!(plain.take_stdin().is_empty());
}

#[test]
fn the_drive_settles_completed_on_the_prompt_result() {
    let mut parser = started_acp_drive();
    // The two announcements are cross-checks and settle nothing.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn","usage":{"inputTokens":9188,"outputTokens":19,"totalTokens":9207,"costUsdTicks":62126160}}}}"#
            )
            .is_empty()
    );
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
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.usage, None);
}

#[test]
fn a_resumed_drive_pins_the_model_after_the_load() {
    let mut parser = GrokAcpParser::new(&watched_spec(Some("s-9")));
    assert_eq!(parser.engine_session().as_deref(), Some("s-9"));
    assert!(
        parser
            .feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#)
            .is_empty()
    );
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":2,"result":{"models":{"currentModelId":"grok-4.6"}}}"#
            )
            .is_empty()
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1, "the load result triggers the model pin");
    let pin: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(pin["method"], "session/set_model");
    assert_eq!(pin["id"], 3);
    assert_eq!(pin["params"]["sessionId"], "s-9");
    assert_eq!(pin["params"]["modelId"], MODEL);
    assert!(
        parser
            .feed_line(r#"{"jsonrpc":"2.0","id":3,"result":{}}"#)
            .is_empty()
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let prompt: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(prompt["method"], "session/prompt");
    assert_eq!(prompt["params"]["sessionId"], "s-9");
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.engine_session.as_deref(), Some("s-9"));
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
fn a_load_error_result_is_the_lost_session_shape() {
    let mut parser = GrokAcpParser::new(&watched_spec(Some("s-9")));
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"session not found"}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one error log, got {events:?}");
    };
    assert!(log.message.contains("session/load"), "{}", log.message);
    assert!(parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(
        outcome.lost_session,
        "a post-initialize load error maps to lost_session"
    );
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
fn replay_and_child_frames_are_consumed_untyped() {
    let mut parser = started_acp_drive();
    // A load replay never emits events or settles anything.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session/update","params":{"sessionId":"s-1","_meta":{"isReplay":true},"update":{"sessionUpdate":"turn_completed","stop_reason":"cancelled"}}}"#
            )
            .is_empty()
    );
    // Another session's frames ride the same pipe and stay silent.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"child-1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hi"}}}}"#
            )
            .is_empty()
    );
    // Neither poisoned the cross-check: the clean result stays quiet.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#
            )
            .is_empty()
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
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
        r#"{"jsonrpc":"2.0","id":0,"method":"_x.ai/ask_user_question","params":{"sessionId":"s-1","toolCallId":"tc-1","questions":[{"question":"Proceed?","options":[],"multiSelect":false}]}}"#,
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

    // A bare cancel is unreachable by construction and classifies
    // completed with the shape logged, the exec default arm.
    let mut parser = started_acp_drive();
    let events =
        parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"cancelled"}}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("cancelled"), "{}", log.message);
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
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
    /// Lines fed.
    fed: usize,
    /// Lines in the capture.
    total: usize,
    outcome: TurnOutcome,
}

/// Replays a captured `grok agent stdio` stream through the ACP drive.
/// JSON-RPC request ids are client-chosen, so each capture's response
/// ids map onto the drive's own fixed ids as the line feeds; every
/// other line feeds byte-exact, and responses outside the map exercise
/// the degrade arm.
fn drive_capture(t: &TurnSpec, name: &str, ids: &[(u64, u64)], through: bool) -> DrivenAcp {
    let mut parser = GrokAcpParser::new(t);
    let text = fs::read_to_string(common_turn::fixture_path("grok-acp", name)).unwrap();
    let mut events = Vec::new();
    let mut stdin = Vec::new();
    let mut gauge: Vec<u64> = Vec::new();
    let mut fed = 0;
    for line in text.lines() {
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
        fed,
        total: text.lines().count(),
        outcome: Box::new(parser).finish(),
    }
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
fn an_acp_load_replay_stays_untyped_and_the_follow_up_settles() {
    let stored = "01a02134-033c-7b80-a4df-a25625cc4fec";
    let run = drive_capture(
        &watched_spec(Some(stored)),
        "cancel-load-replay.jsonl",
        &[(3, 2), (20, 4)],
        false,
    );

    assert!(
        run.stdin
            .first()
            .is_some_and(|f| f.contains("\"session/set_model\"")),
        "the load response pins the turn's model: {:?}",
        run.stdin
    );
    assert!(
        started_tools(&run.events).is_empty(),
        "replayed tool calls stay untyped"
    );
    assert_eq!(
        final_texts(&run.events),
        ["No \u{2014} the `sleep 20` command was cancelled and never finished."],
        "only the live follow-up turn emits text"
    );
    assert_eq!(
        run.gauge,
        [9459],
        "replayed turn_completed frames never seed occupancy"
    );
    assert_eq!(run.outcome.engine_session.as_deref(), Some(stored));
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(folded(&run.outcome), (9459, 50));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.001_281_256).abs() < 1e-12, "{cost}");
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
        run.events.iter().any(|e| matches!(
            e, Event::Log(log) if log.message.contains("_x.ai/queue/changed")
        )),
        "the queue frames the drive never causes degrade to log"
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
fn a_subagent_turn_is_child_proof() {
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
            "{name} is consumed untyped, never degraded"
        );
    }
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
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

#[test]
fn a_resumed_multi_tool_capture_tracks_occupancy_per_response() {
    let run = drive_capture(
        &watched_spec(Some("01a02147-8588-7391-82ab-aff558388e7f")),
        "usage-multi-tool-turn.jsonl",
        &[(3, 2), (433, 4)],
        false,
    );

    assert_eq!(
        run.gauge,
        [11_273, 11_346, 11_391],
        "input + cache_read per response, monotonic, settled at the last"
    );
    // The camelCase turn sum folds from inputTokens alone: the 11392
    // cachedReadTokens beside it are already inside.
    assert_eq!(folded(&run.outcome), (34_010, 102));
    let cost = run.outcome.usage.unwrap().cost_usd.unwrap();
    assert!((cost - 0.016_750_304).abs() < 1e-12, "{cost}");
    assert_eq!(started_tools(&run.events), ["bash", "bash"]);
    assert_eq!(run.outcome.final_text.as_deref(), Some("beta"));
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn retry_state_maps_to_the_rate_limit_signal() {
    let mut parser = started_acp_drive();
    // The shape is offline-derived; no capture carries a live one.
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-1","update":{"sessionUpdate":"retry_state","type":"rate_limit","attempt":2,"max_retries":10,"reason":"Rate limited by upstream"}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(
        log.message,
        "grok rate limited: Rate limited by upstream (attempt 2 of 10)"
    );
    assert!(!parser.turn_over(), "the signal never classifies");
    let _ = parser.feed_line(
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"usage":{"inputTokens":1,"outputTokens":1,"costUsdTicks":0}}}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        outcome.rate_limit,
        Some(ctx::engine::RateLimitSignal {
            reset_unix: None,
            detail: "Rate limited by upstream".to_owned(),
        })
    );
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
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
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
fn a_model_changed_effort_mismatch_surfaces_as_a_warning() {
    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        ..watched_spec(Some("s-9"))
    };
    let mut parser = GrokAcpParser::new(&turn);
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{}}"#);
    let events = parser.feed_line(
        r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-9","update":{"sessionUpdate":"model_changed","model_id":"grok-4.5","reasoning_effort":"low"}}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one effort warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(
        log.message.contains("\"low\"") && log.message.contains("\"high\""),
        "{}",
        log.message
    );
    // An agreeing report is bookkeeping.
    assert!(
        parser
            .feed_line(
                r#"{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{"sessionId":"s-9","update":{"sessionUpdate":"model_changed","model_id":"grok-4.5","reasoning_effort":"high"}}}"#
            )
            .is_empty()
    );
}

#[test]
fn unknown_drive_frames_degrade_to_log() {
    let mut parser = started_acp_drive();
    for line in [
        r#"{"jsonrpc":"2.0","method":"_x.ai/settings/update","params":{"tips":null}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s-1","update":{"sessionUpdate":"plan","entries":[]}}}"#,
        "not json at all",
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
    }
    let _ = parser.feed_line(r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn"}}"#);
    assert_eq!(
        Box::new(parser).finish().end,
        Some(TurnEnd::Completed),
        "degraded frames never fail a turn the engine settles"
    );
}
