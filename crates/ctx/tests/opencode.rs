//! The opencode adapter seam: turn exec construction, the inline
//! `OPENCODE_CONFIG_CONTENT` config, the session-owned prologue file,
//! and the env-kind auth surface.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::path::Path;

use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, ExecSpec, LoginCtx, LoginInputs, LoginSink,
    ProfileAuth, TurnOutcome, TurnParser, TurnSpec,
};
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx_adapters::opencode::{OpencodeEngine, OpencodeParser};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;
use common_turn::{TurnExec, sandbox_exec};

const MODEL: &str = "openrouter/openai/gpt-4.1-nano";

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec(MODEL, engine_session)
}

/// The exec env's inline config, parsed.
fn config_of(env: &[(String, String)]) -> Value {
    let (_, content) = env
        .iter()
        .find(|(key, _)| key == "OPENCODE_CONFIG_CONTENT")
        .expect("every exec carries the inline config");
    serde_json::from_str(content).expect("the inline config is json")
}

#[test]
fn a_first_turn_builds_the_headless_exec() {
    let TurnExec {
        argv,
        env,
        cwd,
        stdin,
    } = sandbox_exec(OpencodeEngine::new().turn_command(&spec(None)));

    let expected = [
        "/ctx/engine-bin/opencode/opencode",
        "run",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin.as_deref(), Some("do the thing"));

    let config = serde_json::json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": MODEL,
    })
    .to_string();
    let expected_env = [
        ("HOME", "/ctx/profile/opencode"),
        ("OPENCODE_CONFIG_CONTENT", config.as_str()),
        ("OPENCODE_DISABLE_MODELS_FETCH", "1"),
        ("OPENCODE_DISABLE_SHARE", "1"),
        ("OPENCODE_DISABLE_AUTOUPDATE", "1"),
        ("OPENCODE_DISABLE_CLAUDE_CODE", "1"),
        ("OPENCODE_DISABLE_DEFAULT_PLUGINS", "1"),
        ("TERM", "dumb"),
        ("HTTP_PROXY", "http://127.0.0.1:18080"),
        ("HTTPS_PROXY", "http://127.0.0.1:18080"),
        ("NO_PROXY", "127.0.0.1,localhost"),
    ];
    assert_eq!(
        env,
        expected_env
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .to_vec()
    );
}

#[test]
fn a_resume_turn_appends_the_stored_session() {
    let stored = "ses_8f2c1b8e6d0f4a4e";
    let argv = sandbox_exec(OpencodeEngine::new().turn_command(&spec(Some(stored)))).argv;

    let expected = [
        "/ctx/engine-bin/opencode/opencode",
        "run",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
        "--session",
        stored,
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
}

#[test]
fn effort_maps_to_variant_only_when_set() {
    let engine = OpencodeEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(
        !argv.iter().any(|a| a == "--variant"),
        "no --variant rides the argv when effort is unset"
    );

    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(Some("ses_1"))
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    let expected = [
        "/ctx/engine-bin/opencode/opencode",
        "run",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
        "--variant",
        "high",
        "--session",
        "ses_1",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
}

#[test]
fn the_prompt_rides_stdin_and_stdin_closes_after_it() {
    let turn = TurnSpec {
        prompt: "multi\nline prompt with --flags".to_owned(),
        ..spec(None)
    };
    let ExecSpec::Sandbox {
        argv,
        stdin,
        interactive,
        tty,
        ..
    } = OpencodeEngine::new().turn_command(&turn)
    else {
        panic!("turns exec in the sandbox");
    };
    assert_eq!(stdin.as_deref(), Some("multi\nline prompt with --flags"));
    assert!(
        !interactive,
        "stdin must close after the prompt; the CLI reads it to EOF before anything else"
    );
    assert!(!tty);
    assert!(!argv.iter().any(|a| a.contains("prompt")));
}

#[test]
fn the_definition_extra_prepends_only_to_fresh_session_prompts() {
    let engine = OpencodeEngine::new();
    let fresh = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };
    let stdin = sandbox_exec(engine.turn_command(&fresh)).stdin;
    assert_eq!(stdin.as_deref(), Some("PER-AGENT EXTRA\n\ndo the thing"));

    // A resume rides the session history that already carries it.
    let resume = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(Some("ses_1"))
    };
    let stdin = sandbox_exec(engine.turn_command(&resume)).stdin;
    assert_eq!(stdin.as_deref(), Some("do the thing"));
}

#[test]
fn the_inline_config_names_the_prologue_file_when_one_exists() {
    let turn = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        ..spec(None)
    };
    let env = sandbox_exec(OpencodeEngine::new().turn_command(&turn)).env;
    let config = config_of(&env);

    let object = config.as_object().unwrap();
    assert_eq!(object.len(), 4, "exactly the four contract keys: {config}");
    assert_eq!(config["share"], "disabled");
    assert_eq!(config["autoupdate"], false);
    assert_eq!(config["small_model"], MODEL);
    assert_eq!(
        config["instructions"],
        serde_json::json!(["/ctx/engine/opencode/prologue.md"])
    );
}

#[test]
fn a_prologue_less_turn_omits_the_instructions_key() {
    let env = sandbox_exec(OpencodeEngine::new().turn_command(&spec(None))).env;
    let config = config_of(&env);

    let object = config.as_object().unwrap();
    assert_eq!(object.len(), 3, "no instructions key: {config}");
    assert!(object.get("instructions").is_none());
}

#[test]
fn the_adapter_declares_its_env_key_vocabulary() {
    let engine = OpencodeEngine::new();

    let mut reserved = engine.reserved_env_keys();
    reserved.sort();
    let mut expected = [
        "HOME",
        "OPENCODE_CONFIG_CONTENT",
        "OPENCODE_DISABLE_MODELS_FETCH",
        "OPENCODE_DISABLE_SHARE",
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_CLAUDE_CODE",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS",
        "TERM",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "OPENCODE_AUTH_CONTENT",
        "OPENCODE_CONFIG",
        "OPENCODE_CONFIG_DIR",
        "OPENCODE_DB",
        "OPENCODE_PERMISSION",
    ]
    .map(str::to_owned)
    .to_vec();
    expected.sort();
    assert_eq!(reserved, expected);
    assert!(
        !reserved.iter().any(|key| key == "OPENROUTER_API_KEY"),
        "the auth key env-kind profiles exist to set must stay unreserved"
    );

    assert_eq!(engine.required_auth_keys(), ["OPENROUTER_API_KEY"]);
    assert!(engine.base_url_keys().is_empty());
    assert_eq!(engine.provider_domains(), ["openrouter.ai"]);
}

#[test]
fn profiles_are_env_kind_by_declaration() {
    assert_eq!(
        OpencodeEngine::new().supported_profile_kinds(),
        [ProfileKind::Env]
    );
}

#[test]
fn session_files_carry_the_prologue_alone() {
    let engine = OpencodeEngine::new();
    let files = engine.session_files(
        Some("harness instructions\nwith lines"),
        None,
        &ProfileAuth::default(),
    );
    let [prologue] = files.as_slice() else {
        panic!("expected only the prologue file, got {files:?}");
    };
    assert_eq!(prologue.name, "prologue.md");
    assert_eq!(prologue.content, "harness instructions\nwith lines");

    assert!(
        engine
            .session_files(None, None, &ProfileAuth::default())
            .is_empty(),
        "no prologue means no session files"
    );

    // Neither a kit nor env-kind auth adds authored files at the pin.
    let kit = ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest::default(),
    };
    let auth = ProfileAuth {
        kind: ProfileKind::Env,
        env: BTreeMap::from([("OPENROUTER_API_KEY".to_owned(), "sk-or-value".to_owned())]),
    };
    let files = engine.session_files(Some("p"), Some(&kit), &auth);
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].name, "prologue.md");
}

#[test]
fn window_and_cap_surfaces_attest_none() {
    let engine = OpencodeEngine::new();
    assert!(!engine.runtime_window());
    assert_eq!(engine.context_window(MODEL), None);
    assert_eq!(engine.input_char_cap(), None);
    assert_eq!(engine.shell_ceiling_s(120), None);
}

#[test]
fn the_parser_placeholder_is_inert() {
    let mut parser = OpencodeEngine::new().parser();
    assert!(
        parser
            .feed_line(r#"{"type":"text","timestamp":1,"sessionID":"ses_1","part":{}}"#)
            .is_empty()
    );
    assert!(parser.feed_line("not json").is_empty());
    assert_eq!(parser.engine_session(), None);
    let outcome = parser.finish();
    assert_eq!(outcome, TurnOutcome::default());
    assert!(outcome.end.is_none(), "no turn end is classified yet");

    // The concrete type builds the same inert parser.
    assert_eq!(Box::new(OpencodeParser).finish(), TurnOutcome::default());
}

fn profile_in(dir: &Path) -> ctx::engine::Profile {
    ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.to_owned(),
    }
}

#[tokio::test]
async fn management_surfaces_resolve_by_the_env_kind_posture() {
    let engine = OpencodeEngine::new();
    assert_eq!(engine.id().as_str(), "opencode");
    let dir = tempfile::tempdir().unwrap();
    let profile = profile_in(dir.path());

    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = engine
        .login(LoginCtx {
            profile: &profile,
            method: "device-auth",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login, got a flow");
    };
    assert_eq!(op, "login");

    // No credential artifact ever exists in the profile directory.
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    let Err(EngineError::Unsupported { op }) = engine.models(&profile).await else {
        panic!("expected unsupported models");
    };
    assert_eq!(op, "models");
    let Err(EngineError::Unsupported { op }) = engine.usage(&profile).await else {
        panic!("expected unsupported usage");
    };
    assert_eq!(op, "usage");

    // Logout is the idempotent no-op: nothing to remove, even for a
    // directory that does not exist.
    engine.logout(&profile).await.unwrap();
    engine
        .logout(&profile_in(&dir.path().join("missing")))
        .await
        .unwrap();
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

    let Err(EngineError::Unsupported { op }) = OpencodeEngine::new().health(&NoSandbox).await
    else {
        panic!("health is not routed yet");
    };
    assert_eq!(op, "health");
}
