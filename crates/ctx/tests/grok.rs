//! The grok adapter seam: turn exec construction, the per-turn prompt
//! file, the `--rules` prologue composition, the session-owned
//! `config.toml`, and the declared auth and env vocabulary.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;

use ctx::engine::claude::is_uuid;
use ctx::engine::{
    AccountInfo, Engine, EngineError, ForkPrefix, LoginCtx, LoginInputs, LoginSink, ProfileAuth,
    SteerAdvert, TurnOutcome, TurnSpec,
};
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::wire::Event;
use ctx_adapters::grok::GrokEngine;
use std::path::Path;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;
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

#[tokio::test]
async fn management_surfaces_report_unsupported() {
    let engine = GrokEngine::new();
    assert_eq!(engine.id().as_str(), "grok");
    let dir = tempfile::tempdir().unwrap();
    let profile = ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.path().to_owned(),
    };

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

    let Err(EngineError::Unsupported { op }) = engine.auth_status(&profile).await else {
        panic!("expected unsupported auth status");
    };
    assert_eq!(op, "auth status");
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
    let Err(EngineError::Unsupported { op }) = engine.logout(&profile).await else {
        panic!("expected unsupported logout");
    };
    assert_eq!(op, "logout");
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

#[test]
fn the_parser_degrades_every_line_and_finishes_unclassified() {
    let mut parser = GrokEngine::new().parser();
    for line in [r#"{"type":"text","data":"hello"}"#, "not json at all"] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }
    assert_eq!(parser.engine_session(), None);
    assert_eq!(parser.finish(), TurnOutcome::default());
}
