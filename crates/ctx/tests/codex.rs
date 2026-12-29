//! The codex adapter seam: turn exec construction, the session-owned
//! `CODEX_HOME` files, stream normalization over captured CLI streams,
//! the stderr classification, the profile auth inspection, the usage
//! and model queries against a scripted app-server, and the scripted
//! login flows.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use ctx::config::EngineSettingsConfig;
use ctx::engine::codex::{
    CodexAppServerParser, CodexEngine, CodexParser, CodexSettings, LoginMethod, run_login_flow,
    stderr_event,
};
use ctx::engine::{
    AccountInfo, AuthStatus, Compaction, Engine, EngineError, ExecSpec, LoginCtx, LoginInputs,
    LoginSink, NativeEnd, NativeOp, NativeQuestion, ProfileAuth, StopCause, TurnCarry, TurnEnd,
    TurnOutcome, TurnParser, TurnSpec, TurnUsage,
};
use ctx::kits::{KitManifest, McpServer, McpTransport, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::sandbox::SandboxDriver;
use ctx::wire::{CarryDelivery, Event, QuestionOption, QuestionSpec, TaskPhase, TaskUsage};
use serde_json::json;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/login.rs"]
mod common_login;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;
use common_driver::FakeDriver;
use common_login::{LOGIN_WAIT, assert_run_dir_cleaned, login_env, login_rig};
use common_turn::{TurnExec, finish_replay, flag_value, sandbox_exec};

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec("gpt-5.1-codex", engine_session)
}

fn parse_fixture(name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(Box::new(CodexParser::default()), "codex", name)
}

fn parse_lines(lines: &[&str]) -> (Vec<Event>, TurnOutcome) {
    let mut parser = CodexParser::default();
    let mut events = Vec::new();
    for line in lines {
        events.extend(parser.feed_line(line));
    }
    (events, Box::new(parser).finish())
}

/// The `(requested, served)` pairs of the stream's `agent.model_diverged`
/// events, in order.
fn diverged(events: &[Event]) -> Vec<(&str, &str)> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::AgentModelDiverged(d) => Some((d.requested.as_str(), d.served.as_str())),
            _ => None,
        })
        .collect()
}

#[test]
fn a_first_turn_builds_the_headless_exec() {
    let TurnExec {
        argv,
        env,
        cwd,
        stdin,
    } = sandbox_exec(CodexEngine::new().turn_command(&spec(None)));

    let expected = [
        "/ctx/engine-bin/codex/codex",
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--cd",
        "/workspace",
        "--dangerously-bypass-approvals-and-sandbox",
        "--model",
        "gpt-5.1-codex",
        "--no-subagents",
        "-",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin.as_deref(), Some("do the thing"));
    let expected_env = [
        ("CODEX_HOME", "/ctx/profile/codex"),
        ("HTTP_PROXY", "http://127.0.0.1:18080"),
        ("HTTPS_PROXY", "http://127.0.0.1:18080"),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("TZ", "UTC"),
    ];
    assert_eq!(
        env,
        expected_env
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .to_vec()
    );
}

#[test]
fn the_adapter_declares_its_env_key_vocabulary() {
    let engine = CodexEngine::new();

    let mut reserved = engine.reserved_env_keys();
    reserved.sort();
    let mut expected = ["CODEX_HOME", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "TZ"]
        .map(str::to_owned)
        .to_vec();
    expected.sort();
    assert_eq!(reserved, expected);

    // Order is contract: env-kind auth selects the first present key.
    assert_eq!(
        engine.required_auth_keys(),
        ["OPENAI_API_KEY", "CODEX_API_KEY"]
    );
    assert_eq!(engine.base_url_keys(), ["OPENAI_BASE_URL"]);
}

#[test]
fn the_adapter_declares_no_cost_reporting() {
    assert!(!CodexEngine::new().reports_cost());
}

#[test]
fn a_resume_turn_resumes_the_stored_thread_without_cd() {
    let stored = "0f2c1b8e-6d0f-4a4e-9b34-b81c1f0a3a77";
    let turn = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(Some(stored))
    };
    let argv = sandbox_exec(CodexEngine::new().turn_command(&turn)).argv;

    let expected = [
        "/ctx/engine-bin/codex/codex",
        "exec",
        "resume",
        stored,
        "--json",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "--model",
        "gpt-5.1-codex",
        "--effort",
        "high",
        "-c",
        "agents.enabled=false",
        "-",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
    for flag in ["--cd", "--no-subagents"] {
        assert!(
            !argv.iter().any(|a| a == flag),
            "`exec resume` rejects {flag}"
        );
    }
}

#[test]
fn the_effort_flag_appears_only_when_set() {
    let engine = CodexEngine::new();
    for session in [None, Some("th-1")] {
        let argv = sandbox_exec(engine.turn_command(&spec(session))).argv;
        assert_eq!(flag_value(&argv, "--effort"), None);

        let turn = TurnSpec {
            effort: Some("xhigh".to_owned()),
            ..spec(session)
        };
        let argv = sandbox_exec(engine.turn_command(&turn)).argv;
        assert_eq!(flag_value(&argv, "--effort"), Some("xhigh"));
        assert_eq!(
            argv.last().map(String::as_str),
            Some("-"),
            "the flag goes ahead of the stdin marker"
        );
    }
}

#[test]
fn the_prompt_rides_stdin_behind_the_dash() {
    let turn = TurnSpec {
        prompt: "multi\nline prompt with --flags".to_owned(),
        ..spec(None)
    };
    let TurnExec { argv, stdin, .. } = sandbox_exec(CodexEngine::new().turn_command(&turn));
    assert_eq!(stdin.as_deref(), Some("multi\nline prompt with --flags"));
    assert!(!argv.iter().any(|a| a.contains("prompt")));
    assert_eq!(argv.last().map(String::as_str), Some("-"));
}

#[test]
fn the_definition_extra_prepends_only_to_fresh_thread_prompts() {
    let engine = CodexEngine::new();
    assert!(engine.extra_in_prompt());
    // A first turn starts a fresh thread and carries the extra; codex
    // has no per-agent system-prompt surface, so the prompt is it.
    let fresh = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };
    let stdin = sandbox_exec(engine.turn_command(&fresh)).stdin;
    assert_eq!(stdin.as_deref(), Some("PER-AGENT EXTRA\n\ndo the thing"));

    // A resume rides the thread history that already carries it.
    let resume = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(Some("th-1"))
    };
    let stdin = sandbox_exec(engine.turn_command(&resume)).stdin;
    assert_eq!(stdin.as_deref(), Some("do the thing"));

    // The watched drive sends the same effective prompt in turn/start.
    let watched = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    assert!(
        parser
            .feed_line(r#"{"id":1,"result":{"userAgent":"codex"}}"#)
            .is_empty()
    );
    assert!(
        parser
            .feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#)
            .is_empty()
    );
    let frames = parser.take_stdin();
    let start: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(
        start["params"]["input"][0]["text"],
        "PER-AGENT EXTRA\n\ndo the thing"
    );
}

#[test]
fn session_files_pin_settings_and_carry_the_prologue() {
    let engine = CodexEngine::new();
    let files = engine.session_files(
        Some("harness instructions\nwith lines"),
        None,
        &ProfileAuth::default(),
    );
    let [config, agents] = files.as_slice() else {
        panic!("expected config.toml and AGENTS.md, got {files:?}");
    };
    assert_eq!(config.name, "config.toml");
    assert_eq!(
        config.content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
    assert_eq!(agents.name, "AGENTS.md");
    assert_eq!(agents.content, "harness instructions\nwith lines");
}

#[test]
fn no_prologue_means_no_agents_file() {
    let files = CodexEngine::new().session_files(None, None, &ProfileAuth::default());
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(config.name, "config.toml");
}

/// A kit named `tools` carrying the given servers.
fn kit_with_servers(mcp: Vec<McpServer>) -> ResolvedKit {
    ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest {
            mcp,
            ..KitManifest::default()
        },
    }
}

#[test]
fn kit_mcp_servers_author_native_stdio_and_http_tables() {
    let kit = kit_with_servers(vec![
        McpServer {
            name: "context7".to_owned(),
            transport: McpTransport::Stdio,
            command: Some("npx".to_owned()),
            args: vec!["-y".to_owned(), "@upstash/context7-mcp".to_owned()],
            env: BTreeMap::from([("API_KEY".to_owned(), "k\"1".to_owned())]),
            url: None,
            headers: BTreeMap::new(),
            egress: Vec::new(),
        },
        McpServer {
            name: "docs.search".to_owned(),
            transport: McpTransport::Http,
            command: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            url: Some("https://mcp.example.com/mcp".to_owned()),
            headers: BTreeMap::from([
                ("Authorization".to_owned(), "Bearer tok".to_owned()),
                ("X-Api-Key".to_owned(), "abc".to_owned()),
            ]),
            egress: Vec::new(),
        },
    ]);
    let files = CodexEngine::new().session_files(None, Some(&kit), &ProfileAuth::default());
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(
        config.content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n\
         \n\
         [mcp_servers.context7]\n\
         command = \"npx\"\n\
         args = [\"-y\", \"@upstash/context7-mcp\"]\n\
         \n\
         [mcp_servers.context7.env]\n\
         API_KEY = \"k\\\"1\"\n\
         \n\
         [mcp_servers.\"docs.search\"]\n\
         url = \"https://mcp.example.com/mcp\"\n\
         \n\
         [mcp_servers.\"docs.search\".http_headers]\n\
         Authorization = \"Bearer tok\"\n\
         X-Api-Key = \"abc\"\n"
    );
}

#[test]
fn a_kit_without_mcp_servers_authors_the_pinned_config_alone() {
    // The kit's `[env]` map is a turn-env layer, not config content, so
    // its values must never reach the authored file.
    let mut kit = kit_with_servers(Vec::new());
    kit.manifest.env = BTreeMap::from([("APP_TOKEN".to_owned(), "kit-env-value".to_owned())]);
    let files = CodexEngine::new().session_files(None, Some(&kit), &ProfileAuth::default());
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(
        config.content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
}

/// The full `[engines.codex.settings]` surface, every key set.
fn full_settings() -> EngineSettingsConfig {
    EngineSettingsConfig {
        web_search: Some("live".to_owned()),
        model_reasoning_summary: Some("none".to_owned()),
        update_plan_enabled: Some(false),
        background_terminal_max_timeout: Some(60_000),
        agents_enabled: Some(false),
        default_subagent_model: Some("gpt-5.6-luna".to_owned()),
        default_subagent_reasoning_effort: Some("low".to_owned()),
        max_concurrent_threads_per_session: Some(4),
        ..EngineSettingsConfig::default()
    }
}

#[test]
fn an_empty_settings_table_leaves_the_authored_config_unchanged() {
    let settings = CodexSettings::from_config(&EngineSettingsConfig::default()).unwrap();
    assert_eq!(settings, CodexSettings::default());
    let engine = CodexEngine::new().with_settings(settings);
    let files = engine.session_files(None, None, &ProfileAuth::default());
    assert_eq!(
        files[0].content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
}

#[test]
fn settings_keys_render_into_the_authored_config() {
    let engine =
        CodexEngine::new().with_settings(CodexSettings::from_config(&full_settings()).unwrap());
    let files = engine.session_files(None, None, &ProfileAuth::default());
    assert_eq!(
        files[0].content,
        "web_search = \"live\"\n\
         model_reasoning_summary = \"none\"\n\
         allow_login_shell = false\n\
         background_terminal_max_timeout = 60000\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n\
         \n\
         [agents]\n\
         enabled = false\n\
         default_subagent_model = \"gpt-5.6-luna\"\n\
         default_subagent_reasoning_effort = \"low\"\n\
         max_concurrent_threads_per_session = 4\n\
         \n\
         [tools]\n\
         update_plan = { enabled = false }\n"
    );
}

#[test]
fn the_settings_web_search_mode_replaces_the_default_line() {
    let config = EngineSettingsConfig {
        web_search: Some("disabled".to_owned()),
        ..EngineSettingsConfig::default()
    };
    let engine = CodexEngine::new().with_settings(CodexSettings::from_config(&config).unwrap());
    let files = engine.session_files(None, None, &ProfileAuth::default());
    assert_eq!(
        files[0].content,
        "web_search = \"disabled\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
}

#[test]
fn the_settings_reasoning_summary_mode_replaces_the_default_line() {
    let config = EngineSettingsConfig {
        model_reasoning_summary: Some("none".to_owned()),
        ..EngineSettingsConfig::default()
    };
    let engine = CodexEngine::new().with_settings(CodexSettings::from_config(&config).unwrap());
    let files = engine.session_files(None, None, &ProfileAuth::default());
    assert_eq!(
        files[0].content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"none\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
}

#[test]
fn settings_tables_sit_between_the_provider_entry_and_kit_tables() {
    let config = EngineSettingsConfig {
        agents_enabled: Some(false),
        ..EngineSettingsConfig::default()
    };
    let kit = kit_with_servers(vec![McpServer {
        name: "docs".to_owned(),
        transport: McpTransport::Http,
        command: None,
        args: Vec::new(),
        env: BTreeMap::new(),
        url: Some("https://mcp.example.com/mcp".to_owned()),
        headers: BTreeMap::new(),
        egress: Vec::new(),
    }]);
    let engine = CodexEngine::new().with_settings(CodexSettings::from_config(&config).unwrap());
    let files = engine.session_files(
        None,
        Some(&kit),
        &env_auth(&[("OPENAI_API_KEY", "sk-value")]),
    );
    assert_eq!(
        files[0].content,
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         model_provider = \"ctx\"\n\
         \n\
         [model_providers.ctx]\n\
         name = \"ctx\"\n\
         base_url = \"https://api.openai.com/v1\"\n\
         env_key = \"OPENAI_API_KEY\"\n\
         wire_api = \"responses\"\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n\
         \n\
         [agents]\n\
         enabled = false\n\
         \n\
         [mcp_servers.docs]\n\
         url = \"https://mcp.example.com/mcp\"\n"
    );
}

#[test]
fn foreign_and_invalid_settings_keys_are_refused() {
    let foreign = EngineSettingsConfig {
        deny: Some(vec!["SendMessage".to_owned()]),
        ..EngineSettingsConfig::default()
    };
    let err = CodexSettings::from_config(&foreign).unwrap_err();
    assert!(
        err.contains("not a codex settings key") && err.contains("deny"),
        "the foreign key is named: {err}"
    );

    let switch = EngineSettingsConfig {
        disable_workflows: true,
        ..EngineSettingsConfig::default()
    };
    let err = CodexSettings::from_config(&switch).unwrap_err();
    assert!(
        err.contains("not a codex settings key") && err.contains("disable_workflows"),
        "the foreign switch is named: {err}"
    );

    // The claude output style and each opencode-owned key, set alone.
    for line in [
        "output_style = \"Concise\"",
        "compaction_auto = false",
        "compaction_preserve_recent_tokens = 1000",
        "compaction_reserved = 2000",
        "subagent_depth = 2",
        "tool_output_max_lines = 200",
        "tool_output_max_bytes = 65536",
        "shell = \"/bin/dash\"",
        "snapshot = false",
        "thinking = false",
    ] {
        let config: EngineSettingsConfig = toml::from_str(line).unwrap();
        let key = line.split(' ').next().unwrap();
        let err = CodexSettings::from_config(&config).unwrap_err();
        assert!(
            err.contains("not a codex settings key") && err.contains(key),
            "the foreign key is named: {err}"
        );
    }

    let bogus = EngineSettingsConfig {
        web_search: Some("bogus".to_owned()),
        ..EngineSettingsConfig::default()
    };
    let err = CodexSettings::from_config(&bogus).unwrap_err();
    assert!(
        err.contains("web_search") && err.contains("disabled, cached, indexed, live"),
        "the modes are enumerated: {err}"
    );

    let bogus = EngineSettingsConfig {
        model_reasoning_summary: Some("verbose".to_owned()),
        ..EngineSettingsConfig::default()
    };
    let err = CodexSettings::from_config(&bogus).unwrap_err();
    assert!(
        err.contains("model_reasoning_summary") && err.contains("auto, concise, detailed, none"),
        "the modes are enumerated: {err}"
    );

    for config in [
        EngineSettingsConfig {
            default_subagent_model: Some(String::new()),
            ..EngineSettingsConfig::default()
        },
        EngineSettingsConfig {
            default_subagent_reasoning_effort: Some(String::new()),
            ..EngineSettingsConfig::default()
        },
    ] {
        let err = CodexSettings::from_config(&config).unwrap_err();
        assert!(
            err.contains("non-empty"),
            "the empty string is refused: {err}"
        );
    }
}

#[test]
fn kit_skills_target_the_codex_skills_shadow_dir() {
    assert_eq!(
        CodexEngine::new().kit_skills_dir("tools").as_deref(),
        Some("skills")
    );
}

/// An env-kind [`ProfileAuth`] carrying the given merged env pairs.
fn env_auth(pairs: &[(&str, &str)]) -> ProfileAuth {
    ProfileAuth {
        kind: ProfileKind::Env,
        env: pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    }
}

/// The authored `config.toml` content for the given profile auth.
fn config_for(auth: &ProfileAuth) -> String {
    let files = CodexEngine::new().session_files(None, None, auth);
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(config.name, "config.toml");
    config.content.clone()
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

#[test]
fn an_env_profile_authors_the_provider_entry_naming_the_present_key() {
    assert_eq!(
        config_for(&env_auth(&[("OPENAI_API_KEY", "sk-value")])),
        provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
    );
}

#[test]
fn the_second_declared_key_is_named_when_it_alone_is_present() {
    assert_eq!(
        config_for(&env_auth(&[("CODEX_API_KEY", "sk-other")])),
        provider_config("CODEX_API_KEY", "https://api.openai.com/v1")
    );
}

#[test]
fn both_keys_present_names_the_first_declared() {
    assert_eq!(
        config_for(&env_auth(&[
            ("CODEX_API_KEY", "sk-b"),
            ("OPENAI_API_KEY", "sk-a"),
        ])),
        provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
    );
}

#[test]
fn no_key_present_still_authors_the_entry_naming_the_first_declared() {
    assert_eq!(
        config_for(&env_auth(&[])),
        provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
    );
}

#[test]
fn an_empty_key_value_does_not_select_its_key() {
    assert_eq!(
        config_for(&env_auth(&[
            ("OPENAI_API_KEY", ""),
            ("CODEX_API_KEY", "sk-b"),
        ])),
        provider_config("CODEX_API_KEY", "https://api.openai.com/v1")
    );
}

#[test]
fn the_base_url_value_lands_verbatim_without_path_normalization() {
    assert_eq!(
        config_for(&env_auth(&[
            ("OPENAI_API_KEY", "sk-a"),
            (
                "OPENAI_BASE_URL",
                "https://proxy.example:8443/openai/compat"
            ),
        ])),
        provider_config("OPENAI_API_KEY", "https://proxy.example:8443/openai/compat")
    );
}

#[test]
fn an_oauth_profile_authors_no_provider_entry_even_with_a_base_url() {
    let auth = ProfileAuth {
        kind: ProfileKind::Oauth,
        env: BTreeMap::from([
            ("OPENAI_API_KEY".to_owned(), "sk-a".to_owned()),
            (
                "OPENAI_BASE_URL".to_owned(),
                "https://proxy.example/v1".to_owned(),
            ),
        ]),
    };
    assert_eq!(
        config_for(&auth),
        "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n"
    );
}

#[test]
fn the_provider_entry_precedes_kit_mcp_tables() {
    let kit = kit_with_servers(vec![McpServer {
        name: "context7".to_owned(),
        transport: McpTransport::Stdio,
        command: Some("npx".to_owned()),
        args: Vec::new(),
        env: BTreeMap::new(),
        url: None,
        headers: BTreeMap::new(),
        egress: Vec::new(),
    }]);
    let files = CodexEngine::new().session_files(
        None,
        Some(&kit),
        &env_auth(&[("OPENAI_API_KEY", "sk-a")]),
    );
    let [config] = files.as_slice() else {
        panic!("expected only config.toml, got {files:?}");
    };
    assert_eq!(
        config.content,
        format!(
            "{}\n[mcp_servers.context7]\ncommand = \"npx\"\n",
            provider_config("OPENAI_API_KEY", "https://api.openai.com/v1")
        )
    );
}

#[test]
fn unknown_stream_shapes_degrade_to_log_without_failing_the_turn() {
    let mut parser = CodexEngine::new().parser();
    for line in [
        "not json at all",
        r#"{"type":"brand.new.thing","data":1}"#,
        r#"{"type":"turn.progress","data":1}"#,
        r#"{"type":"item.started","item":{"id":"item_9","type":"novel_item"}}"#,
        r#"{"type":"item.completed","payload":"no item object"}"#,
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }
    assert_eq!(parser.engine_session(), None, "nothing is harvested yet");
    assert_eq!(parser.finish(), TurnOutcome::default());
}

#[test]
fn a_turn_normalizes_to_its_command_final_text_and_usage() {
    let (events, outcome) = parse_fixture("exec/chain-1.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(text),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.call_id, "item_1");
    assert_eq!(started.args["command"], "/bin/bash -c 'echo hi'");
    assert_eq!(finished.call_id, "item_1");
    assert!(finished.ok, "exit 0 is ok");
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["aggregated_output"], "hi\n");
    assert_eq!(result["output"], "hi\n", "output rides beside it");
    assert_eq!(result["exit_code"], 0);
    assert_eq!(text.text, "reply 2");
    assert_eq!(text.r#final, Some(true));

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("01a2b0a5-5fda-7571-a522-f7a909d0c9da")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("reply 2"));
    assert!(!outcome.lost_session);
    assert_eq!(outcome.usage, Some(spent(2)), "codex reports no cost");
}

#[test]
fn an_exec_turn_reports_its_cached_input() {
    for (line, expected) in [
        (
            r#"{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":0,"output_tokens":2}}"#,
            Some(0),
        ),
        (
            r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#,
            None,
        ),
    ] {
        let usage = parse_lines(&[line]).1.usage.unwrap();
        assert_eq!(
            (usage.input_tokens, usage.cached_input_tokens),
            (10, expected)
        );
    }
}

#[test]
fn a_file_change_maps_to_edit_tool_events_with_the_path() {
    let (events, _) = parse_fixture("exec/tools.jsonl");

    let Some(Event::ToolStarted(started)) = events.first() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "edit");
    assert_eq!(started.call_id, "item_1");
    // The lock observer keys on the claude edit shape: `file_path` in args.
    assert_eq!(started.args["file_path"], "/workspace/a.txt");
    assert_eq!(started.args["kind"], "add");
    let (result, error) = call_end(&events, "item_1");
    assert_eq!(result.unwrap()["status"], "completed");
    assert_eq!(error, None);
}

#[test]
fn web_searches_map_to_paired_tool_events_with_queries() {
    let (events, outcome) = parse_fixture("exec/web-search.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(text),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "web_search");
    assert_eq!(started.args["query"], "codex release");
    assert_eq!(finished.call_id, started.call_id);
    assert!(finished.ok);
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["query"], "codex release");
    assert_eq!(result["action"]["type"], "search");
    assert!(
        result.get("results").is_none(),
        "a search without results carries none"
    );
    assert_eq!(text.text, "found it");
    assert_eq!(outcome.end, Some(TurnEnd::Completed));

    // Structured results, when the engine returns them, ride the
    // finished event on both drives.
    let results = serde_json::json!([
        {"title": "Release rust-v0.159.3", "url": "https://github.com/openai/codex/releases/tag/rust-v0.159.3"}
    ]);
    let (events, _) = parse_lines(&[
        r#"{"type":"item.completed","item":{"id":"ws_1","type":"web_search","query":"codex release","action":{"type":"search","query":"codex release","queries":null},"results":[{"title":"Release rust-v0.159.3","url":"https://github.com/openai/codex/releases/tag/rust-v0.159.3"}]}}"#,
    ]);
    let [Event::ToolStarted(_), Event::ToolFinished(done)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(done.result.as_ref().unwrap()["results"], results);

    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"item/completed","params":{"threadId":"th-1","turnId":"tu-1","item":{"type":"webSearch","id":"ws_1","query":"codex release","action":{"type":"search","query":"codex release","queries":null},"results":[{"title":"Release rust-v0.159.3","url":"https://github.com/openai/codex/releases/tag/rust-v0.159.3"}]}}}"#,
    );
    let [Event::ToolStarted(_), Event::ToolFinished(done)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(done.result.as_ref().unwrap()["results"], results);
}

#[test]
fn a_resume_re_emits_the_same_thread_id() {
    let (_, first) = parse_fixture("exec/chain-1.jsonl");
    let (_, resumed) = parse_fixture("exec/chain-2-resume.jsonl");

    assert_eq!(resumed.end, Some(TurnEnd::Completed));
    assert!(first.engine_session.is_some());
    assert_eq!(first.engine_session, resumed.engine_session);
}

#[test]
fn a_silently_truncated_stream_classifies_interrupted() {
    let (events, outcome) = parse_fixture("exec/interrupt.jsonl");

    // The stream ends on a dangling in_progress command: started, never
    // finished, no terminal event.
    let [Event::AgentText(_), Event::ToolStarted(started)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.args["command"], "/bin/bash -c 'sleep 45'");

    assert_eq!(outcome.end, Some(TurnEnd::Interrupted));
    assert_eq!(outcome.usage, None, "no turn.completed, no usage");
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("01a2b0bc-adc1-7852-bf36-c41321dff6cc"),
        "the thread id is harvested before the truncation"
    );
}

#[test]
fn a_failing_turn_logs_the_decoded_error_once_and_fails() {
    let (events, outcome) = parse_fixture("failing-turn.jsonl");

    let [Event::Log(item_error), Event::Log(fatal)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(item_error.level, "warn");
    assert!(item_error.message.contains("Model metadata"));
    // The fatal message is double-decoded: the JSON-encoded provider
    // error gives up its inner text, and `turn.failed` restating the
    // same message does not log a second time.
    assert_eq!(fatal.level, "error");
    assert!(
        fatal
            .message
            .contains("The 'zzz-not-a-model' model is not supported"),
        "not the raw encoded payload: {}",
        fatal.message
    );
    assert!(!fatal.message.contains("invalid_request_error\\\""));

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session, "a model error is not a lost thread");
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.final_text, None);
}

#[test]
fn a_rerouted_exec_turn_emits_one_divergence() {
    // The reroute complaint the engine emits when the API serves a
    // model other than the requested one, in its error-item shape.
    let (events, outcome) = parse_lines(&[
        r#"{"type":"thread.started","thread_id":"th-1"}"#,
        r#"{"type":"turn.started"}"#,
        r#"{"type":"item.completed","item":{"id":"item_0","type":"error","message":"model rerouted: gpt-5.3-codex -> gpt-5.2 (HighRiskCyberActivity)"}}"#,
        r#"{"type":"item.completed","item":{"id":"item_1","type":"error","message":"model rerouted: gpt-5.3-codex -> gpt-5.2 (HighRiskCyberActivity)"}}"#,
        r#"{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"done"}}"#,
        r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#,
    ]);
    // One event for the turn, from the record's own id pair; the
    // restated complaint adds nothing.
    assert_eq!(diverged(&events), vec![("gpt-5.3-codex", "gpt-5.2")]);
    // The reroute record and its reason never reach the normalized
    // stream as a log.
    for event in &events {
        if let Event::Log(log) = event {
            assert!(
                !log.message.contains("rerouted"),
                "the reroute record stays raw-log-only: {log:?}"
            );
        }
    }
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("done"));
}

#[test]
fn a_reroute_complaint_without_a_reason_stays_a_log() {
    // The engine's reroute message always closes with a parenthesized
    // reason; a message missing it is not the reroute shape and keeps
    // the ordinary error-item warn log.
    let (events, _) = parse_lines(&[
        r#"{"type":"item.completed","item":{"id":"item_0","type":"error","message":"model rerouted: gpt-5.3-codex -> gpt-5.2"}}"#,
    ]);
    assert!(diverged(&events).is_empty());
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("model rerouted"));
}

/// The captures in a directory under `tests/fixtures/codex`, by the path
/// the replay helpers take.
fn captures(dir: &str) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(common_turn::fixture_path("codex", dir))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .map(|path| Path::new(dir).join(path.file_name().unwrap()))
        .map(|name| name.to_str().unwrap().to_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn no_capture_line_degrades() {
    let mut old = captures("");
    old.retain(|name| !name.starts_with("native-child"));
    for (names, watched) in [
        (old, false),
        (captures("exec"), false),
        (captures("app-server"), true),
    ] {
        assert!(!names.is_empty());
        for name in names {
            let spec = TurnSpec {
                watched,
                ..spec(None)
            };
            for message in warnings(&parse_turn(&spec, &name).0) {
                assert!(
                    !message.contains("unrecognized engine output"),
                    "a line in {name} degraded: {message}"
                );
            }
        }
    }
}

/// The tool calls of a stream in the order they began: tool, call id, and
/// how each ended.
fn tool_calls(events: &[Event]) -> Vec<(&str, &str, Option<bool>)> {
    let mut calls: Vec<(&str, &str, Option<bool>)> = Vec::new();
    for event in events {
        match event {
            Event::ToolStarted(e) => calls.push((&e.tool, &e.call_id, None)),
            Event::ToolFinished(e) => {
                let call = calls.iter_mut().find(|call| call.1 == e.call_id);
                call.expect("the call began").2 = Some(e.ok);
            }
            _ => {}
        }
    }
    calls
}

/// The result and error a call ended with.
fn call_end<'a>(
    events: &'a [Event],
    call_id: &str,
) -> (Option<&'a serde_json::Value>, Option<&'a str>) {
    let end = events.iter().find_map(|event| match event {
        Event::ToolFinished(e) if e.call_id == call_id => Some(e),
        _ => None,
    });
    let end = end.expect("the call ended");
    (end.result.as_ref(), end.error.as_deref())
}

#[test]
fn exec_tool_items_map_to_tool_events_without_the_code_mode_wrapper() {
    let (events, outcome) = parse_fixture("exec/tools.jsonl");
    // Five `exec` calls wrap what the model ran in code mode. A
    // `tool_call` names its tool and nothing else.
    assert_eq!(
        tool_calls(&events),
        [
            ("edit", "item_1", Some(true)),
            ("mcp__kit__echo", "item_4", Some(true)),
            ("mcp__kit__bad", "item_6", Some(false)),
            ("clocksleep", "item_7", Some(true)),
            ("request_user_input_async", "item_9", Some(true)),
            ("list_agent_models", "item_10", Some(true)),
        ]
    );
    assert_eq!(call_end(&events, "item_7"), (None, None));
    assert_eq!(outcome.final_text.as_deref(), Some("done"));

    let (events, _) = parse_fixture("exec/command-fails.jsonl");
    assert_eq!(tool_calls(&events), [("bash", "item_1", Some(false))]);
    assert_eq!(call_end(&events, "item_1").0.unwrap()["exit_code"], 3);
}

#[test]
fn mcp_calls_read_the_same_on_both_drives() {
    let (exec, _) = parse_fixture("exec/tools.jsonl");
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let (app, _) = parse_turn(&watched, "app-server/tools.jsonl");
    for (tool, ok, text) in [
        ("mcp__kit__echo", true, "echo:hey"),
        ("mcp__kit__bad", false, "failed text"),
    ] {
        for (drive, events) in [("exec", &exec), ("app-server", &app)] {
            let calls = tool_calls(events);
            let call = calls.iter().find(|call| call.0 == tool).unwrap();
            assert_eq!(call.2, Some(ok), "{drive} {tool}");
            let (result, error) = call_end(events, call.1);
            if ok {
                let result = result.unwrap().as_object().unwrap();
                assert_eq!(result["content"][0]["text"], text, "{drive}");
                assert_eq!(result.get("structuredContent"), Some(&json!(null)));
                assert!(!result.contains_key("structured_content"), "{drive}");
                assert_eq!(error, None, "{drive}");
            } else {
                assert_eq!((result, error), (None, Some(text)), "{drive}");
            }
        }
    }
}

#[test]
fn exec_agent_calls_map_to_tool_events() {
    const CHILD: &str = "01a2ab22-8f25-7bb2-8d8d-0c26e6a726d3";
    let (events, outcome) = parse_fixture("exec/child-v1.jsonl");
    assert_eq!(
        tool_calls(&events),
        [
            ("spawn_agent", "item_0", Some(true)),
            ("wait", "item_1", Some(true)),
            ("send_input", "item_2", Some(true)),
            ("wait", "item_3", Some(true)),
            ("close_agent", "item_4", Some(true)),
        ]
    );
    let started = events.iter().find_map(|event| match event {
        Event::ToolStarted(e) => Some(&e.args),
        _ => None,
    });
    assert_eq!(started.unwrap()["prompt"], "Say hi\nsecond line");
    let spawned = call_end(&events, "item_0").0.unwrap();
    assert_eq!(spawned["receiver_thread_ids"], json!([CHILD]));
    let waited = call_end(&events, "item_1").0.unwrap();
    assert_eq!(waited["agents_states"][CHILD]["message"], "kid reply 1");
    assert_eq!(outcome.final_text.as_deref(), Some("root done"));

    // A `sub_agent_activity` item carries its kind alone, so it adds
    // nothing to the calls.
    let (events, _) = parse_fixture("exec/child-v2.jsonl");
    assert_eq!(
        tool_calls(&events),
        [
            ("spawn_agent", "item_0", Some(true)),
            ("wait", "item_1", Some(true)),
            ("wait", "item_4", Some(true)),
            ("collaborationlist_agents", "item_6", Some(true)),
        ]
    );
}

#[test]
fn a_codex_compaction_reports_the_context_before_and_after() {
    let resumed = TurnSpec {
        watched: true,
        ..spec(Some("th-1"))
    };
    let (events, compactions, outcome) = common_turn::parse_fixture_with_compactions(
        CodexEngine::new().turn_parser(&resumed),
        "codex",
        "app-server/compaction.jsonl",
    );
    // After the compaction codex reports an estimate of the new context.
    assert_eq!(
        compactions,
        [Compaction {
            tokens_before: 250_050,
            tokens_after: 10_787,
            trigger: None,
        }]
    );
    assert!(tool_calls(&events).is_empty());
    assert_eq!(outcome.final_text.as_deref(), Some("reply 3"));

    // Neither figure is known without a usage report.
    let mut parser = started_drive();
    let marker = |phase: &str| {
        json!({
            "method": format!("item/{phase}"),
            "params": {"threadId": "th-1", "turnId": "tu-1", "item": {"type": "contextCompaction", "id": "c-1"}},
        })
        .to_string()
    };
    assert!(parser.feed_line(&marker("started")).is_empty());
    let events = parser.feed_line(&marker("completed"));
    assert!(warnings(&events)[0].contains("unrecognized engine output"));
    assert!(parser.take_compactions().is_empty());
}

#[test]
fn a_watched_sleep_is_silent() {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let (events, _) = parse_turn(&watched, "app-server/sleep.jsonl");
    assert!(
        events.iter().all(|e| matches!(e, Event::AgentText(_))),
        "{events:?}"
    );
}

#[test]
fn the_thread_id_is_readable_after_the_first_line() {
    let mut parser = CodexParser::default();
    assert_eq!(parser.engine_session(), None);
    parser.feed_line(
        r#"{"type":"thread.started","thread_id":"019f493f-0396-7b13-8f9b-8aa235ada9ef"}"#,
    );
    assert_eq!(
        parser.engine_session().as_deref(),
        Some("019f493f-0396-7b13-8f9b-8aa235ada9ef"),
        "the id is available before the turn ends"
    );
}

/// The resume that finds no thread says so on stderr, ahead of any stream.
#[test]
fn a_failure_on_the_exec_stream_never_reads_as_a_lost_thread() {
    for message in [
        "no rollout found for thread id 019f0000-0000-7000-8000-000000000000",
        "Thread 019f4941-766b-7f41-9df9-1efdcb325846 not found",
        "The model `thread-9` does not exist",
    ] {
        let failed = json!({"type": "turn.failed", "error": {"message": message}}).to_string();
        let (_, outcome) = parse_lines(&[r#"{"type":"turn.started"}"#, &failed]);
        assert_eq!(outcome.end, Some(TurnEnd::Failed));
        assert!(!outcome.lost_session, "{message}");
    }

    // An unrelated fatal error still ends the turn failed, logged once,
    // without raising the signal.
    let (events, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"stream error: connection reset"}"#,
    ]);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(log.message.contains("connection reset"));
    assert_eq!(
        outcome.end,
        Some(TurnEnd::Failed),
        "the fatal error overrides the truncation reading"
    );
    assert!(!outcome.lost_session);
}

#[test]
fn usage_limit_failures_flag_the_turn_for_the_rate_limit_policy() {
    // The backend's usage-limit copy on a failed turn is the exec
    // stream's only rate-limit surface.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"turn.failed","error":{"message":"You've hit your usage limit. Try again at 3:45 PM."}}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the usage-limit copy is the signal");
    assert!(signal.detail.contains("usage limit"));

    // Later engine versions spell the copy with a typographic apostrophe.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        concat!(
            r#"{"type":"turn.failed","error":{"message":"You"#,
            "\u{2019}",
            r#"ve hit your usage limit. Try again at 3:45 PM."}}"#
        ),
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the typographic copy is the signal");
    assert!(signal.detail.contains("usage limit"));

    // A quota-coded 429 has its own copy.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"Quota exceeded. Check your plan and billing details."}"#,
        r#"{"type":"turn.failed","error":{"message":"Quota exceeded. Check your plan and billing details."}}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome.rate_limit.expect("the quota copy is the signal");
    assert!(signal.detail.starts_with("Quota exceeded."));

    // A provider rate limit the engine gave up retrying.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"rate limit exceeded: Rate limit reached for requests"}"#,
        r#"{"type":"turn.failed","error":{"message":"rate limit exceeded: Rate limit reached for requests"}}"#,
    ]);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the rate-limit copy is the signal");
    assert!(signal.detail.starts_with("rate limit exceeded: "));

    // A retry run exhausted by 429s classifies too.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"exceeded retry limit, last status: 429 Too Many Requests, request id: req_1"}"#,
    ]);
    assert!(outcome.rate_limit.is_some());

    // Retry exhaustion on any other status stays engine-death material,
    // even when a request id happens to contain 429.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"exceeded retry limit, last status: 500 Internal Server Error, request id: req_429abc"}"#,
    ]);
    assert_eq!(outcome.rate_limit, None);
}

#[test]
fn a_usage_limited_turn_flags_the_rate_limit_and_logs_its_copy_once() {
    let (events, outcome) = parse_fixture("rate-limited-turn.jsonl");

    // The backend states the usage-limit copy plainly, not as a
    // JSON-encoded provider payload: it reaches the log verbatim.
    let [Event::Log(fatal)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(fatal.level, "error");
    assert!(
        fatal.message.contains(
            "You've hit your usage limit. Visit https://chatgpt.com/codex/settings/usage"
        )
    );

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session);
    let signal = outcome
        .rate_limit
        .expect("the usage-limit copy is the signal");
    // The stated reset has passed, so the signal carries none.
    assert_eq!(signal.reset_unix, None);
    assert!(
        signal
            .detail
            .contains("try again at Aug 11th, 2026 3:28 AM")
    );
}

#[test]
fn a_usage_limited_turn_with_the_typographic_apostrophe_flags_the_rate_limit() {
    let (events, outcome) = parse_fixture("rate-limited-turn-typographic.jsonl");

    let [Event::Log(fatal)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(fatal.level, "error");
    assert!(
        fatal
            .message
            .contains("You\u{2019}ve hit your usage limit. Upgrade to Pro")
    );

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(!outcome.lost_session);
    let signal = outcome
        .rate_limit
        .expect("the usage-limit copy is the signal");
    assert!(signal.detail.contains("try again at 9:33 PM"));
}

#[test]
fn a_model_at_capacity_turn_flags_the_overload() {
    // Synthetic stream: rate-limited-turn.jsonl with its error copy
    // replaced by the engine's `CodexErr::ServerOverloaded` text.
    let (_, outcome) = parse_fixture("overloaded-turn-synthetic.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit, None);
    let signal = outcome.overload.expect("the capacity copy is the signal");
    assert_eq!(
        signal.detail,
        "Selected model is at capacity. Please try a different model."
    );

    // A 5xx retry run the engine did not type as overloaded stays
    // engine-death material.
    let (_, outcome) = parse_lines(&[
        r#"{"type":"turn.started"}"#,
        r#"{"type":"error","message":"exceeded retry limit, last status: 503 Service Unavailable, request id: req_1"}"#,
    ]);
    assert_eq!(outcome.overload, None);
}

#[test]
fn a_reasoning_turn_surfaces_the_summary_before_the_final_text() {
    let (events, outcome) = parse_fixture("exec/reasoning.jsonl");

    // The item arrives completed only - reasoning has no started
    // envelope on this stream - and carries its summary as `text`.
    let [Event::AgentReasoning(reasoning), Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(reasoning.summary, "**Adding the numbers**");
    assert_eq!(text.text, "4");
    assert_eq!(text.r#final, Some(true));

    // The reasoning item never stands in as the turn's answer.
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("4"));
}

#[test]
fn reasoning_items_fall_back_to_the_summary_field() {
    let mut parser = CodexParser::default();
    // The summary field stands in when text is absent.
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_1","type":"reasoning","summary":"a summary form"}}"#,
    );
    let [Event::AgentReasoning(reasoning)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(reasoning.summary, "a summary form");

    // Neither field present degrades to nothing, not a failure.
    let events =
        parser.feed_line(r#"{"type":"item.completed","item":{"id":"item_2","type":"reasoning"}}"#);
    assert!(events.is_empty(), "unexpected events: {events:?}");
}

#[test]
fn item_updated_reads_as_a_started_refresh() {
    let mut parser = CodexParser::default();
    let updated = r#"{"type":"item.updated","item":{"id":"item_1","type":"command_execution","command":"ls","aggregated_output":"","exit_code":null,"status":"in_progress"}}"#;
    let events = parser.feed_line(updated);
    let [Event::ToolStarted(started)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.tool, "bash");

    // A refresh of an already-started item announces nothing new.
    assert!(parser.feed_line(updated).is_empty());
    let events = parser.feed_line(
        r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"ls","status":"in_progress"}}"#,
    );
    assert!(events.is_empty(), "no duplicate start: {events:?}");

    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"ls","aggregated_output":"a b\n","exit_code":0,"status":"completed"}}"#,
    );
    let [Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert!(finished.ok);
}

#[test]
fn a_completed_item_backfills_a_start_the_stream_never_carried() {
    let mut parser = CodexParser::default();
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_3","type":"command_execution","command":"false","aggregated_output":"","exit_code":1,"status":"failed"}}"#,
    );
    let [Event::ToolStarted(started), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.call_id, "item_3");
    assert_eq!(finished.call_id, "item_3");
    assert!(!finished.ok, "a nonzero exit is not ok");
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["exit_code"], 1);
    assert_eq!(result["output"], "");
}

#[test]
fn a_multi_change_file_item_emits_one_edit_per_path() {
    let mut parser = CodexParser::default();
    let events = parser.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_4","type":"file_change","changes":[{"path":"/workspace/a.txt","kind":"add"},{"path":"/workspace/b.txt","kind":"update"}],"status":"completed"}}"#,
    );
    let paths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => t.args["file_path"].as_str(),
            Event::ToolFinished(_) => None,
            _ => panic!("unexpected event: {e:?}"),
        })
        .collect();
    assert_eq!(paths, vec!["/workspace/a.txt", "/workspace/b.txt"]);
    let call_ids: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t.call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(call_ids, vec!["item_4", "item_4:1"]);
}

#[test]
fn benign_stderr_is_suppressed_and_the_rest_surfaces() {
    assert_eq!(stderr_event("Reading prompt from stdin..."), None);
    assert_eq!(stderr_event("No prompt provided via stdin."), None);
    assert_eq!(stderr_event(""), None);
    assert_eq!(stderr_event("   "), None);
    // ANSI decoration does not defeat the benign match.
    assert_eq!(
        stderr_event("\u{1b}[2mReading prompt from stdin...\u{1b}[0m"),
        None
    );
    // The app-server's startup bubblewrap complaint is timestamped, so
    // the benign match is a substring, not a prefix.
    assert_eq!(
        stderr_event(
            "2026-07-11T03:45:19.258164Z ERROR codex_app_server: Codex could not find \
             bubblewrap on PATH. Install bubblewrap with your OS package manager. See the \
             sandbox prerequisites: \
             https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex \
             will use the bundled bubblewrap in the meantime."
        ),
        None
    );

    let Some(Event::Log(log)) = stderr_event("Error loading config.toml: unknown key `web_serch`")
    else {
        panic!("a config complaint must surface");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("Error loading config.toml"));

    // Unrecognized lines surface ANSI-stripped.
    let Some(Event::Log(log)) = stderr_event("\u{1b}[31msomething went sideways\u{1b}[0m") else {
        panic!("an unrecognized line must surface");
    };
    assert!(log.message.contains("something went sideways"));
    assert!(!log.message.contains('\u{1b}'), "ANSI stays out of the log");
}

#[test]
fn the_stderr_feed_classifies_lines_and_raises_the_lost_signal() {
    let mut parser = CodexParser::default();

    // Benign plumbing notes yield nothing.
    assert_eq!(parser.feed_stderr_line("Reading prompt from stdin..."), []);

    // Meaningful lines surface as log events, ANSI-stripped.
    let events = parser.feed_stderr_line("\u{1b}[31msomething went sideways\u{1b}[0m");
    let [Event::Log(log)] = events.as_slice() else {
        panic!("a meaningful line must surface, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "codex stderr: something went sideways");

    // The lost-thread failure of a resume rides stderr and raises the
    // lost-session signal alongside its log event.
    let events = parser.feed_stderr_line(
        "Error: thread/resume: thread/resume failed: no rollout found for thread id \
         019f0000-0000-7000-8000-000000000000 (code -32600)",
    );
    assert!(
        matches!(events.as_slice(), [Event::Log(_)]),
        "the failure line still logs, got {events:?}"
    );
    let outcome = Box::new(parser).finish();
    assert!(outcome.lost_session);
    // Stderr alone reports no terminal event; the exit status classifies
    // the turn.
    assert_eq!(outcome.end, None);
}

/// What codex logs on stderr as it exits after a turn it was stopped in.
const RECORDING_FAILED: &str = "2026-12-25T04:29:53.354244Z ERROR codex_core::session: failed \
    to record rollout items: thread 019f0000-0000-7000-8000-000000000000 not found";

#[test]
fn a_thread_that_opened_is_not_lost_whatever_stderr_says() {
    let opened = r#"{"type":"thread.started","thread_id":"019f0000-0000-7000-8000-000000000000"}"#;
    // The two streams are read apart, so either line can come first.
    for stderr_first in [false, true] {
        let mut parser = CodexParser::default();
        if stderr_first {
            parser.feed_stderr_line(RECORDING_FAILED);
        }
        parser.feed_line(opened);
        parser.feed_line(r#"{"type":"turn.started"}"#);
        if !stderr_first {
            let events = parser.feed_stderr_line(RECORDING_FAILED);
            assert!(matches!(events.as_slice(), [Event::Log(_)]));
        }
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, Some(TurnEnd::Interrupted));
        assert!(!outcome.lost_session, "stderr first: {stderr_first}");
    }

    let mut drive = started_drive();
    drive.feed_stderr_line(RECORDING_FAILED);
    assert!(!Box::new(drive).finish().lost_session);
}

fn profile_in(dir: &Path) -> ctx::engine::Profile {
    ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.to_owned(),
    }
}

/// Writes an executable stand-in for `codex app-server` next to the
/// profile. It records its `CODEX_HOME` and the credential copy it was
/// given into the profile directory (the disposable home it runs in is
/// gone once the query ends), runs any extra shell, and hands over to
/// the fake engine, which plays `script`, or the file the extra shell
/// named in `$script`.
fn scripted_app_server(dir: &Path, prelude: &str, script: &str) -> std::path::PathBuf {
    let record = dir.display();
    let played = dir.join("app-server.script");
    fs::write(&played, script).unwrap();
    let mut engine = std::env::current_exe().unwrap();
    engine.pop();
    engine.set_file_name("ctx-fake-engine");
    let stand_in = format!(
        "#!/bin/sh\nprintf '%s' \"$CODEX_HOME\" > \"{record}/seen-home\"\n\
         cp \"$CODEX_HOME/auth.json\" \"{record}/seen-auth\"\nscript=\"{}\"\n\
         {prelude}exec \"{}\" \"$script\"\n",
        played.display(),
        engine.display()
    );
    write_script(&dir.join("codex"), &stand_in)
}

/// The script of a server that records everything it reads into the
/// profile directory, plays the given lines once the handshake arrives,
/// and stays up until stdin EOF, the real server's shutdown signal.
fn answers(dir: &Path, responses: &[&str]) -> String {
    format!(
        "#record {}/seen-stdin\n#await initialize 1\n{}\n#drain\n",
        dir.display(),
        responses.join("\n")
    )
}

fn fake_app_server(dir: &Path, prelude: &str, responses: &[&str]) -> std::path::PathBuf {
    scripted_app_server(dir, prelude, &answers(dir, responses))
}

/// Like [`fake_app_server`], but the first invocation plays `first` and
/// every later one plays `rest`: each `model/list` page spawns a fresh
/// server, so pagination needs per-invocation responses.
fn fake_paged_app_server(dir: &Path, first: &[&str], rest: &[&str]) -> std::path::PathBuf {
    let later = dir.join("later.script");
    fs::write(&later, answers(dir, rest)).unwrap();
    let paged = dir.join("paged");
    let prelude = format!(
        "[ -f \"{0}\" ] && script=\"{1}\"\n: > \"{0}\"\n",
        paged.display(),
        later.display()
    );
    fake_app_server(dir, &prelude, first)
}

fn write_script(path: &Path, script: &str) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;

    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    path.to_owned()
}

/// The probed shape of the `account/rateLimits/read` result.
const RATE_LIMITS_RESULT: &str = r#"{"rateLimits":{"limitId":"codex","limitName":null,"primary":{"usedPercent":12.5,"windowDurationMins":300,"resetsAt":1785600105},"secondary":null,"credits":{"hasCredits":true,"unlimited":false,"balance":"0"},"individualLimit":null,"planType":"plus","rateLimitReachedType":null},"rateLimitsByLimitId":{}}"#;

#[tokio::test]
async fn usage_queries_the_app_server_and_returns_the_reading() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        "",
        &[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#,
            r#"{"method":"remoteControl/status/changed","params":{"status":"disabled"}}"#,
            &read_response,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let usage = engine.usage(&profile_in(dir.path())).await.unwrap();
    assert_eq!(
        usage.detail,
        serde_json::from_str::<serde_json::Value>(RATE_LIMITS_RESULT).unwrap()
    );
    assert!(usage.fetched_at > 0);

    // The server ran in a disposable home seeded with the profile's
    // credential artifact, removed once the query ended.
    let seen_home = fs::read_to_string(dir.path().join("seen-home")).unwrap();
    assert_ne!(Path::new(&seen_home), dir.path());
    assert!(!Path::new(&seen_home).exists(), "{seen_home} lingers");
    let seen_auth = fs::read_to_string(dir.path().join("seen-auth")).unwrap();
    assert_eq!(seen_auth, r#"{"OPENAI_API_KEY":"k"}"#);

    // The wire carried the handshake and the read, in order.
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    let methods: Vec<String> = stdin
        .lines()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line).unwrap()["method"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        methods,
        ["initialize", "initialized", "account/rateLimits/read"]
    );
}

#[tokio::test]
async fn usage_strips_the_account_id_and_upsell_banner() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let mut reading: serde_json::Value = serde_json::from_str(RATE_LIMITS_RESULT).unwrap();
    reading["ordinaryUsageAllowed"] = serde_json::json!(true);
    let mut served = reading.clone();
    served["accountId"] = serde_json::json!("acct-123");
    served["rateLimitUpsell"] =
        serde_json::json!({"title": "Upgrade", "cta_url": "https://example.com"});
    let read_response = serde_json::json!({"id": 2, "result": served}).to_string();
    let bin = fake_app_server(
        dir.path(),
        "",
        &[r#"{"id":1,"result":{"userAgent":"codex"}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let usage = engine.usage(&profile_in(dir.path())).await.unwrap();
    assert_eq!(usage.detail, reading);

    // The read asks the backend to skip the reset-credit detail lookup.
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    let read: serde_json::Value = serde_json::from_str(stdin.lines().nth(2).unwrap()).unwrap();
    assert_eq!(read["method"], "account/rateLimits/read");
    assert_eq!(
        read["params"],
        serde_json::json!({"excludeResetCreditDetails": true})
    );
}

#[tokio::test]
async fn usage_copies_a_token_refresh_back_into_the_profile() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    // The stand-in refreshes its credential copy before answering.
    let bin = fake_app_server(
        dir.path(),
        "printf '%s' '{\"OPENAI_API_KEY\":\"k2\"}' > \"$CODEX_HOME/auth.json\"\n",
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    engine.usage(&profile_in(dir.path())).await.unwrap();
    let auth = fs::read_to_string(dir.path().join("auth.json")).unwrap();
    assert_eq!(auth, r#"{"OPENAI_API_KEY":"k2"}"#);
}

#[tokio::test]
async fn usage_never_clobbers_a_profile_refreshed_meanwhile() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    // A concurrent turn rewrote the profile while the query refreshed
    // its own copy; the profile's newer artifact wins.
    let prelude = format!(
        "printf '%s' '{{\"OPENAI_API_KEY\":\"k2\"}}' > \"$CODEX_HOME/auth.json\"\n\
         printf '%s' '{{\"OPENAI_API_KEY\":\"k3\"}}' > \"{}/auth.json\"\n",
        dir.path().display()
    );
    let bin = fake_app_server(
        dir.path(),
        &prelude,
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    engine.usage(&profile_in(dir.path())).await.unwrap();
    let auth = fs::read_to_string(dir.path().join("auth.json")).unwrap();
    assert_eq!(auth, r#"{"OPENAI_API_KEY":"k3"}"#);
}

#[tokio::test]
async fn usage_reports_a_rate_limit_read_error_as_an_engine_error() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let bin = fake_app_server(
        dir.path(),
        "",
        &[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#,
            r#"{"id":2,"error":{"code":-32000,"message":"not signed in"}}"#,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let err = engine.usage(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("not signed in"), "{message}");
}

#[tokio::test]
async fn usage_reports_a_server_that_ends_before_answering() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    // The stand-in answers the handshake and exits.
    let bin = scripted_app_server(dir.path(), "", "{\"id\":1,\"result\":{}}\n");
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let err = engine.usage(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("before answering"), "{message}");
}

#[tokio::test]
async fn usage_without_credentials_names_the_missing_login() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new().with_app_server_binary(dir.path().join("nonexistent"));

    let err = engine.usage(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("log the profile in"), "{message}");
}

#[tokio::test]
async fn usage_without_binary_wiring_stays_unsupported() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();

    let err = CodexEngine::new()
        .usage(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let EngineError::Unsupported { op } = err else {
        panic!("unexpected error {err:?}");
    };
    assert_eq!(op, "usage");
}

/// A prelude line for [`fake_app_server`] that appends one `x` to the
/// profile's `spawns` file per invocation, so tests can count spawns.
fn counting_prelude(dir: &Path) -> String {
    format!("printf 'x' >> \"{}/spawns\"\n", dir.display())
}

fn spawns(dir: &Path) -> String {
    fs::read_to_string(dir.join("spawns")).unwrap()
}

#[tokio::test]
async fn repeated_usage_within_the_window_spawns_the_app_server_once() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        &counting_prelude(dir.path()),
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);
    let profile = profile_in(dir.path());
    let expected = serde_json::from_str::<serde_json::Value>(RATE_LIMITS_RESULT).unwrap();

    // Concurrent callers collapse onto one query rather than spawning
    // app-servers in parallel.
    let (a, b) = tokio::join!(engine.usage(&profile), engine.usage(&profile));
    assert_eq!(a.unwrap().detail, expected);
    assert_eq!(b.unwrap().detail, expected);
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);
    assert_eq!(spawns(dir.path()), "x");
}

#[tokio::test]
async fn a_failed_usage_within_the_window_is_not_respawned() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let bin = fake_app_server(
        dir.path(),
        &counting_prelude(dir.path()),
        &[
            r#"{"id":1,"result":{}}"#,
            r#"{"id":2,"error":{"code":-32000,"message":"not signed in"}}"#,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);
    let profile = profile_in(dir.path());

    let first = engine.usage(&profile).await.unwrap_err().to_string();
    let second = engine.usage(&profile).await.unwrap_err().to_string();
    assert!(first.contains("not signed in"), "{first}");
    assert_eq!(second, first);
    assert_eq!(spawns(dir.path()), "x");
}

#[tokio::test]
async fn a_cached_usage_reading_expires_after_the_window() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        &counting_prelude(dir.path()),
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new()
        .with_app_server_binary(bin)
        .with_usage_window(std::time::Duration::from_secs(2));
    let profile = profile_in(dir.path());

    engine.usage(&profile).await.unwrap();
    engine.usage(&profile).await.unwrap();
    assert_eq!(spawns(dir.path()), "x");

    // Aged past the window, the next read spawns a fresh query.
    tokio::time::sleep(std::time::Duration::from_millis(2_500)).await;
    engine.usage(&profile).await.unwrap();
    assert_eq!(spawns(dir.path()), "xx");
}

#[tokio::test]
async fn rewritten_credentials_expire_the_cached_usage() {
    let dir = tempfile::tempdir().unwrap();
    let auth = dir.path().join("auth.json");
    fs::write(&auth, r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        &counting_prelude(dir.path()),
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);
    let profile = profile_in(dir.path());

    engine.usage(&profile).await.unwrap();
    engine.usage(&profile).await.unwrap();
    assert_eq!(spawns(dir.path()), "x");

    // A fresh login rewrites the credential artifact; the moved mtime
    // expires the cached reading and the next read queries fresh. The
    // sleep keeps the two writes on distinct mtimes.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    fs::write(&auth, r#"{"OPENAI_API_KEY":"k2"}"#).unwrap();
    engine.usage(&profile).await.unwrap();
    assert_eq!(spawns(dir.path()), "xx");
}

#[tokio::test]
async fn logout_drops_the_cached_usage_reading() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let read_response = format!(r#"{{"id":2,"result":{RATE_LIMITS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        &counting_prelude(dir.path()),
        &[r#"{"id":1,"result":{}}"#, &read_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);
    let profile = profile_in(dir.path());

    // Prime the cache with a good reading.
    engine.usage(&profile).await.unwrap();

    // Logout drops the cached reading with the credentials: the next
    // read reaches for the removed artifact and errs instead of
    // serving the logged-out profile's quota.
    engine.logout(&profile).await.unwrap();
    let err = engine.usage(&profile).await.unwrap_err().to_string();
    assert!(err.contains("log the profile in"), "{err}");
    assert_eq!(spawns(dir.path()), "x");
}

/// The probed shape of one `model/list` result page, a hidden entry
/// included.
const MODELS_RESULT: &str = r#"{"data":[{"id":"gpt-5.6-terra","model":"gpt-5.6-terra","displayName":"GPT-5.6 Terra","hidden":false,"isDefault":true,"defaultReasoningEffort":"medium"},{"id":"gpt-5.4-mini","model":"gpt-5.4-mini","hidden":false,"isDefault":false},{"id":"gpt-hidden","displayName":"Hidden","hidden":true}],"nextCursor":null}"#;

#[tokio::test]
async fn models_queries_the_app_server_and_maps_the_catalog() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let list_response = format!(r#"{{"id":2,"result":{MODELS_RESULT}}}"#);
    let bin = fake_app_server(
        dir.path(),
        "",
        &[r#"{"id":1,"result":{"userAgent":"codex"}}"#, &list_response],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    assert_eq!(
        models,
        vec![
            ctx::engine::ModelInfo {
                id: "gpt-5.6-terra".to_owned(),
                display_name: Some("GPT-5.6 Terra".to_owned()),
            },
            ctx::engine::ModelInfo {
                id: "gpt-5.4-mini".to_owned(),
                display_name: None,
            },
        ],
        "hidden entries stay out; display names map when present"
    );

    // The wire carried the handshake and the list request, in order,
    // cursorless on the first page.
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    let frames: Vec<serde_json::Value> = stdin
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let methods: Vec<&str> = frames
        .iter()
        .map(|f| f["method"].as_str().unwrap())
        .collect();
    assert_eq!(methods, ["initialize", "initialized", "model/list"]);
    assert_eq!(frames[2]["params"], serde_json::json!({}));
}

#[tokio::test]
async fn models_follows_the_cursor_across_pages() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    // The first page reports more behind the `c1` cursor; the second is
    // terminal.
    let bin = fake_paged_app_server(
        dir.path(),
        &[
            r#"{"id":1,"result":{}}"#,
            r#"{"id":2,"result":{"data":[{"id":"m1","displayName":"M One"}],"nextCursor":"c1"}}"#,
        ],
        &[
            r#"{"id":1,"result":{}}"#,
            r#"{"id":2,"result":{"data":[{"id":"m2","displayName":"M Two"}],"nextCursor":null}}"#,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["m1", "m2"]);

    // The second page's request carried the first page's cursor.
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    let cursors: Vec<serde_json::Value> = stdin
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|f| f["method"] == "model/list")
        .map(|f| f["params"]["cursor"].clone())
        .collect();
    assert_eq!(cursors, [serde_json::Value::Null, serde_json::json!("c1")]);
}

#[tokio::test]
async fn a_stuck_models_cursor_ends_the_listing() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    // Every page claims more behind the same cursor; the listing stops
    // instead of looping, and the repeated entry appears once.
    let bin = fake_app_server(
        dir.path(),
        "",
        &[
            r#"{"id":1,"result":{}}"#,
            r#"{"id":2,"result":{"data":[{"id":"m1"}],"nextCursor":"c1"}}"#,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["m1"]);
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    let lists = stdin
        .lines()
        .filter(|line| line.contains("model/list"))
        .count();
    assert_eq!(lists, 2, "the repeated cursor is followed exactly once");
}

#[tokio::test]
async fn models_reports_a_server_that_ends_before_answering() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    // The stand-in answers the handshake and exits.
    let bin = scripted_app_server(dir.path(), "", "{\"id\":1,\"result\":{}}\n");
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let err = engine.models(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("before answering"), "{message}");
}

#[tokio::test]
async fn models_without_credentials_names_the_missing_login() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new().with_app_server_binary(dir.path().join("nonexistent"));

    let err = engine.models(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("log the profile in"), "{message}");
}

#[tokio::test]
async fn models_without_binary_wiring_stays_unsupported() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let engine = CodexEngine::new();
    assert_eq!(engine.id().as_str(), "codex");

    let err = engine.models(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Unsupported { op } = err else {
        panic!("unexpected error {err:?}");
    };
    assert_eq!(op, "models");
}

/// A models cache in codex's on-disk shape (entries keyed by `slug`)
/// whose `context_window` and `max_context_window` diverge, so a read
/// of the wrong field is visible.
const MODELS_CACHE: &str = r#"{"models":[{"slug":"gpt-5.5","context_window":272000,"max_context_window":1000000,"effective_context_window_percent":95,"truncation_policy":{"mode":"tokens","limit":10000}}]}"#;

#[tokio::test]
async fn usable_window_reads_the_profile_cache_with_context_window() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("models_cache.json"), MODELS_CACHE).unwrap();
    // No app-server wiring: a cache hit needs no refresh.
    let engine = CodexEngine::new();

    let window = engine
        .usable_window("gpt-5.5", &profile_in(dir.path()))
        .await;
    // floor(272000 x 95 / 100); the diverging max_context_window would
    // have given 950000.
    assert_eq!(window, Some(258_400));
}

#[tokio::test]
async fn usable_window_refreshes_a_missing_cache_and_copies_it_back() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    // The stand-in writes the cache into its disposable home, as the
    // real server's model/list fetch does.
    let prelude = format!("printf '%s' '{MODELS_CACHE}' > \"$CODEX_HOME/models_cache.json\"\n");
    let bin = fake_app_server(
        dir.path(),
        &prelude,
        &[
            r#"{"id":1,"result":{}}"#,
            r#"{"id":2,"result":{"data":[],"nextCursor":null}}"#,
        ],
    );
    let engine = CodexEngine::new().with_app_server_binary(bin);

    let window = engine
        .usable_window("gpt-5.5", &profile_in(dir.path()))
        .await;
    assert_eq!(window, Some(258_400));

    // One model/list query rode the wire, and the fetched cache landed
    // in the profile.
    let stdin = fs::read_to_string(dir.path().join("seen-stdin")).unwrap();
    assert!(stdin.contains("model/list"), "{stdin}");
    let cache = fs::read_to_string(dir.path().join("models_cache.json")).unwrap();
    assert_eq!(cache, MODELS_CACHE);
}

#[tokio::test]
async fn usable_window_is_none_when_the_cache_and_refresh_both_fail() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
    let engine = CodexEngine::new().with_app_server_binary(dir.path().join("nonexistent"));

    // No cache at all, and the refresh cannot spawn.
    let window = engine
        .usable_window("gpt-5.5", &profile_in(dir.path()))
        .await;
    assert_eq!(window, None);

    // A cache without the model triggers the same failing refresh.
    fs::write(dir.path().join("models_cache.json"), MODELS_CACHE).unwrap();
    let window = engine
        .usable_window("gpt-6-missing", &profile_in(dir.path()))
        .await;
    assert_eq!(window, None);
}

/// A synthetic unsigned JWT whose payload is `{"exp":1000}`: long lapsed.
const LAPSED_JWT: &str = "eyJhbGciOiJub25lIn0.eyJleHAiOjEwMDB9.sig";

/// A synthetic unsigned JWT whose payload is `{"exp":4102444800}`: unix
/// seconds in 2100.
const VALID_JWT: &str = "eyJhbGciOiJub25lIn0.eyJleHAiOjQxMDI0NDQ4MDB9.sig";

/// A synthetic unsigned JWT whose payload is
/// `{"email":"dev@example.com","exp":4102444800}`.
const EMAIL_JWT: &str =
    "eyJhbGciOiJub25lIn0.eyJlbWFpbCI6ImRldkBleGFtcGxlLmNvbSIsImV4cCI6NDEwMjQ0NDgwMH0.sig";

/// A synthetic unsigned JWT whose payload carries the root `email` plus
/// a `https://api.openai.com/auth` claim object with `chatgpt_plan_type`
/// `"plus"`, `chatgpt_subscription_active_until`
/// `"2027-03-15T00:00:00Z"`, and `chatgpt_subscription_active_start`
/// `"2026-03-15T00:00:00Z"`.
const SUBSCRIPTION_JWT: &str = "eyJhbGciOiJub25lIn0.eyJlbWFpbCI6ImRldkBleGFtcGxlLmNvbSIsImh0dHBzOi8vYXBpLm9wZW5haS5jb20vYXV0aCI6eyJjaGF0Z3B0X3BsYW5fdHlwZSI6InBsdXMiLCJjaGF0Z3B0X3N1YnNjcmlwdGlvbl9hY3RpdmVfdW50aWwiOiIyMDI3LTAzLTE1VDAwOjAwOjAwWiIsImNoYXRncHRfc3Vic2NyaXB0aW9uX2FjdGl2ZV9zdGFydCI6IjIwMjYtMDMtMTVUMDA6MDA6MDBaIn0sImV4cCI6NDEwMjQ0NDgwMH0.sig";

/// A synthetic unsigned JWT whose payload spells the subscription
/// claims at the root instead of under the namespaced claim object.
const ROOT_CLAIMS_JWT: &str = "eyJhbGciOiJub25lIn0.eyJlbWFpbCI6ImRldkBleGFtcGxlLmNvbSIsImNoYXRncHRfcGxhbl90eXBlIjoicGx1cyIsImNoYXRncHRfc3Vic2NyaXB0aW9uX2FjdGl2ZV91bnRpbCI6IjIwMjctMDMtMTVUMDA6MDA6MDBaIn0.sig";

/// A synthetic unsigned JWT whose namespaced claim object carries only
/// empty-string subscription values.
const EMPTY_CLAIMS_JWT: &str = "eyJhbGciOiJub25lIn0.eyJodHRwczovL2FwaS5vcGVuYWkuY29tL2F1dGgiOnsiY2hhdGdwdF9wbGFuX3R5cGUiOiIiLCJjaGF0Z3B0X3N1YnNjcmlwdGlvbl9hY3RpdmVfdW50aWwiOiIiLCJjaGF0Z3B0X3N1YnNjcmlwdGlvbl9hY3RpdmVfc3RhcnQiOiIifX0.sig";

#[tokio::test]
async fn auth_status_reports_a_missing_auth_file_as_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let status = CodexEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap();
    assert_eq!(status, AuthStatus::Unauthenticated);
}

#[tokio::test]
async fn auth_status_reads_the_chatgpt_token_shape() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    let chatgpt = serde_json::json!({
        "auth_mode": "chatgpt",
        "tokens": {
            "id_token": VALID_JWT,
            "access_token": "a",
            "refresh_token": "r",
            "account_id": "acct",
        },
        "last_refresh": "2026-07-09T00:00:00Z",
    });
    fs::write(&path, chatgpt.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // Lapsed tokens with a refresh token are still usable: codex renews
    // them in place on next use, so this is not a re-login.
    let refreshable = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
        "refresh_token": "r",
    }});
    fs::write(&path, refreshable.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // Lapsed tokens with no refresh token need a fresh login.
    let expired = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
    }});
    fs::write(&path, expired.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // An empty refresh token is not a usable refresh token.
    let empty_refresh = serde_json::json!({"tokens": {
        "id_token": LAPSED_JWT,
        "access_token": "a",
        "refresh_token": "",
    }});
    fs::write(&path, empty_refresh.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Expired
    );

    // A file without credentials carries no auth.
    fs::write(&path, "{}").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
}

#[tokio::test]
async fn auth_status_reports_an_api_key_as_authenticated() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    let api_key = serde_json::json!({
        "auth_mode": "apikey",
        "OPENAI_API_KEY": "sk-synthetic",
        "last_refresh": "2026-07-09T00:00:00Z",
    });
    fs::write(&path, api_key.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // An API key does not expire; lapsed ChatGPT tokens alongside it do
    // not demote the status.
    let mixed = serde_json::json!({
        "OPENAI_API_KEY": "sk-synthetic",
        "tokens": {"id_token": LAPSED_JWT, "access_token": "a"},
    });
    fs::write(&path, mixed.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    // An empty API key is not a credential.
    fs::write(&path, r#"{"OPENAI_API_KEY": ""}"#).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );
}

#[tokio::test]
async fn account_decodes_the_identity_claims_from_the_id_token() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    // No auth file yet: identity unknown.
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // Email alone, no subscription claim object.
    let chatgpt = serde_json::json!({"tokens": {
        "id_token": EMAIL_JWT,
        "access_token": "a",
        "refresh_token": "r",
    }});
    fs::write(&path, chatgpt.to_string()).unwrap();
    assert_eq!(
        engine.account(&profile).await,
        AccountInfo {
            email: Some("dev@example.com".into()),
            ..AccountInfo::default()
        }
    );

    // The full identity: email at the root, plan and subscription
    // instants under the namespaced claim object.
    let subscribed = serde_json::json!({"tokens": {
        "id_token": SUBSCRIPTION_JWT,
        "access_token": "a",
        "refresh_token": "r",
    }});
    fs::write(&path, subscribed.to_string()).unwrap();
    assert_eq!(
        engine.account(&profile).await,
        AccountInfo {
            email: Some("dev@example.com".into()),
            plan: Some("plus".into()),
            paid_until: Some("2027-03-15T00:00:00Z".into()),
            subscribed_since: Some("2026-03-15T00:00:00Z".into()),
        }
    );

    // Subscription claims spelled at the payload root are not the
    // namespaced claim object and name nothing.
    let root_claims = serde_json::json!({"tokens": {"id_token": ROOT_CLAIMS_JWT}});
    fs::write(&path, root_claims.to_string()).unwrap();
    assert_eq!(
        engine.account(&profile).await,
        AccountInfo {
            email: Some("dev@example.com".into()),
            ..AccountInfo::default()
        }
    );

    // Empty-string claim values are no identity.
    let empty_claims = serde_json::json!({"tokens": {"id_token": EMPTY_CLAIMS_JWT}});
    fs::write(&path, empty_claims.to_string()).unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
}

#[tokio::test]
async fn account_defaults_on_missing_tokens_and_malformed_payloads() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");

    // API-key auth carries no tokens and names no email.
    fs::write(&path, r#"{"OPENAI_API_KEY": "sk-synthetic"}"#).unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // A token payload without the email claim.
    fs::write(
        &path,
        serde_json::json!({"tokens": {"id_token": VALID_JWT}}).to_string(),
    )
    .unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // An empty email claim is no email: payload {"email":""}.
    let empty = "eyJhbGciOiJub25lIn0.eyJlbWFpbCI6IiJ9.sig";
    fs::write(
        &path,
        serde_json::json!({"tokens": {"id_token": empty}}).to_string(),
    )
    .unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // A payload that is not base64url, and one that decodes to non-json
    // (payload "not json").
    for token in ["h.!!!.s", "eyJhbGciOiJub25lIn0.bm90IGpzb24.sig", "no-dots"] {
        fs::write(
            &path,
            serde_json::json!({"tokens": {"id_token": token}}).to_string(),
        )
        .unwrap();
        assert_eq!(engine.account(&profile).await, AccountInfo::default());
    }

    // Unparseable auth json degrades to unknown, never an error.
    fs::write(&path, "{not json").unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
}

#[tokio::test]
async fn logout_removes_the_auth_file_and_status_reads_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let engine = CodexEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join("auth.json");
    fs::write(&path, r#"{"OPENAI_API_KEY": "sk-synthetic"}"#).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    engine.logout(&profile).await.unwrap();
    assert!(!path.exists(), "the auth file survived logout");
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated
    );

    // Logging out the logged-out profile stays ok.
    engine.logout(&profile).await.unwrap();
}

/// A scripted `login --device-auth`: ANSI-colored banner, verification
/// URL and one-time code, immediate approval, clean exit.
const DEVICE_SCRIPT_OK: &str = "\u{1b}[1mSign in to ChatGPT\u{1b}[0m\n\
    1. Visit \u{1b}[36mhttps://auth.openai.com/codex/device\u{1b}[0m\n\
    2. Enter code \u{1b}[1mCDXK-7PQRS\u{1b}[0m (expires in 15 minutes)\n\
    Successfully logged in\n\
    #exit 0\n";

/// A scripted `login --device-auth` whose code expires unapproved.
const DEVICE_SCRIPT_EXPIRED: &str = "1. Visit https://auth.openai.com/codex/device\n\
    2. Enter code CDXK-7PQRS (expires in 15 minutes)\n\
    Error logging in with device code: device auth timed out after 15 minutes\n\
    #exit 1\n";

/// A scripted `login --device-auth` that polls forever.
const DEVICE_SCRIPT_POLLING: &str = "1. Visit https://auth.openai.com/codex/device\n\
    2. Enter code CDXK-7PQRS (expires in 15 minutes)\n\
    #sleep 600000\n\
    #exit 0\n";

/// A scripted `login --with-api-key`: blocks reading the key from
/// stdin, echoes it, exits clean.
const API_KEY_SCRIPT_OK: &str = "#stdin\nSuccessfully logged in\n#exit 0\n";

/// A scripted `login --with-api-key` that rejects the key.
const API_KEY_SCRIPT_REJECTED: &str = "#stdin\nInvalid API key\n#exit 1\n";

/// A scripted `login --with-api-key` that echoes the pasted key as its
/// last output line, then exits nonzero.
const API_KEY_SCRIPT_ECHO: &str = "#stdin\n#exit 1\n";

#[tokio::test]
async fn a_device_auth_flow_prompts_url_and_code_and_succeeds_on_exit() {
    let mut rig = login_rig(DEVICE_SCRIPT_OK);
    // The scripted stand-in cannot write into the profile itself; the
    // pre-created file stands for the CLI's success artifact.
    fs::write(rig.profile.join("auth.json"), b"{\"k\":\"x\"}").unwrap();

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let prompt = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        assert_eq!(
            prompt.url.as_deref(),
            Some("https://auth.openai.com/codex/device"),
            "the URL is parsed out of the colored banner"
        );
        assert_eq!(prompt.user_code.as_deref(), Some("CDXK-7PQRS"));
        assert!(!prompt.instructions.is_empty());
    };
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    let argvs = rig.driver.exec_argvs("sb1");
    assert_eq!(
        argvs,
        vec![
            ["/ctx/engine-bin/codex/codex", "login", "--device-auth"]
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
async fn an_expired_device_auth_fails_with_the_engine_error() {
    let mut rig = login_rig(DEVICE_SCRIPT_EXPIRED);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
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
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(
        message.contains("device auth timed out after 15 minutes"),
        "detail: {message}"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn an_api_key_login_feeds_the_key_to_stdin_and_succeeds() {
    let mut rig = login_rig(API_KEY_SCRIPT_OK);
    fs::write(rig.profile.join("auth.json"), b"{\"k\":\"x\"}").unwrap();

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let prompt = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        assert_eq!(prompt.url, None, "an API-key prompt carries no URL");
        assert_eq!(prompt.user_code, None);
        assert!(!prompt.instructions.is_empty());
        rig.input_tx
            .send("sk-synthetic-key".to_owned())
            .await
            .unwrap();
    };
    // The scripted CLI blocks reading the key line, so completion
    // proves the pasted value reached the child's stdin.
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    let argvs = rig.driver.exec_argvs("sb1");
    assert_eq!(
        argvs,
        vec![
            ["/ctx/engine-bin/codex/codex", "login", "--with-api-key"]
                .map(str::to_owned)
                .to_vec()
        ]
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_rejected_api_key_fails_without_leaking_the_key() {
    let mut rig = login_rig(API_KEY_SCRIPT_REJECTED);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        rig.input_tx.send("sk-secret-key".to_owned()).await.unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(message.contains("Invalid API key"), "detail: {message}");
    assert!(
        !message.contains("sk-secret-key"),
        "the pasted key leaked into the detail: {message}"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_whitespace_padded_key_stays_out_of_the_detail() {
    let mut rig = login_rig(API_KEY_SCRIPT_ECHO);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::ApiKey,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let _ = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a prompt in time")
            .expect("a prompt");
        // The echoed line is read back trimmed, so the exclusion must
        // normalize the submitted value too.
        rig.input_tx
            .send("  sk-secret-key \n".to_owned())
            .await
            .unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(
        !message.contains("sk-secret-key"),
        "the pasted key leaked into the detail: {message}"
    );
}

#[tokio::test]
async fn a_cancelled_device_auth_flow_destroys_its_sandbox() {
    let mut rig = login_rig(DEVICE_SCRIPT_POLLING);

    let flow = run_login_flow(
        &rig.env,
        LoginMethod::DeviceAuth,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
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

#[tokio::test]
async fn login_rejects_unknown_methods_and_stays_unsupported_unarmed() {
    let dir = tempfile::tempdir().unwrap();
    let profile = profile_in(dir.path());

    // No login wiring: every method is unsupported.
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = CodexEngine::new()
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

    // Armed wiring still rejects a method codex does not offer.
    let driver = Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>;
    let engine = CodexEngine::new().with_login(login_env(driver, dir.path()));
    let (prompt_tx, _prompts) = mpsc::channel(1);
    let (_input_tx, input_rx) = mpsc::channel(1);
    let result = engine
        .login(LoginCtx {
            profile: &profile,
            method: "oauth",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let Err(EngineError::Unsupported { op }) = result else {
        panic!("expected an unsupported login method");
    };
    assert_eq!(op, "login method oauth");
}

#[tokio::test]
async fn a_malformed_auth_file_errors_without_quoting_content() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("auth.json");
    fs::write(&path, r#"{"OPENAI_API_KEY": "sk-do-not-leak""#).unwrap();

    let err = CodexEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let rendered = err.to_string();
    assert!(
        !rendered.contains("sk-do-not-leak"),
        "file content leaked: {rendered}"
    );
    assert!(
        rendered.contains(path.to_str().unwrap()),
        "the error names the path: {rendered}"
    );
}

// The app-server drive for watched turns.

/// Drives a fresh app-server parser through the handshake responses up
/// to a started turn, returning it with the pending turn/start frame
/// already drained.
fn started_drive() -> CodexAppServerParser {
    let mut parser = started_drive_without_ack();
    assert!(
        parser
            .feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#)
            .is_empty()
    );
    parser
}

/// A watched first turn with no carry, its thread open and its
/// `turn/start` not yet acknowledged.
fn started_drive_without_ack() -> CodexAppServerParser {
    let mut parser = CodexAppServerParser::new(&TurnSpec {
        effort: Some("low".to_owned()),
        watched: true,
        ..spec(None)
    });
    let (events, frames) = open_thread(&mut parser);
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(
        turn_start_text(&frames),
        SEND_TEXT,
        "the thread response triggers turn/start alone"
    );
    assert_eq!(frames[0]["params"]["model"], "gpt-5.1-codex");
    assert_eq!(frames[0]["params"]["effort"], "low");
    parser
}

/// The rendered carry of a carrying turn.
const CARRY_TEXT: &str = "=== carried ===";

/// The send of a carrying turn, the baseline spec's prompt.
const SEND_TEXT: &str = "do the thing";

/// A watched turn owing a carry, its prompt composed the way the
/// session layer composes it.
fn carrying_spec(engine_session: Option<&str>, text: &str) -> TurnSpec {
    TurnSpec {
        prompt: format!("{text}\n\n{SEND_TEXT}"),
        watched: true,
        carry: Some(TurnCarry {
            text: text.to_owned(),
            send: SEND_TEXT.to_owned(),
        }),
        ..spec(engine_session)
    }
}

/// Feeds the handshake and thread responses, returning the events of
/// the thread response and the frames it wrote.
fn open_thread(parser: &mut CodexAppServerParser) -> (Vec<Event>, Vec<serde_json::Value>) {
    assert!(
        parser
            .feed_line(r#"{"id":1,"result":{"userAgent":"codex"}}"#)
            .is_empty()
    );
    let events = parser.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#);
    (events, take_frames(parser))
}

/// The frames the drive wrote since the last take, parsed.
fn take_frames(parser: &mut CodexAppServerParser) -> Vec<serde_json::Value> {
    parser
        .take_stdin()
        .iter()
        .map(|frame| serde_json::from_str(frame).unwrap())
        .collect()
}

/// The single `turn/start` frame a fed line wrote, and its text input.
fn turn_start_text(frames: &[serde_json::Value]) -> String {
    assert_eq!(frames.len(), 1, "one frame: {frames:?}");
    assert_eq!(frames[0]["method"], "turn/start");
    assert_eq!(frames[0]["id"], 3);
    assert_eq!(frames[0]["params"]["threadId"], "th-1");
    let input = frames[0]["params"]["input"].as_array().unwrap();
    assert_eq!(input.len(), 1, "one input part: {input:?}");
    assert_eq!(input[0]["type"], "text");
    input[0]["text"].as_str().unwrap().to_owned()
}

/// The `warn` log messages among the events.
fn warnings(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(log) if log.level == "warn" => Some(log.message.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_carry_goes_in_by_inject_ahead_of_a_turn_start_holding_the_send() {
    for engine_session in [None, Some("th-1")] {
        let mut parser = CodexAppServerParser::new(&carrying_spec(engine_session, CARRY_TEXT));
        assert!(parser.reports_carry());
        let (events, frames) = open_thread(&mut parser);
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(frames.len(), 1, "the inject alone goes first: {frames:?}");
        assert_eq!(frames[0]["method"], "thread/inject_items");
        assert_eq!(frames[0]["id"], 4);
        assert_eq!(
            frames[0]["params"],
            serde_json::json!({
                "threadId": "th-1",
                "items": [{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": CARRY_TEXT}],
                }],
            }),
            "thread {engine_session:?}"
        );
        assert_eq!(parser.take_carry_delivery(), None, "not yet acknowledged");

        assert!(parser.feed_line(r#"{"id":4,"result":{}}"#).is_empty());
        assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Inject));
        let frames = take_frames(&mut parser);
        assert_eq!(turn_start_text(&frames), SEND_TEXT);

        parser.feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#);
        parser.feed_line(
            r#"{"method":"turn/started","params":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
        );
        assert_eq!(parser.take_carry_delivery(), None, "reported once");
        assert!(!parser.turn_over());
    }
}

#[test]
fn an_inject_error_falls_back_to_the_composed_prompt_with_one_warning() {
    let spec = carrying_spec(Some("th-1"), CARRY_TEXT);
    let mut parser = CodexAppServerParser::new(&spec);
    open_thread(&mut parser);
    let events =
        parser.feed_line(r#"{"id":4,"error":{"code":-32600,"message":"thread not found: th-1"}}"#);
    let warned = warnings(&events);
    assert_eq!(warned.len(), 1, "{events:?}");
    assert!(warned[0].contains("thread not found: th-1"), "{warned:?}");
    assert!(!parser.turn_over(), "the turn runs on the prompt");
    assert_eq!(parser.take_carry_delivery(), None);
    let frames = take_frames(&mut parser);
    assert_eq!(turn_start_text(&frames), spec.prompt);

    parser.feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#);
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
}

#[test]
fn a_carry_failing_the_inject_check_goes_in_the_prompt_without_an_inject() {
    let over_cap = "x".repeat(1_048_577);
    for text in ["", over_cap.as_str()] {
        let spec = carrying_spec(Some("th-1"), text);
        let mut parser = CodexAppServerParser::new(&spec);
        let (events, frames) = open_thread(&mut parser);
        assert_eq!(warnings(&events).len(), 1, "{events:?}");
        assert_eq!(turn_start_text(&frames), spec.prompt);
        parser.feed_line(
            r#"{"method":"turn/started","params":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
        );
        assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
    }
}

#[test]
fn the_inject_check_counts_characters_like_the_cap() {
    let spec = carrying_spec(Some("th-1"), &"\u{e9}".repeat(1_048_576));
    let mut parser = CodexAppServerParser::new(&spec);
    let (events, frames) = open_thread(&mut parser);
    assert_eq!(warnings(&events), [""; 0]);
    assert_eq!(frames[0]["method"], "thread/inject_items");

    let spec = carrying_spec(Some("th-1"), &"\u{e9}".repeat(1_048_577));
    let mut parser = CodexAppServerParser::new(&spec);
    let (events, frames) = open_thread(&mut parser);
    assert_eq!(
        warnings(&events),
        ["carry inject check failed: the text exceeds the input cap; the carry goes in the prompt"]
    );
    assert_eq!(frames[0]["method"], "turn/start");
}

#[test]
fn an_accepted_inject_stays_delivered_when_turn_start_is_rejected() {
    let mut parser = CodexAppServerParser::new(&carrying_spec(None, CARRY_TEXT));
    open_thread(&mut parser);
    parser.feed_line(r#"{"id":4,"result":{}}"#);
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Inject));
    parser.take_stdin();
    parser.feed_line(r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#);
    assert!(parser.turn_over());
    assert_eq!(parser.take_carry_delivery(), None, "reported once");

    // The turn ends as one with no carry whose input was refused.
    let mut plain = started_drive_without_ack();
    plain.feed_line(r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#);
    assert_eq!(Box::new(parser).finish(), Box::new(plain).finish());
}

/// A watched fresh-thread turn owing a carry under a definition extra,
/// which keeps the carry in the prompt behind the extra.
fn prompt_carrying_drive() -> CodexAppServerParser {
    let carrying = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..carrying_spec(None, CARRY_TEXT)
    };
    let mut parser = CodexAppServerParser::new(&carrying);
    assert!(parser.reports_carry());
    let (_, frames) = open_thread(&mut parser);
    assert_eq!(
        parser.take_carry_delivery(),
        None,
        "an open thread has not accepted the input"
    );
    assert_eq!(
        turn_start_text(&frames),
        "PER-AGENT EXTRA\n\n=== carried ===\n\ndo the thing",
        "no inject: the extra opens the prompt, ahead of the carry"
    );
    parser
}

#[test]
fn a_fresh_thread_under_a_definition_extra_keeps_the_carry_in_the_prompt() {
    let fresh = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..carrying_spec(None, CARRY_TEXT)
    };
    let mut parser = CodexAppServerParser::new(&fresh);
    let (events, frames) = open_thread(&mut parser);
    assert!(events.is_empty(), "no fallback warning: {events:?}");
    let text = turn_start_text(&frames);
    assert_eq!(text, format!("PER-AGENT EXTRA\n\n{}", fresh.prompt));
    parser.feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#);
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
}

#[test]
fn a_definition_extra_on_a_resumed_thread_leaves_the_carry_to_the_inject() {
    let resumed = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..carrying_spec(Some("th-1"), CARRY_TEXT)
    };
    let mut parser = CodexAppServerParser::new(&resumed);
    let (_, frames) = open_thread(&mut parser);
    assert_eq!(frames[0]["method"], "thread/inject_items");
    parser.feed_line(r#"{"id":4,"result":{}}"#);
    let frames = take_frames(&mut parser);
    assert_eq!(turn_start_text(&frames), SEND_TEXT);
}

#[test]
fn the_drive_reports_prompt_delivery_at_the_turn_start_acknowledgment() {
    let mut parser = prompt_carrying_drive();
    parser.feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#);
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
    parser.feed_line(
        r#"{"method":"turn/started","params":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
    );
    assert_eq!(parser.take_carry_delivery(), None, "reported once");
}

#[test]
fn a_turn_started_ahead_of_the_acknowledgment_reports_the_delivery() {
    let mut parser = prompt_carrying_drive();
    // A child thread's turn says nothing about the watched input.
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    assert_eq!(parser.take_carry_delivery(), None);
    parser.feed_line(
        r#"{"method":"turn/started","params":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
    );
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
    parser.feed_line(r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#);
    assert_eq!(parser.take_carry_delivery(), None, "reported once");
}

#[test]
fn a_rejected_turn_start_reports_no_delivery() {
    let mut parser = prompt_carrying_drive();
    parser.feed_line(r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#);
    assert!(parser.turn_over());
    assert_eq!(parser.take_carry_delivery(), None);

    // A refused inject falls back, and a refused turn/start after it
    // delivers nothing either.
    let mut parser = CodexAppServerParser::new(&carrying_spec(None, CARRY_TEXT));
    open_thread(&mut parser);
    parser.feed_line(r#"{"id":4,"error":{"code":-32600,"message":"invalid request"}}"#);
    parser.feed_line(r#"{"id":3,"error":{"code":-32600,"message":"input rejected"}}"#);
    assert!(parser.turn_over());
    assert_eq!(parser.take_carry_delivery(), None);
}

#[test]
fn turns_owing_no_carry_and_the_exec_parser_report_nothing() {
    let mut parser = started_drive();
    assert!(!parser.reports_carry());
    assert_eq!(parser.take_carry_delivery(), None);
    assert!(!CodexParser::default().reports_carry());
}

#[test]
fn an_exec_turn_owing_a_carry_takes_it_in_the_prompt() {
    let engine = CodexEngine::new();
    let exec = TurnSpec {
        watched: false,
        ..carrying_spec(Some("th-1"), CARRY_TEXT)
    };
    let TurnExec { argv, stdin, .. } = sandbox_exec(engine.turn_command(&exec));
    assert_eq!(argv[1..3], ["exec".to_owned(), "resume".to_owned()]);
    assert_eq!(stdin.as_deref(), Some(exec.prompt.as_str()));
    assert!(!engine.turn_parser(&exec).reports_carry());
}

#[test]
fn a_watched_first_turn_execs_the_app_server_with_the_handshake_pipelined() {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let exec = CodexEngine::new().turn_command(&watched);
    let ExecSpec::Sandbox {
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
        ["/ctx/engine-bin/codex/codex", "app-server"].map(str::to_owned)
    );
    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert!(interactive, "the drive keeps stdin open");
    let frames: Vec<serde_json::Value> = stdin
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0]["method"], "initialize");
    assert_eq!(frames[1]["method"], "initialized");
    assert_eq!(frames[2]["method"], "thread/start");
    assert_eq!(frames[2]["params"]["cwd"], "/workspace");
    assert_eq!(frames[2]["params"]["model"], "gpt-5.1-codex");
    assert_eq!(frames[2]["params"]["approvalPolicy"], "never");
    assert_eq!(frames[2]["params"]["sandbox"], "danger-full-access");
}

#[test]
fn a_watched_resume_pipelines_thread_resume() {
    let watched = TurnSpec {
        watched: true,
        ..spec(Some("th-9"))
    };
    let stdin = sandbox_exec(CodexEngine::new().turn_command(&watched))
        .stdin
        .unwrap();
    let resume: serde_json::Value = serde_json::from_str(stdin.lines().nth(2).unwrap()).unwrap();
    assert_eq!(resume["method"], "thread/resume");
    assert_eq!(resume["params"]["threadId"], "th-9");
    assert_eq!(resume["params"]["approvalPolicy"], "never");
    assert_eq!(resume["params"]["sandbox"], "danger-full-access");
    assert_eq!(resume["params"]["excludeTurns"], true);
}

/// A resumed thread runs at the effort of its last turn unless the resume
/// names the model.
#[test]
fn a_watched_resume_without_an_effort_drops_the_threads_own() {
    for (effort, model) in [(None, json!("gpt-5.1-codex")), (Some("low"), json!(null))] {
        let watched = TurnSpec {
            watched: true,
            effort: effort.map(str::to_owned),
            ..spec(Some("th-9"))
        };
        let stdin = sandbox_exec(CodexEngine::new().turn_command(&watched)).stdin;
        let stdin = stdin.unwrap();
        let resume: serde_json::Value =
            serde_json::from_str(stdin.lines().nth(2).unwrap()).unwrap();
        assert_eq!(resume["params"]["model"], model, "{effort:?}");
        let mut parser = CodexEngine::new().turn_parser(&watched);
        parser.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-9"},"reasoningEffort":"high"}}"#);
        let frames = parser.take_stdin();
        let start: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(start["method"], "turn/start");
        assert_eq!(
            start["params"].get("effort"),
            effort.map(|e| json!(e)).as_ref()
        );
    }
}

#[test]
fn the_watched_parser_is_the_app_server_drive() {
    let engine = CodexEngine::new();
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = engine.turn_parser(&watched);
    // Only the drive answers the thread response with a turn/start frame.
    parser.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#);
    assert_eq!(parser.take_stdin().len(), 1);
    let mut plain = engine.turn_parser(&spec(None));
    plain.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#);
    assert!(plain.take_stdin().is_empty());
}

#[test]
fn the_drive_harvests_the_thread_id_as_the_engine_session() {
    let parser = started_drive();
    assert_eq!(parser.engine_session().as_deref(), Some("th-1"));
}

#[test]
fn a_rerouted_watched_turn_emits_one_divergence() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"model/rerouted","params":{"threadId":"th-1","turnId":"tu-1","fromModel":"gpt-5.3-codex","toModel":"gpt-5.2","reason":"highRiskCyberActivity"}}"#,
    );
    assert_eq!(diverged(&events), vec![("gpt-5.3-codex", "gpt-5.2")]);
    // A restated report changes nothing: the event fired for the turn.
    assert!(
        parser
            .feed_line(
                r#"{"method":"model/rerouted","params":{"threadId":"th-1","turnId":"tu-1","fromModel":"gpt-5.3-codex","toModel":"gpt-5.2","reason":"highRiskCyberActivity"}}"#,
            )
            .is_empty()
    );
}

#[test]
fn a_child_thread_reroute_never_emits_divergence() {
    let mut parser = started_drive();
    // The child's stream is observe-only; its reroute stays off the
    // watched turn's typed stream.
    let events = parser.feed_line(
        r#"{"method":"model/rerouted","params":{"threadId":"th-child","turnId":"tu-9","fromModel":"gpt-5.3-codex","toModel":"gpt-5.2","reason":"highRiskCyberActivity"}}"#,
    );
    assert!(diverged(&events).is_empty());
}

#[test]
fn a_matching_reroute_pair_never_emits_divergence() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"model/rerouted","params":{"threadId":"th-1","turnId":"tu-1","fromModel":"gpt-5.2","toModel":"gpt-5.2","reason":"highRiskCyberActivity"}}"#,
    );
    assert!(diverged(&events).is_empty());
}

#[test]
fn app_server_items_normalize_like_the_exec_stream() {
    let mut parser = started_drive();
    let mut events = Vec::new();
    for line in [
        // Our own input echoed back carries nothing new.
        r#"{"method":"item/started","params":{"item":{"type":"userMessage","id":"um-1","content":[{"type":"text","text":"do the thing"}]}}}"#,
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"um-1","content":[]}}}"#,
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"call_1","command":"echo hi","status":"inProgress","aggregatedOutput":null,"exitCode":null}}}"#,
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"call_1","command":"echo hi","status":"completed","aggregatedOutput":"hi\n","exitCode":0}}}"#,
        r#"{"method":"item/completed","params":{"item":{"type":"fileChange","id":"fc-1","status":"completed","changes":[{"path":"/workspace/a.txt","kind":"add"}]}}}"#,
        r#"{"method":"item/completed","params":{"item":{"type":"reasoning","id":"rs-1","summary":[{"type":"summary_text","text":"thinking"}],"content":[]}}}"#,
        r#"{"method":"item/agentMessage/delta","params":{"itemId":"msg-1","delta":"PO"}}"#,
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"msg-1","text":"PONG","phase":"final_answer"}}}"#,
    ] {
        events.extend(parser.feed_line(line));
    }
    let started: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some((t.tool.as_str(), t.call_id.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(started, vec![("bash", "call_1"), ("edit", "fc-1")]);
    let finished: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::ToolFinished(_)))
        .collect();
    assert_eq!(finished.len(), 2);
    let Event::ToolFinished(bash) = finished[0] else {
        unreachable!()
    };
    assert_eq!(bash.result.as_ref().unwrap()["exit_code"], 0);
    assert_eq!(bash.result.as_ref().unwrap()["aggregated_output"], "hi\n");
    assert_eq!(bash.result.as_ref().unwrap()["output"], "hi\n");
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentReasoning(r) if r.summary == "thinking"))
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::AgentText(t) if t.r#final == Some(false) && t.text == "PO")
        )
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::AgentText(t) if t.r#final == Some(true) && t.text == "PONG")
        )
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.final_text.as_deref(), Some("PONG"));
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn stop_cause_classification_exec_and_app_server() {
    use TurnEnd::{Completed, Failed, Interrupted};

    for (status, end, cause) in [
        ("completed", Completed, StopCause::Completed),
        ("interrupted", Interrupted, StopCause::Interrupted),
        ("failed", Failed, StopCause::Error),
        ("unexpected", Failed, StopCause::Unknown),
    ] {
        let mut parser = started_drive();
        parser.feed_line(
            &json!({"method":"turn/completed","params":{"turn":{"id":"tu-1","status":status}}})
                .to_string(),
        );
        assert!(parser.turn_over());
        let app = Box::new(parser).finish();
        let terminal = json!({"type":"turn.completed","status":status});
        let (_, exec) = parse_lines(&[r#"{"type":"turn.started"}"#, &terminal.to_string()]);
        for out in [app, exec] {
            assert_eq!(
                (out.end, out.stop_cause),
                (Some(end), Some(cause)),
                "{status}"
            );
        }
    }
    for (line, cause) in [
        (
            r#"{"type":"turn.completed","usage":{"input_tokens":2,"output_tokens":1}}"#,
            StopCause::Completed,
        ),
        (
            r#"{"type":"turn.failed","error":{"message":"failed"}}"#,
            StopCause::Error,
        ),
        (r#"{"type":"turn.interrupted"}"#, StopCause::Interrupted),
        (r#"{"type":"error","message":"failed"}"#, StopCause::Error),
    ] {
        assert_eq!(parse_lines(&[line]).1.stop_cause, Some(cause));
    }
    let (_, truncated) = parse_fixture("exec/interrupt.jsonl");
    assert_eq!(truncated.stop_cause, Some(StopCause::Interrupted));
}

#[test]
fn token_usage_feeds_occupancy_the_runtime_window_and_the_turn_usage() {
    let mut parser = started_drive();
    assert_eq!(parser.occupancy(), None);
    assert_eq!(parser.context_window(), None);
    assert!(parser.feed_line(
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":19850,"inputTokens":19818,"cachedInputTokens":8960,"outputTokens":32,"reasoningOutputTokens":16},"last":{"totalTokens":9889,"inputTokens":9873,"cachedInputTokens":4480,"outputTokens":16,"reasoningOutputTokens":8},"modelContextWindow":258400}}}"#,
    ).is_empty());
    assert_eq!(parser.occupancy(), Some(9889));
    assert_eq!(parser.context_window(), Some(258_400));
    assert!(!parser.turn_over());
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed","durationMs":3878}}}"#,
    );
    assert!(parser.turn_over(), "turn/completed ends the stream");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stop_cause, Some(StopCause::Completed));
    let usage = outcome.usage.unwrap();
    assert_eq!(
        (usage.input_tokens, usage.output_tokens),
        (19_818, 32),
        "every request of the turn counts"
    );
    assert_eq!(usage.cost_usd, None);
}

#[test]
fn the_gauge_is_the_size_of_the_latest_request_and_drops_after_a_compaction() {
    let mut parser = started_drive();
    for (total, last, what) in [
        (240_000, 240_000, "the first request"),
        (490_050, 250_050, "the second request"),
        (491_100, 1_050, "the request that writes the summary"),
        (491_100, 4_614, "the estimate after the compaction"),
        (496_300, 5_200, "the first request after the compaction"),
    ] {
        let frame = serde_json::json!({
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": "th-1",
                "turnId": "tu-1",
                "tokenUsage": {
                    "total": {"totalTokens": total},
                    "last": {"totalTokens": last},
                    "modelContextWindow": 258_400,
                },
            },
        });
        parser.feed_line(&frame.to_string());
        assert_eq!(parser.occupancy(), Some(last), "{what}");
    }
}

#[test]
fn a_watched_turn_without_a_cached_figure_reports_none() {
    let mut parser = started_drive();
    for line in [
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":12,"inputTokens":10,"outputTokens":2},"last":{"totalTokens":12,"inputTokens":10,"cachedInputTokens":4,"outputTokens":2}}}}"#,
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
    ] {
        parser.feed_line(line);
    }
    let usage = Box::new(parser).finish().usage.unwrap();
    assert_eq!(
        (usage.input_tokens, usage.cached_input_tokens),
        (10, None),
        "the last request's figure never stands in for the turn's"
    );
}

/// What `requests` model calls cost in the captures with two calls per
/// turn: each reports 1000 input tokens, 400 of them cached, and 50
/// output tokens.
fn spent(requests: u64) -> TurnUsage {
    TurnUsage {
        input_tokens: 1000 * requests,
        cached_input_tokens: Some(400 * requests),
        output_tokens: 50 * requests,
        cost_usd: None,
    }
}

/// Runs a capture through the parser of the drive that `spec` selects.
fn parse_turn(spec: &TurnSpec, name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(CodexEngine::new().turn_parser(spec), "codex", name)
}

/// The first lines of a capture, through the first one that has `text`.
fn feed_through(parser: &mut CodexAppServerParser, name: &str, text: &str) {
    let capture = fs::read_to_string(common_turn::fixture_path("codex", name)).unwrap();
    for line in capture.lines() {
        parser.feed_line(line);
        if line.contains(text) {
            return;
        }
    }
    panic!("{name} has no line with {text}");
}

/// One thread over four turns. Codex reports the total of the whole
/// thread on each of them.
#[test]
fn every_turn_of_a_thread_reports_its_own_usage_on_either_drive() {
    let mut baseline = None;
    let mut thread = None;
    let mut usage = Vec::new();
    let mut totals = Vec::new();
    for (name, watched) in [
        ("exec/chain-1.jsonl", false),
        ("exec/chain-2-resume.jsonl", false),
        ("app-server/chain-3-resume.jsonl", true),
        ("exec/chain-4-resume.jsonl", false),
    ] {
        let spec = TurnSpec {
            watched,
            usage_baseline: baseline.take(),
            ..spec(thread.as_deref())
        };
        let (events, outcome) = parse_turn(&spec, name);
        usage.push(outcome.usage.unwrap());
        totals.push(outcome.reported_totals.clone());
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::Log(l) if l.message.contains("baseline"))),
            "{name}: {events:?}"
        );
        baseline = outcome.reported_totals;
        thread = outcome.engine_session;
    }
    assert_eq!(usage, [2, 2, 2, 2].map(spent));
    assert_eq!(totals, [2, 4, 6, 8].map(|total| Some(spent(total))));
}

#[test]
fn a_cut_watched_turn_reports_the_requests_that_finished() {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    feed_through(
        &mut parser,
        "app-server/two-requests.jsonl",
        "thread/tokenUsage/updated",
    );
    let cut = Box::new(parser).finish();
    assert_eq!(cut.end, None);
    assert_eq!(cut.usage, Some(spent(1)));
    assert_eq!(cut.reported_totals, Some(spent(1)));

    // The thread goes on with two more requests.
    let next = TurnSpec {
        usage_baseline: cut.reported_totals,
        ..spec(Some("th-1"))
    };
    let (_, outcome) = parse_turn(&next, "exec/resume-after-cut.jsonl");
    assert_eq!(outcome.usage, Some(spent(2)));
}

#[test]
fn a_watched_resume_cut_before_its_first_request_reports_nothing() {
    let resumed = TurnSpec {
        watched: true,
        usage_baseline: Some(spent(4)),
        ..spec(Some("th-1"))
    };
    let mut parser = CodexAppServerParser::new(&resumed);
    // Codex repeats the thread's figures, under the id of its last turn,
    // ahead of the answer to `turn/start`.
    feed_through(
        &mut parser,
        "app-server/chain-3-resume.jsonl",
        "thread/tokenUsage/updated",
    );
    assert_eq!(parser.occupancy(), Some(1050));
    assert!(!parser.steer_text("wait"), "that turn is over");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.reported_totals, None);
}

/// A request that does not fit the context window makes codex set the
/// thread's counters to 0, with one more report under the running turn's
/// id. The turn after it repeats that report under its own.
#[test]
fn a_full_context_window_keeps_what_the_turn_spent_and_restarts_the_count() {
    for (drive, watched, usage) in [("app-server", true, Some(spent(2))), ("exec", false, None)] {
        let full = TurnSpec {
            watched,
            usage_baseline: Some(spent(2)),
            ..spec(Some("th-1"))
        };
        let (_, outcome) = parse_turn(&full, &format!("{drive}/window-full.jsonl"));
        assert_eq!(outcome.end, Some(TurnEnd::Failed), "{drive}");
        assert_eq!(outcome.usage, usage, "{drive}");
        assert_eq!(outcome.reported_totals, Some(spent(0)), "{drive}");

        let next = TurnSpec {
            usage_baseline: outcome.reported_totals,
            ..full
        };
        let (events, outcome) = parse_turn(&next, &format!("{drive}/after-window-full.jsonl"));
        assert_eq!(outcome.usage, Some(spent(5)), "{drive}");
        assert_eq!(outcome.reported_totals, Some(spent(5)), "{drive}");
        assert_eq!(warnings(&events), [""; 0], "{drive}");
    }
}

/// The compaction that a login profile gets runs at the provider. When its
/// own request does not fit, codex keeps the thread's counters.
#[test]
fn a_compaction_that_does_not_fit_leaves_the_count_as_it_is() {
    // The thread's first turn, a request of 250000 tokens.
    let before = TurnUsage {
        input_tokens: 250_000,
        cached_input_tokens: Some(400),
        output_tokens: 50,
        cost_usd: None,
    };
    for (drive, watched) in [("exec", false), ("app-server", true)] {
        let resumed = TurnSpec {
            watched,
            usage_baseline: Some(before.clone()),
            ..spec(Some("th-1"))
        };
        let (_, outcome) = parse_turn(&resumed, &format!("{drive}/compaction-full.jsonl"));
        assert_eq!(outcome.end, Some(TurnEnd::Failed), "{drive}");
        assert_eq!(outcome.usage, None, "{drive}");
        assert_eq!(outcome.reported_totals, None, "{drive}");

        // The session still has the older totals for the next turn.
        let next = format!("{drive}/after-compaction-full.jsonl");
        let (_, outcome) = parse_turn(&resumed, &next);
        assert_eq!(outcome.usage, Some(spent(1)), "{drive}");
    }
}

#[test]
fn a_repeated_reset_restarts_the_count_of_a_turn_with_an_older_baseline() {
    let next = TurnSpec {
        watched: true,
        usage_baseline: Some(spent(2)),
        ..spec(Some("th-1"))
    };
    let (_, outcome) = parse_turn(&next, "app-server/after-window-full.jsonl");
    assert_eq!(outcome.usage, Some(spent(5)));
}

#[test]
fn plan_updates_are_silent() {
    for (drive, watched) in [("exec", false), ("app-server", true)] {
        let spec = TurnSpec {
            watched,
            ..spec(None)
        };
        let (events, outcome) = parse_turn(&spec, &format!("{drive}/plan.jsonl"));
        assert_eq!(warnings(&events), [""; 0], "{drive}");
        assert_eq!(outcome.final_text.as_deref(), Some("planned"), "{drive}");
    }
}

#[test]
fn the_turn_after_one_that_reported_no_usage_counts_both_and_says_so() {
    // An exec turn reports usage at its end alone.
    let (_, cut) = parse_turn(&spec(None), "exec/cut.jsonl");
    assert_eq!(cut.end, Some(TurnEnd::Interrupted));
    assert_eq!((cut.usage, cut.reported_totals), (None, None));

    for (name, watched, total) in [
        ("exec/resume-after-cut.jsonl", false, 3),
        ("app-server/chain-3-resume.jsonl", true, 6),
    ] {
        let next = TurnSpec {
            watched,
            ..spec(cut.engine_session.as_deref())
        };
        let (events, outcome) = parse_turn(&next, name);
        assert_eq!(outcome.usage, Some(spent(total)), "{name}");
        let warned: Vec<&str> = warnings(&events)
            .into_iter()
            .filter(|message| message.contains("baseline"))
            .collect();
        let thread = outcome.engine_session.unwrap();
        assert_eq!(
            warned,
            [format!(
                "codex thread {thread} has no stored usage baseline; the reported thread \
                 totals are taken as this turn's usage"
            )],
            "{name}"
        );
    }
}

#[test]
fn steer_targets_the_active_turn_and_user_message_marks_delivery() {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut early = CodexAppServerParser::new(&watched);
    assert!(
        !early.steer(1, "wrap up"),
        "no steer before the turn is known"
    );

    let mut parser = started_drive();
    assert!(parser.steer(1, "wrap up"));
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["method"], "turn/steer");
    assert_eq!(steer["id"], 101);
    assert_eq!(steer["params"]["threadId"], "th-1");
    assert_eq!(steer["params"]["expectedTurnId"], "tu-1");
    assert_eq!(steer["params"]["input"][0]["text"], "wrap up");

    assert_eq!(parser.steered(), 0);
    parser.feed_line(r#"{"id":101,"result":{"turnId":"tu-1"}}"#);
    assert_eq!(
        parser.steered(),
        0,
        "the turn/steer reply alone precedes delivery"
    );
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"userMessage","id":"u-101","content":[{"type":"text","text":"wrap up"}]},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert_eq!(
        parser.steered(),
        1,
        "the userMessage marks the step delivered"
    );
}

#[test]
fn a_rejected_steer_stays_unacknowledged() {
    let mut parser = started_drive();
    assert!(parser.steer(1, "wrap up"));
    parser.take_stdin();
    let events =
        parser.feed_line(r#"{"id":101,"error":{"code":-32600,"message":"turn mismatch"}}"#);
    assert!(events.is_empty(), "a failed steer is not an engine failure");
    assert_eq!(parser.steered(), 0);
    assert!(!parser.turn_over());
}

#[test]
fn interrupt_writes_the_frame_and_the_interrupted_end_classifies() {
    let mut parser = started_drive();
    assert!(parser.interrupt());
    let frames = parser.take_stdin();
    let interrupt: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(interrupt["method"], "turn/interrupt");
    assert_eq!(interrupt["params"]["threadId"], "th-1");
    assert_eq!(interrupt["params"]["turnId"], "tu-1");
    assert!(parser.feed_line(r#"{"id":9,"result":{}}"#).is_empty());
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"interrupted"}}}"#,
    );
    assert!(parser.turn_over());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Interrupted));
}

#[test]
fn a_lost_thread_resume_error_raises_the_lost_session_signal() {
    let watched = TurnSpec {
        watched: true,
        ..spec(Some("th-gone"))
    };
    let mut parser = CodexAppServerParser::new(&watched);
    let events = parser.feed_line(
        r#"{"id":2,"error":{"code":-32600,"message":"thread/resume failed: no rollout found for thread id th-gone"}}"#,
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.level == "error")),
        "the failure is logged"
    );
    assert!(parser.turn_over(), "a dead handshake shuts the server down");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.lost_session);
}

#[test]
fn a_failed_turn_status_carries_the_engine_error() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"stream error: exceeded retry limit"}}}}"#,
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.message.contains("exceeded retry limit")))
    );
    assert!(parser.turn_over());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Failed));
}

#[test]
fn benign_app_server_chatter_is_silent_and_unknown_shapes_degrade() {
    let mut parser = started_drive();
    for line in [
        r#"{"method":"thread/status/changed","params":{"threadId":"th-1","status":{"type":"active"}}}"#,
        r#"{"method":"mcpServer/startupStatus/updated","params":{"threadId":"th-1","name":"codex_apps","status":"ready"}}"#,
        r#"{"method":"remoteControl/status/changed","params":{"status":"disabled"}}"#,
        r#"{"method":"account/rateLimits/updated","params":{"rateLimits":{}}}"#,
        r#"{"method":"thread/goal/cleared","params":{"threadId":"th-1"}}"#,
        r#"{"method":"thread/goal/updated","params":{"threadId":"th-1","goal":"tidy up"}}"#,
        r#"{"method":"thread/started","params":{"thread":{"id":"th-1"}}}"#,
    ] {
        assert_eq!(parser.feed_line(line), Vec::new(), "benign: {line}");
    }
    let unknown = parser.feed_line(r#"{"method":"thread/somethingNew","params":{}}"#);
    assert!(
        matches!(&unknown[..], [Event::Log(l)] if l.level == "warn"),
        "unknown notifications degrade to log"
    );
    let plain = parser.feed_line("not json");
    assert!(matches!(&plain[..], [Event::Log(_)]));
}

#[test]
fn an_unknown_status_clears_limits_even_when_the_error_names_one() {
    for error in [
        json!(null),
        json!({"message":"busy","codexErrorInfo":"usageLimitExceeded"}),
    ] {
        let mut parser = started_drive();
        parser.feed_line(
            r#"{"method":"account/rateLimits/updated","params":{"rateLimits":{"rateLimitReachedType":"rate_limit_reached"}}}"#,
        );
        parser.feed_line(
            &json!({"method":"turn/completed","params":{"turn":{
                "id":"tu-1","status":"unexpected","error":error
            }}})
            .to_string(),
        );
        let out = Box::new(parser).finish();
        assert_eq!(out.stop_cause, Some(StopCause::Unknown));
        assert_eq!((out.rate_limit, out.overload), (None, None));
    }
}

#[test]
fn a_reached_rate_limit_snapshot_flags_the_turn_with_its_reset() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"account/rateLimits/updated","params":{"rateLimits":{"limitId":"codex","limitName":null,"primary":{"usedPercent":100,"windowDurationMins":300,"resetsAt":1786100000},"secondary":{"usedPercent":41,"windowDurationMins":10080,"resetsAt":1785600105},"credits":{"hasCredits":false,"unlimited":false,"balance":"0"},"individualLimit":null,"planType":"plus","rateLimitReachedType":"rate_limit_reached"},"rateLimitsByLimitId":{}}}"#,
    );
    assert!(
        matches!(&events[..], [Event::Log(l)] if l.level == "warn"),
        "a reached limit logs a warning, got {events:?}"
    );
    // The signal survives a failure whose message says nothing about
    // limits, so the death routes to the rate-limit policy.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"stream disconnected before completion: connection reset"}}}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome.rate_limit.expect("a reached limit is the signal");
    assert_eq!(
        signal.reset_unix,
        Some(1_786_100_000),
        "the exhausted window's reset wins over an earlier non-exhausted one"
    );
    assert!(signal.detail.contains("rate_limit_reached"));
    assert!(signal.detail.contains("primary 100% used"));
}

#[test]
fn a_routine_rate_limit_snapshot_stays_silent() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"account/rateLimits/updated","params":{"rateLimits":{"limitId":"codex","limitName":null,"primary":{"usedPercent":12,"windowDurationMins":300,"resetsAt":1785600105},"secondary":null,"credits":{"hasCredits":true,"unlimited":false,"balance":"0"},"individualLimit":null,"planType":"plus","rateLimitReachedType":null},"rateLimitsByLimitId":{}}}"#,
    );
    assert_eq!(events, Vec::new(), "a usage update is not a limit");
    assert_eq!(Box::new(parser).finish().rate_limit, None);
}

#[test]
fn a_spend_control_snapshot_flags_the_turn_with_the_individual_limit_reset() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"account/rateLimits/updated","params":{"rateLimits":{"limitId":"codex","limitName":"codex","primary":{"usedPercent":55,"windowDurationMins":300,"resetsAt":1785600105},"secondary":null,"credits":null,"individualLimit":{"limit":"20.00","used":"20.00","remainingPercent":0,"resetsAt":1785700000},"spendControlReached":true,"planType":"team","rateLimitReachedType":null},"rateLimitsByLimitId":{}}}"#,
    );
    assert!(matches!(&events[..], [Event::Log(l)] if l.level == "warn"));
    let signal = Box::new(parser).finish().rate_limit.unwrap();
    assert!(signal.detail.contains("spend control reached"));
    assert_eq!(
        signal.reset_unix,
        Some(1_785_700_000),
        "the spend-control limit's own reset wins over the rate-limit windows"
    );
}

#[test]
fn a_typed_usage_limit_error_flags_a_watched_turn() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"Some copy the classifier has never seen.","codexErrorInfo":"usageLimitExceeded"}}}}"#,
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.level == "error"))
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the typed classification is the signal");
    assert_eq!(signal.detail, "Some copy the classifier has never seen.");
}

#[test]
fn a_transient_usage_limit_error_notification_flags_without_ending_the_turn() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"error","params":{"error":{"message":"You've hit your usage limit. Try again at 3:45 PM.","codexErrorInfo":"usageLimitExceeded"},"willRetry":true,"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(!parser.turn_over(), "a retried error does not end the turn");
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, None);
    let signal = outcome
        .rate_limit
        .expect("the flag arms the rate-limit policy for a later death");
    assert!(signal.detail.contains("usage limit"));
}

#[test]
fn a_transient_error_notification_flags_on_its_usage_limit_copy_alone() {
    for message in [
        "You\u{2019}ve hit your usage limit. Try again at 3:45 PM.",
        "Quota exceeded. Check your plan and billing details.",
    ] {
        let mut parser = started_drive();
        let line = serde_json::json!({
            "method": "error",
            "params": {
                "error": {"message": message, "codexErrorInfo": null},
                "willRetry": true,
                "threadId": "th-1",
                "turnId": "tu-1",
            },
        })
        .to_string();
        parser.feed_line(&line);
        assert!(!parser.turn_over(), "a retried error does not end the turn");
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, None);
        let signal = outcome
            .rate_limit
            .expect("the copy arms the rate-limit policy");
        assert_eq!(signal.detail, message);
    }
}

/// A provider that refuses a request can quote it, and with it any text.
#[test]
fn an_error_counts_as_a_limit_by_its_type_or_by_how_its_text_starts() {
    const CAPACITY: &str = "Selected model is at capacity. Please try a different model.";
    const QUOTA: &str = "Quota exceeded. Check your plan and billing details.";
    const SPEND: &str = "Your API key has reached its spend limit.";
    let untyped = json!({"httpConnectionFailed": {"httpStatusCode": null}});
    let compaction = |text: &str| format!("Error running remote compact task: {text}");
    let quoted = |text: &str| format!("Invalid input[3]: '{text}'");
    let body = |text: &str| json!({"error": {"message": text}}).to_string();
    for (text, info, limited) in [
        (quoted(CAPACITY), None, false),
        (quoted(QUOTA), None, false),
        (quoted(SPEND), None, false),
        (quoted("rate limit exceeded: x"), Some(&untyped), false),
        (
            quoted("exceeded retry limit, last status: 429"),
            None,
            false,
        ),
        (body(CAPACITY), None, false),
        (compaction(&body(QUOTA)), None, false),
        (CAPACITY.to_owned(), Some(&json!("other")), false),
        (QUOTA.to_owned(), Some(&json!("modelNotFound")), false),
        (CAPACITY.to_owned(), None, true),
        (QUOTA.to_owned(), None, true),
        (SPEND.to_owned(), None, true),
        (SPEND.to_owned(), Some(&untyped), true),
        (compaction(CAPACITY), None, true),
        (compaction("rate limit exceeded: slow down"), None, true),
        (compaction(QUOTA), Some(&untyped), true),
    ] {
        // Only the app-server sends a type.
        let mut drive = started_drive();
        let error = json!({"message": text, "codexErrorInfo": info});
        drive.feed_line(&failed_turn(&error.to_string()));
        let mut outcomes = vec![("app-server", Box::new(drive).finish())];
        if info.is_none() {
            let failed = json!({"type": "turn.failed", "error": {"message": text}});
            outcomes.push(("exec", parse_lines(&[&failed.to_string()]).1));
        }
        for (drive, outcome) in outcomes {
            assert_eq!(outcome.end, Some(TurnEnd::Failed), "{drive}: {text}");
            assert_eq!(
                outcome.rate_limit.is_some() || outcome.overload.is_some(),
                limited,
                "{drive}: {text} as {info:?}"
            );
        }
    }
}

#[test]
fn an_error_report_that_says_nothing_stays_on_the_log() {
    for params in [
        json!({"threadId": "th-1", "willRetry": false}),
        json!({"threadId": "th-1", "willRetry": true}),
        json!({"threadId": "th-1", "error": {"codexErrorInfo": {"other": {}}}}),
    ] {
        let line = json!({"method": "error", "params": params}).to_string();
        let events = started_drive().feed_line(&line);
        assert!(warnings(&events)[0].contains(&line), "{events:?}");
    }
    let typed = json!({"threadId": "th-1", "error": {"codexErrorInfo": "modelNotFound"}});
    let line = json!({"method": "error", "params": typed}).to_string();
    let events = started_drive().feed_line(&line);
    assert!(
        matches!(&events[..], [Event::Log(log)] if log.message == "codex turn failed: modelNotFound"),
        "{events:?}"
    );
}

/// An async message whose question form repeats an option label, so it
/// does not map.
const UNMAPPED_ASYNC: &str = r#"{"method":"item/completed","params":{"threadId":"th-1","turnId":"tu-1","item":{"type":"agentMessage","id":"call-q","text":"Which color?\n- red\n- red","phase":"final_answer","memoryCitation":null,"delivery":"async","questions":[{"title":"Which color?","options":["red","red"]}]}}}"#;
const ORDINARY_ANSWER: &str = r#"{"method":"item/completed","params":{"threadId":"th-1","turnId":"tu-1","item":{"type":"agentMessage","id":"msg-1","text":"done","phase":"final_answer","memoryCitation":null,"delivery":null,"questions":null}}}"#;
const TURN_COMPLETED: &str =
    r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#;

/// The model's accepted `request_user_input_async` call posts one async
/// `agentMessage` keyed by the tool call id, and the ordinary final
/// message follows.
#[test]
fn a_captured_async_question_maps_to_one_async_form_and_no_text() {
    const TITLE: &str = "Pick one";
    let run = drive_fixture("app-server/tools.jsonl");
    assert_eq!(run.fed, run.total);
    assert_eq!(warnings(&run.events), [""; 0]);
    assert_eq!(
        run.questions,
        vec![NativeQuestion {
            id: "c6".to_owned(),
            node: None,
            questions: vec![QuestionSpec {
                id: TITLE.to_owned(),
                prompt: TITLE.to_owned(),
                options: Some(
                    ["A", "B"]
                        .map(|label| QuestionOption {
                            label: label.to_owned(),
                            detail: None,
                        })
                        .to_vec()
                ),
                freeform: None,
                multi: None,
                allow_other: Some(true),
                notes: None,
            }],
            is_async: true,
        }]
    );
    let texts: Vec<(&str, Option<bool>)> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::AgentText(t) => Some((t.text.as_str(), t.r#final)),
            _ => None,
        })
        .collect();
    assert_eq!(texts, [("done", Some(false)), ("done", Some(true))]);
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("done"));
}

#[test]
fn an_unmappable_async_form_warns_and_streams_as_interim_text() {
    let mut parser = started_drive();
    let events = parser.feed_line(UNMAPPED_ASYNC);
    let [Event::Log(warn), Event::AgentText(question)] = events.as_slice() else {
        panic!("unexpected events {events:?}");
    };
    assert_eq!(warn.level, "warn");
    assert_eq!(
        warn.message,
        "codex async question call-q not mapped: questions[0].options[1]: repeated"
    );
    assert_eq!(question.text, "Which color?\n- red\n- red");
    assert_eq!(question.r#final, Some(false));
    assert!(parser.take_questions().is_empty());

    let events = parser.feed_line(ORDINARY_ANSWER);
    let [Event::AgentText(answer)] = events.as_slice() else {
        panic!("unexpected events {events:?}");
    };
    assert_eq!(answer.r#final, Some(true));
}

#[test]
fn an_unmapped_async_message_is_the_final_text_of_a_turn_with_no_other() {
    let mut parser = started_drive();
    parser.feed_line(UNMAPPED_ASYNC);
    parser.feed_line(TURN_COMPLETED);
    assert_eq!(
        Box::new(parser).finish().final_text.as_deref(),
        Some("Which color?\n- red\n- red")
    );
}

#[test]
fn an_ordinary_message_wins_over_an_unmapped_async_one_in_either_order() {
    for lines in [
        [UNMAPPED_ASYNC, ORDINARY_ANSWER],
        [ORDINARY_ANSWER, UNMAPPED_ASYNC],
    ] {
        let mut parser = started_drive();
        for line in lines {
            parser.feed_line(line);
        }
        parser.feed_line(TURN_COMPLETED);
        assert_eq!(
            Box::new(parser).finish().final_text.as_deref(),
            Some("done")
        );
    }
}

const RETRIED_RATE_LIMIT: &str = r#"{"method":"error","params":{"error":{"message":"rate limit exceeded: Rate limit reached for requests","codexErrorInfo":"rateLimitExceeded"},"willRetry":true,"threadId":"th-1","turnId":"tu-1"}}"#;

/// A turn that fails for another reason than the one codex was waiting out.
#[test]
fn a_retried_rate_limit_error_does_not_label_a_later_failure() {
    let mut parser = started_drive();
    parser.feed_line(RETRIED_RATE_LIMIT);
    assert!(!parser.turn_over(), "a retried error does not end the turn");
    parser.feed_line(&failed_turn(
        r#"{"message":"The model `x` does not exist","codexErrorInfo":"modelNotFound"}"#,
    ));
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit, None);
}

/// The app-server's report of a failed request.
fn error_report(report: &str, info: &str, cause: Option<&str>) -> String {
    let info: serde_json::Value = serde_json::from_str(info).unwrap();
    json!({
        "method": "error",
        "params": {
            "error": {"message": report, "codexErrorInfo": info, "additionalDetails": cause},
            "willRetry": cause.is_some(),
            "threadId": "th-1",
            "turnId": "tu-1",
        },
    })
    .to_string()
}

#[test]
fn a_wait_ends_with_new_output_of_the_model_and_nothing_else() {
    let item = |phase: &str, kind: &str, id: &str| {
        json!({
            "method": format!("item/{phase}"),
            "params": {"threadId": "th-1", "turnId": "tu-1", "item": {"type": kind, "id": id}},
        })
        .to_string()
    };
    let usage = |thread: &str, turn: &str| {
        let total = json!({"totalTokens": 12, "inputTokens": 10, "outputTokens": 2});
        json!({
            "method": "thread/tokenUsage/updated",
            "params": {"threadId": thread, "turnId": turn, "tokenUsage": {"total": total}},
        })
        .to_string()
    };
    let limited = error_report(
        "Reconnecting... 1/5",
        r#"{"responseStreamDisconnected":{"httpStatusCode":429}}"#,
        Some("exceeded retry limit, last status: 429 Too Many Requests"),
    );
    let dropped = error_report(
        "Reconnecting... 2/5",
        r#"{"responseStreamDisconnected":{"httpStatusCode":null}}"#,
        Some("stream disconnected before completion: error sending request"),
    );
    let refused = error_report("The model `x` does not exist", r#""modelNotFound""#, None);
    for (what, line, waits) in [
        ("the same report", limited.clone(), true),
        (
            "the end of a running command",
            item("completed", "commandExecution", "call_1"),
            true,
        ),
        ("a steer", item("started", "userMessage", "um-2"), true),
        ("the usage of a child", usage("ch-1", "tu-9"), true),
        ("a retry for another reason", dropped, false),
        ("a final error", refused, false),
        ("reasoning", item("started", "reasoning", "rs-1"), false),
        ("a message", item("started", "agentMessage", "m-1"), false),
        (
            "a new command",
            item("started", "commandExecution", "call_2"),
            false,
        ),
        ("the usage of the request", usage("th-1", "tu-1"), false),
    ] {
        let mut parser = started_drive();
        parser.feed_line(&item("started", "commandExecution", "call_1"));
        parser.feed_line(&limited);
        parser.feed_line(&line);
        let limit = Box::new(parser).finish().rate_limit;
        assert_eq!(limit.is_some(), waits, "{what}");
    }
}

#[test]
fn a_typed_rate_limit_error_flags_a_turn_that_exhausts_its_retries() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"error","params":{"error":{"message":"Some copy the classifier has never seen.","codexErrorInfo":"rateLimitExceeded"},"willRetry":true,"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"Other copy the classifier has never seen.","codexErrorInfo":"rateLimitExceeded"}}}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the typed classification is the signal");
    assert_eq!(signal.detail, "Other copy the classifier has never seen.");
}

#[test]
fn a_rate_limit_failure_flags_on_its_copy_once_the_retries_run_out() {
    let mut parser = started_drive();
    parser.feed_line(RETRIED_RATE_LIMIT);
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"rate limit exceeded: Rate limit reached for requests","codexErrorInfo":"rateLimitExceeded"}}}}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    let signal = outcome
        .rate_limit
        .expect("the terminal failure is the signal");
    assert_eq!(
        signal.detail,
        "rate limit exceeded: Rate limit reached for requests"
    );
}

// Synthetic frames: `ErrorNotification` and `TurnError` as the
// app-server protocol serializes them, carrying the
// `CodexErrorInfo::ServerOverloaded` mapping and the engine's
// `CodexErr::ServerOverloaded` text.
const OVERLOADED_ERROR: &str = r#"{"message":"Selected model is at capacity. Please try a different model.","codexErrorInfo":"serverOverloaded","additionalDetails":null,"misalignment":null}"#;

fn overloaded_notification(will_retry: bool) -> String {
    format!(
        r#"{{"method":"error","params":{{"error":{OVERLOADED_ERROR},"willRetry":{will_retry},"threadId":"th-1","turnId":"tu-1"}}}}"#
    )
}

fn failed_turn(error: &str) -> String {
    format!(
        r#"{{"method":"turn/completed","params":{{"turn":{{"id":"tu-1","status":"failed","error":{error}}}}}}}"#
    )
}

#[test]
fn a_typed_overload_flags_the_overload_and_not_the_rate_limit() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"error","params":{"error":{"message":"You've hit your usage limit. Try again at 3:45 PM.","codexErrorInfo":"usageLimitExceeded"},"willRetry":true,"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(&overloaded_notification(false));
    parser.feed_line(&failed_turn(OVERLOADED_ERROR));
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(
        outcome.rate_limit, None,
        "the terminal overload clears the earlier rate-limit flag"
    );
    let signal = outcome.overload.expect("the typed overload is the signal");
    assert_eq!(
        signal.detail,
        "Selected model is at capacity. Please try a different model."
    );
}

#[test]
fn a_retried_overload_does_not_label_a_later_failure() {
    let mut parser = started_drive();
    parser.feed_line(&overloaded_notification(true));
    assert!(!parser.turn_over(), "a retried error does not end the turn");
    // A 5xx retry run serializes as `responseTooManyFailedAttempts`.
    parser.feed_line(&failed_turn(
        r#"{"message":"exceeded retry limit, last status: 503 Service Unavailable","codexErrorInfo":{"responseTooManyFailedAttempts":{"httpStatusCode":503}},"additionalDetails":null,"misalignment":null}"#,
    ));
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.overload, None);
    assert_eq!(outcome.rate_limit, None);
}

#[test]
fn a_config_warning_surfaces_its_summary_and_the_bubblewrap_one_is_dropped() {
    let mut parser = started_drive();
    let dropped = parser.feed_line(
        r#"{"method":"configWarning","params":{"summary":"Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.","details":null}}"#,
    );
    assert_eq!(
        dropped,
        Vec::new(),
        "the bubblewrap complaint is moot in the ctx sandbox"
    );
    let events = parser.feed_line(
        r#"{"method":"configWarning","params":{"summary":"unknown config key `web_serch`","details":null}}"#,
    );
    assert!(
        matches!(&events[..], [Event::Log(l)]
            if l.level == "warn" && l.message == "unknown config key `web_serch`"),
        "other config warnings surface their summary, got {events:?}"
    );
}

#[test]
fn a_runtime_warning_surfaces_its_message_as_a_warn_log() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"warning","params":{"threadId":"th-1","message":"Model metadata for `gpt-5.4-mini` not found. Defaulting to fallback metadata; this can degrade performance and cause issues."},"emittedAtMs":1790909618618}"#,
    );
    assert!(
        matches!(&events[..], [Event::Log(l)]
            if l.level == "warn"
                && l.message == "Model metadata for `gpt-5.4-mini` not found. Defaulting to fallback metadata; this can degrade performance and cause issues."),
        "the warning's message is the log text, got {events:?}"
    );
}

#[test]
fn reasoning_deltas_and_account_chatter_are_silent_beside_the_completed_item() {
    let mut parser = started_drive();
    for line in [
        r#"{"method":"account/updated","params":{"authMode":"chatgpt","planType":"plus"},"emittedAtMs":1790908914988}"#,
        r#"{"method":"item/started","params":{"item":{"type":"reasoning","id":"rs_0b64e94394fd2b4c016abf19fe4dd087d29546a9b519a0ad7a","summary":[],"content":[]},"threadId":"th-1","turnId":"tu-1","startedAtMs":1790908926335},"emittedAtMs":1790908926335}"#,
        r#"{"method":"item/reasoning/summaryPartAdded","params":{"threadId":"th-1","turnId":"tu-1","itemId":"rs_0b64e94394fd2b4c016abf19fe4dd087d29546a9b519a0ad7a","summaryIndex":0},"emittedAtMs":1790908927049}"#,
        r#"{"method":"item/reasoning/summaryTextDelta","params":{"threadId":"th-1","turnId":"tu-1","itemId":"rs_0b64e94394fd2b4c016abf19fe4dd087d29546a9b519a0ad7a","delta":"**Planning patch application using workspace**","summaryIndex":0},"emittedAtMs":1790908927049}"#,
        r#"{"method":"turn/diff/updated","params":{"threadId":"th-1","turnId":"tu-1","diff":"diff --git a/notes.txt b/notes.txt\nnew file mode 100644\nindex 0000000000000000000000000000000000000000..8073164848008c4e29ff8fd80dd643e83bf3988c\n--- /dev/null\n+++ b/notes.txt\n@@ -0,0 +1 @@\n+alpha-1\n"},"emittedAtMs":1790908927464}"#,
    ] {
        assert_eq!(parser.feed_line(line), Vec::new(), "silent: {line}");
    }

    let reasoning = parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"reasoning","id":"rs_0b64e94394fd2b4c016abf19fe4dd087d29546a9b519a0ad7a","summary":["**Planning patch application using workspace**"],"content":[]},"threadId":"th-1","turnId":"tu-1","completedAtMs":1790908927155},"emittedAtMs":1790908927157}"#,
    );
    assert!(
        matches!(&reasoning[..], [Event::AgentReasoning(r)]
            if r.summary == "**Planning patch application using workspace**"),
        "the completed item carries the delta's text, got {reasoning:?}"
    );
}

#[test]
fn command_output_deltas_stream_as_tool_output_between_start_and_finish() {
    let mut parser = started_drive();
    let early = parser.feed_line(
        r#"{"method":"item/commandExecution/outputDelta","params":{"threadId":"th-1","turnId":"tu-1","itemId":"exec-unannounced","delta":"stray\n"},"emittedAtMs":1790909578000}"#,
    );
    assert_eq!(
        early,
        Vec::new(),
        "a chunk for an unstarted call is dropped"
    );

    let mut events = parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"exec-f2b583ec-e84a-41c8-99e1-05c5958b3c31","pluginId":null,"scriptPath":null,"command":"/bin/bash -lc 'ctx ask \"What is the second codeword?\" --block 5'","cwd":"/workspace","processId":"52281","source":"unifiedExecStartup","status":"inProgress","commandActions":[{"type":"unknown","command":"ctx ask \"What is the second codeword?\" --block 5"}],"aggregatedOutput":null,"exitCode":null,"durationMs":null},"threadId":"th-1","turnId":"tu-1","startedAtMs":1790909578878},"emittedAtMs":1790909578878}"#,
    );
    events.extend(parser.feed_line(
        r#"{"method":"item/commandExecution/outputDelta","params":{"threadId":"th-1","turnId":"tu-1","itemId":"exec-f2b583ec-e84a-41c8-99e1-05c5958b3c31","delta":"detached: q2 (poll with ctx wait q2)\n"},"emittedAtMs":1790909583753}"#,
    ));
    events.extend(parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"exec-f2b583ec-e84a-41c8-99e1-05c5958b3c31","pluginId":null,"scriptPath":null,"command":"/bin/bash -lc 'ctx ask \"What is the second codeword?\" --block 5'","cwd":"/workspace","processId":"52281","source":"unifiedExecStartup","status":"completed","commandActions":[{"type":"unknown","command":"ctx ask \"What is the second codeword?\" --block 5"}],"aggregatedOutput":"detached: q2 (poll with ctx wait q2)\n","exitCode":0,"durationMs":4874},"threadId":"th-1","turnId":"tu-1","completedAtMs":1790909583752},"emittedAtMs":1790909583757}"#,
    ));
    let [
        Event::ToolStarted(start),
        Event::ToolOutput(output),
        Event::ToolFinished(finished),
    ] = events.as_slice()
    else {
        panic!("started, output, finished in order, got {events:?}");
    };
    let call = "exec-f2b583ec-e84a-41c8-99e1-05c5958b3c31";
    assert_eq!(
        (start.call_id.as_str(), start.tool.as_str()),
        (call, "bash")
    );
    assert_eq!(output.call_id, call);
    assert_eq!(output.chunk, "detached: q2 (poll with ctx wait q2)\n");
    assert_eq!(finished.call_id, call);
    assert!(finished.ok);
}

#[test]
fn an_mcp_tool_call_maps_to_paired_tool_events_named_by_server_and_tool() {
    let mut parser = started_drive();
    let started = parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"mcpToolCall","id":"exec-61633d2a-8f82-4c91-a148-30124e0709a1","server":"docs","tool":"resolve-library-id","status":"inProgress","arguments":{"libraryName":"react","query":"react"},"appContext":null,"mcpAppUi":null,"pluginId":null,"readOnlyHint":true,"result":null,"error":null,"durationMs":null},"threadId":"th-1","turnId":"tu-1","startedAtMs":1790909539643},"emittedAtMs":1790909539643}"#,
    );
    let [Event::ToolStarted(start)] = started.as_slice() else {
        panic!("the started item announces the call, got {started:?}");
    };
    assert_eq!(start.call_id, "exec-61633d2a-8f82-4c91-a148-30124e0709a1");
    assert_eq!(start.tool, "mcp__docs__resolve-library-id");
    assert_eq!(
        start.args,
        serde_json::json!({"libraryName": "react", "query": "react"})
    );

    let completed = parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"mcpToolCall","id":"exec-61633d2a-8f82-4c91-a148-30124e0709a1","server":"docs","tool":"resolve-library-id","status":"completed","arguments":{"libraryName":"react","query":"react"},"appContext":null,"mcpAppUi":null,"pluginId":null,"readOnlyHint":true,"result":{"content":[{"type":"text","text":"Available Libraries:\n\n- Title: React\n- Context7-compatible library ID: /reactjs/react.dev"}],"structuredContent":null,"_meta":null},"error":null,"durationMs":1887},"threadId":"th-1","turnId":"tu-1","completedAtMs":1790909541531},"emittedAtMs":1790909541532}"#,
    );
    let [Event::ToolFinished(finished)] = completed.as_slice() else {
        panic!("the completed item closes the call alone, got {completed:?}");
    };
    assert_eq!(
        finished.call_id,
        "exec-61633d2a-8f82-4c91-a148-30124e0709a1"
    );
    assert!(finished.ok);
    assert_eq!(finished.error, None);
    assert_eq!(
        finished.result.as_ref().unwrap()["content"][0]["text"],
        "Available Libraries:\n\n- Title: React\n- Context7-compatible library ID: /reactjs/react.dev"
    );
}

#[test]
fn a_failed_mcp_tool_call_takes_its_error_from_the_result_text() {
    let mut parser = started_drive();
    let mut events = parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"mcpToolCall","id":"exec-20901fbe-f084-41a7-be05-e0da1ff77179","server":"docs","tool":"resolve-library-id","status":"inProgress","arguments":{"libraryName":"react"},"appContext":null,"mcpAppUi":null,"pluginId":null,"readOnlyHint":true,"result":null,"error":null,"durationMs":null},"threadId":"th-1","turnId":"tu-1","startedAtMs":1790909534836},"emittedAtMs":1790909534839}"#,
    );
    events.extend(parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"mcpToolCall","id":"exec-20901fbe-f084-41a7-be05-e0da1ff77179","server":"docs","tool":"resolve-library-id","status":"failed","arguments":{"libraryName":"react"},"appContext":null,"mcpAppUi":null,"pluginId":null,"readOnlyHint":true,"result":{"content":[{"type":"text","text":"Input validation error: Invalid arguments for tool resolve-library-id: query: Invalid input: expected string, received undefined"}],"structuredContent":null,"_meta":null},"error":null,"durationMs":479},"threadId":"th-1","turnId":"tu-1","completedAtMs":1790909535316},"emittedAtMs":1790909535321}"#,
    ));
    let [Event::ToolStarted(_), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("a failed call still pairs, got {events:?}");
    };
    assert!(!finished.ok);
    assert_eq!(finished.result, None);
    assert_eq!(
        finished.error.as_deref(),
        Some(
            "Input validation error: Invalid arguments for tool resolve-library-id: query: Invalid input: expected string, received undefined"
        )
    );

    let typed = parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"mcpToolCall","id":"call_mcp2","server":"docs","tool":"query-docs","status":"failed","arguments":{},"result":{"content":[{"type":"text","text":"partial page before the cut"}]},"error":{"message":"tool call timed out"}},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(
        matches!(&typed[..], [Event::ToolStarted(_), Event::ToolFinished(f)]
            if !f.ok && f.result.is_none() && f.error.as_deref() == Some("tool call timed out")),
        "a typed error object wins over the result text, got {typed:?}"
    );
}

#[test]
fn a_failed_mcp_tool_call_without_error_text_keeps_its_result() {
    let mut parser = started_drive();
    let events = parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"mcpToolCall","id":"call_mcp3","server":"Kit","tool":"fetchPage","status":"failed","arguments":{},"result":{"content":[],"structuredContent":{"code":42}},"error":null},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    let [Event::ToolStarted(start), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("a failed call still pairs, got {events:?}");
    };
    assert_eq!(start.tool, "mcp__kit__fetchpage", "the name lowercases");
    assert!(!finished.ok);
    assert_eq!(finished.error, None);
    assert_eq!(
        finished.result,
        Some(serde_json::json!({"content": [], "structuredContent": {"code": 42}}))
    );
}

#[test]
fn an_image_view_item_maps_to_paired_tool_events_with_the_path() {
    let mut parser = started_drive();
    let mut events = parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"imageView","id":"call_img1","path":"/workspace/uploads/shot.png"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    events.extend(parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"imageView","id":"call_img1","path":"/workspace/uploads/shot.png"},"threadId":"th-1","turnId":"tu-1"}}"#,
    ));
    let [Event::ToolStarted(started), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("an image view maps to one started/finished pair, got {events:?}");
    };
    assert_eq!(started.tool, "image_view");
    assert_eq!(started.call_id, "call_img1");
    assert_eq!(started.args["path"], "/workspace/uploads/shot.png");
    assert_eq!(finished.call_id, "call_img1");
    assert!(finished.ok);
    assert_eq!(
        finished.result.as_ref().unwrap()["path"],
        "/workspace/uploads/shot.png"
    );
}

#[test]
fn a_refused_interrupt_still_ends_the_turn_interrupted() {
    let mut parser = started_drive();
    assert!(parser.interrupt());
    parser.take_stdin();
    let events = parser.feed_line(r#"{"id":9,"error":{"code":-32600,"message":"turn not found"}}"#);
    assert!(
        matches!(&events[..], [Event::Log(l)]
            if l.level == "warn" && l.message.contains("turn not found")),
        "the refusal is logged: {events:?}"
    );
    assert!(parser.turn_over(), "the backstop's decision stands");
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));
}

// Collaboration child threads observed as native nodes.

/// What one watched-drive fixture replay yields.
struct DrivenFixture {
    events: Vec<Event>,
    ops: Vec<NativeOp>,
    questions: Vec<NativeQuestion>,
    /// Every distinct occupancy value, sampled after each fed line.
    gauge: Vec<u64>,
    /// Lines fed before the parser reported the turn over.
    fed: usize,
    /// Lines in the fixture.
    total: usize,
    outcome: TurnOutcome,
}

/// Replays an app-server fixture through the watched drive as the turn
/// driver does: ops drained after every line, the feed stopping once
/// the parser reports the turn over.
fn drive_fixture(name: &str) -> DrivenFixture {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/codex")
            .join(name),
    )
    .unwrap();
    let mut events = Vec::new();
    let mut ops = Vec::new();
    let mut questions = Vec::new();
    let mut gauge = Vec::new();
    let mut fed = 0;
    for line in text.lines() {
        events.extend(parser.feed_line(line));
        ops.extend(parser.take_native_ops());
        questions.extend(parser.take_questions());
        if let Some(tokens) = parser.occupancy()
            && gauge.last() != Some(&tokens)
        {
            gauge.push(tokens);
        }
        fed += 1;
        if parser.turn_over() {
            break;
        }
    }
    DrivenFixture {
        events,
        ops,
        questions,
        gauge,
        fed,
        total: text.lines().count(),
        outcome: finish_replay(Box::new(parser)),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one captured stream drives the whole derivation sequence"
)]
fn a_spawned_child_thread_derives_a_native_node() {
    const CHILD: &str = "019f9021-9004-70f1-a625-4783964f0123";
    let run = drive_fixture("native-child.jsonl");

    assert_eq!(
        run.fed, run.total,
        "the child's turn/completed must not end the watched turn"
    );
    assert!(
        !run.events.iter().any(
            |e| matches!(e, Event::Log(l) if l.message.contains("unrecognized engine output"))
        ),
        "no fixture line degrades"
    );

    let [
        NativeOp::Open {
            key,
            parent,
            name,
            model,
            phase_index,
            phase_title,
            transcript,
            turn_live,
            steerable,
        },
        NativeOp::Update {
            key: k1,
            update: started,
        },
        NativeOp::TurnStarted { key: k_live },
        NativeOp::Update {
            key: k2,
            update: reply,
        },
        NativeOp::Update {
            key: k3,
            update: spend,
        },
        NativeOp::Update {
            key: k4,
            update: finished,
        },
        NativeOp::Close { key: k5, end },
    ] = run.ops.as_slice()
    else {
        panic!("unexpected ops: {:#?}", run.ops);
    };
    assert_eq!(key, CHILD, "the node is keyed by the child thread id");
    assert_eq!(parent, &None);
    assert!(
        !turn_live,
        "the announcement opens the node ahead of its first turn"
    );
    assert!(steerable, "v1 child accepts native steer");
    assert_eq!(
        k_live, CHILD,
        "the child's turn/started marks the announced node live"
    );
    assert_eq!(name.as_deref(), Some("Reply with the single word: pong"));
    assert_eq!(model.as_deref(), Some("gpt-5.4-mini"));
    assert_eq!((*phase_index, phase_title.as_deref()), (None, None));
    assert_eq!(
        transcript, &None,
        "no per-child transcript source exists; the node stays at the lifecycle floor"
    );
    for k in [k1, k2, k3, k4, k5] {
        assert_eq!(k, CHILD);
    }
    assert_eq!(started.phase, TaskPhase::Started);
    assert_eq!(started.task_id, CHILD);
    assert_eq!(
        started.call_id.as_deref(),
        Some("call_GQXiroBH0xSmRcJSEJCWe0pr"),
        "the started update links to the spawning collab item"
    );
    assert_eq!(started.status.as_deref(), Some("pendingInit"));
    assert_eq!(
        started.description.as_deref(),
        Some("Reply with the single word: pong")
    );
    assert!(
        started.agent_id.is_empty(),
        "the session layer stamps the node's id"
    );
    assert_eq!(reply.phase, TaskPhase::Updated);
    assert_eq!(reply.summary.as_deref(), Some("pong"));
    assert_eq!(spend.phase, TaskPhase::Updated);
    assert_eq!(
        spend.usage,
        Some(TaskUsage {
            tokens: 10719,
            tool_uses: 0,
            duration_ms: 0,
        }),
        "child spend rides the node-attributed update, visible but uncounted"
    );
    assert_eq!(finished.phase, TaskPhase::Finished);
    assert_eq!(finished.status.as_deref(), Some("completed"));
    assert_eq!(
        end,
        &NativeEnd::Completed {
            message: Some("pong".to_owned())
        }
    );

    // The gauge keys the main thread alone: the child's 10719-token
    // snapshot never lands on it.
    assert_eq!(run.gauge, vec![10673, 14733, 14824, 14924]);

    // The spawn and wait calls map to tool events on the watched
    // thread; the child's conversation stays off its typed stream.
    let tools: Vec<(&str, &str)> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some((t.tool.as_str(), t.call_id.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        tools,
        vec![
            ("spawn_agent", "call_GQXiroBH0xSmRcJSEJCWe0pr"),
            ("wait", "call_HxFFhQ19WHgViVVsZU229Qac"),
        ]
    );
    let finished_tools: Vec<&serde_json::Value> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(t) => t.result.as_ref(),
            _ => None,
        })
        .collect();
    assert_eq!(finished_tools.len(), 2);
    assert_eq!(finished_tools[0]["receiver_thread_ids"][0], CHILD);
    assert_eq!(
        finished_tools[1]["agents_states"][CHILD]["message"], "pong",
        "the wait item echoes the child's final reply"
    );
    assert!(
        !run.events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.text == "pong")),
        "child text must not leak into the watched turn's stream"
    );

    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("done"));
    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("019f9021-6fa0-7f03-8c5c-b6aa94ef0752")
    );
    assert_eq!(
        run.outcome.usage,
        Some(TurnUsage {
            input_tokens: 54_880,
            cached_input_tokens: Some(43_520),
            output_tokens: 274,
            cost_usd: None,
        }),
        "the turn's usage is every request of the main thread, never the child's"
    );
}

#[test]
fn a_child_still_open_at_the_parent_turn_end_keeps_waiting_and_nudges() {
    const CHILD: &str = "019f9023-520a-76b1-a988-33d8330b535b";
    let run = drive_fixture("native-child-orphan.jsonl");

    // The parent's turn/completed keeps stdin open while the child still
    // runs; once the child finishes later in the fixture, the parser
    // wakes the idle parent with an empty turn/start nudge.
    assert_eq!(
        run.fed, run.total,
        "the parent waits past its turn/completed for the live child"
    );
    assert_eq!(run.outcome.end, None, "waiting for the nudge turn to end");
    assert_eq!(run.outcome.final_text.as_deref(), Some("spawned"));

    let [
        NativeOp::Open { key, name, .. },
        NativeOp::Update {
            update: started, ..
        },
        NativeOp::TurnStarted { key: k_live },
        NativeOp::Update { .. },
        NativeOp::Update { .. },
        NativeOp::Update { .. },
        NativeOp::Close { key: k_close, .. },
    ] = run.ops.as_slice()
    else {
        panic!("unexpected ops: {:#?}", run.ops);
    };
    assert_eq!(key, CHILD);
    assert_eq!(k_live, CHILD);
    assert_eq!(k_close, CHILD);
    assert_eq!(name.as_deref(), Some("Reply with the single word: done."));
    assert_eq!(started.status.as_deref(), Some("pendingInit"));

    assert_eq!(run.gauge, vec![10679, 12523, 12573]);
}

#[test]
fn a_cold_child_turn_started_opens_the_node_defensively() {
    let mut parser = started_drive();
    assert!(
        parser
            .feed_line(
                r#"{"method":"turn/started","params":{"threadId":"ch-9","turn":{"id":"ct-1","status":"inProgress"}}}"#,
            )
            .is_empty()
    );
    let ops = parser.take_native_ops();
    let [
        NativeOp::Open {
            key,
            name,
            model,
            transcript,
            turn_live,
            ..
        },
        NativeOp::Update { update, .. },
    ] = ops.as_slice()
    else {
        panic!("unexpected ops: {ops:#?}");
    };
    assert_eq!(key, "ch-9");
    assert_eq!((name, model, transcript), (&None, &None, &None));
    assert!(turn_live, "a cold turn/started opens the node live");
    assert_eq!(update.phase, TaskPhase::Started);

    // The child's turn id never becomes the steer target.
    assert!(parser.steer(1, "wrap up"));
    let frames = parser.take_stdin();
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["params"]["expectedTurnId"], "tu-1");

    // The child's terminal closes its node, not the watched turn.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-9","turn":{"id":"ct-1","status":"failed","error":{"message":"boom"}}}}"#,
    );
    let ops = parser.take_native_ops();
    assert!(
        matches!(
            ops.last(),
            Some(NativeOp::Close {
                end: NativeEnd::Failed { message, .. },
                ..
            }) if message == "failed: boom"
        ),
        "unexpected ops: {ops:#?}"
    );
    assert!(
        !parser.turn_over(),
        "a child's turn/completed never ends the watched turn"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one captured stream drives the whole re-drive sequence"
)]
fn a_send_input_re_drive_reopens_a_fresh_child_node() {
    const CHILD: &str = "019f90eb-c3f2-7510-aad1-e8c422ed22cc";
    const TURN_1: &str = "019f90eb-c410-7f11-908d-134941c75019";
    const TURN_2: &str = "019f90eb-d59f-7371-97f8-64414ae0450a";
    let run = drive_fixture("native-child-multiturn.jsonl");

    assert_eq!(
        run.fed, run.total,
        "neither child turn/completed may end the watched turn"
    );
    assert!(
        !run.events.iter().any(
            |e| matches!(e, Event::Log(l) if l.message.contains("unrecognized engine output"))
        ),
        "no fixture line degrades"
    );

    // One full open/close cycle per child turn, all under the child
    // thread's key: the close hands the key back, so the second open
    // yields a fresh node.
    let [
        NativeOp::Open {
            key: open1,
            name: name1,
            model: model1,
            turn_live: live1,
            ..
        },
        NativeOp::Update {
            update: started1, ..
        },
        NativeOp::TurnStarted { key: k_live },
        NativeOp::Update { update: reply1, .. },
        NativeOp::Update { update: spend1, .. },
        NativeOp::Update {
            update: finished1, ..
        },
        NativeOp::Close {
            key: close1,
            end: end1,
        },
        NativeOp::Open {
            key: open2,
            parent: parent2,
            name: name2,
            model: model2,
            phase_index: phase2,
            phase_title: title2,
            transcript: transcript2,
            turn_live: live2,
            ..
        },
        NativeOp::Update {
            update: started2, ..
        },
        NativeOp::Update { update: reply2, .. },
        NativeOp::Update { update: spend2, .. },
        NativeOp::Update {
            update: finished2, ..
        },
        NativeOp::Close {
            key: close2,
            end: end2,
        },
    ] = run.ops.as_slice()
    else {
        panic!("unexpected ops: {:#?}", run.ops);
    };
    for key in [open1, close1, open2, close2, k_live] {
        assert_eq!(key, CHILD, "both cycles key by the child thread id");
    }
    assert!(!live1, "the announced open precedes the child's first turn");
    assert_eq!(name1.as_deref(), Some("reply with the single word red"));
    assert_eq!(model1.as_deref(), Some("gpt-5.4-mini"));
    assert_eq!(started1.phase, TaskPhase::Started);
    assert_eq!(started1.status.as_deref(), Some("pendingInit"));
    assert_eq!(reply1.summary.as_deref(), Some("red"));
    assert_eq!(spend1.usage.as_ref().map(|u| u.tokens), Some(10698));
    assert_eq!(finished1.phase, TaskPhase::Finished);
    assert_eq!(
        end1,
        &NativeEnd::Completed {
            message: Some("red".to_owned())
        }
    );

    // The reopened node is a defensive open: the re-drive carries no
    // spawn prompt or model on the child stream, and its turn/started
    // opens it live.
    assert_eq!(
        (name2, model2, parent2, transcript2),
        (&None, &None, &None, &None)
    );
    assert!(live2, "the re-driven open fires on turn/started");
    assert_eq!((*phase2, title2.as_deref()), (None, None));
    assert_eq!(started2.phase, TaskPhase::Started);
    assert_eq!(started2.call_id, None);
    assert_eq!(started2.status, None);
    assert_eq!(started2.description, None);
    assert_eq!(reply2.summary.as_deref(), Some("blue"));
    assert_eq!(spend2.usage.as_ref().map(|u| u.tokens), Some(21411));
    assert_eq!(finished2.status.as_deref(), Some("completed"));
    assert_eq!(
        end2,
        &NativeEnd::Completed {
            message: Some("blue".to_owned())
        }
    );

    // The collaboration items map to tool events on the watched
    // thread; sendInput rides the same path as spawn and wait.
    let tools: Vec<(&str, &str)> = run
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some((t.tool.as_str(), t.call_id.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        tools,
        vec![
            ("spawn_agent", "call_pDjntkbLn7qOEXYv5nGyTvYb"),
            ("wait", "call_oEgtF8sI0KpehuG1S30Aqbkc"),
            ("send_input", "call_dIeqYBduo4IaGLpgp05ruwaM"),
            ("wait", "call_2IwHc4QxwjhsXkg7m4ZrmR91"),
        ]
    );
    // The sendInput completion echoes the child's pre-send state: the
    // stale "red" reaches the tool result, and the op list above shows
    // it closed and reopened nothing.
    let send_input = run
        .events
        .iter()
        .find_map(|e| match e {
            Event::ToolFinished(t) if t.call_id == "call_dIeqYBduo4IaGLpgp05ruwaM" => {
                t.result.as_ref()
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(send_input["agents_states"][CHILD]["message"], "red");

    // The gauge keys the main thread alone across both child turns.
    assert_eq!(run.gauge, vec![10717, 14980, 15074, 15240, 15328, 15383]);

    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("done"));
    assert_eq!(
        run.outcome.engine_session.as_deref(),
        Some("019f90eb-99f2-7ea2-b708-8c38dcc14828")
    );
    let usage = run.outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (86_364, 358));

    // The current-turn-id tracking, replayed line by line: each child
    // turn/started sets it, each matching turn/completed clears it.
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/codex/native-child-multiturn.jsonl"),
    )
    .unwrap();
    let mut turns: Vec<Option<String>> = Vec::new();
    for line in text.lines() {
        parser.feed_line(line);
        let now = parser.child_turn(CHILD).map(str::to_owned);
        if turns.last() != Some(&now) {
            turns.push(now);
        }
        if parser.turn_over() {
            break;
        }
    }
    assert_eq!(
        turns,
        vec![
            None,
            Some(TURN_1.to_owned()),
            None,
            Some(TURN_2.to_owned()),
            None,
        ]
    );
}

#[test]
fn a_send_input_echo_never_closes_the_running_node_but_a_wait_echo_does() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call_s1","tool":"spawnAgent","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-9"],"prompt":"count to three","model":"gpt-5.4-mini","reasoningEffort":"low","agentsStates":{"ch-9":{"status":"pendingInit","message":null}}},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-9","turn":{"id":"ct-2","status":"inProgress"}}}"#,
    );
    parser.take_native_ops();
    assert_eq!(parser.child_turn("ch-9"), Some("ct-2"));

    // The sendInput echo carries the child's pre-send snapshot; the
    // node stays open and its in-flight turn id stands.
    let events = parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call_s2","tool":"sendInput","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-9"],"prompt":"now count to four","model":null,"reasoningEffort":null,"agentsStates":{"ch-9":{"status":"completed","message":"three"}}},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(
        matches!(&events[..], [Event::ToolStarted(t), Event::ToolFinished(_)]
            if t.tool == "send_input"),
        "the sendInput item still maps to tool events, got {events:?}"
    );
    assert!(
        parser.take_native_ops().is_empty(),
        "a sendInput echo must not touch the node"
    );
    assert_eq!(parser.child_turn("ch-9"), Some("ct-2"));

    // A wait echo remains the missed-terminal close.
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call_s3","tool":"wait","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-9"],"prompt":null,"model":null,"reasoningEffort":null,"agentsStates":{"ch-9":{"status":"completed","message":"four"}}},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    let ops = parser.take_native_ops();
    assert!(
        matches!(
            ops.last(),
            Some(NativeOp::Close {
                end: NativeEnd::Completed { message: Some(m) },
                ..
            }) if m == "four"
        ),
        "unexpected ops: {ops:#?}"
    );
}

// session.steer injection: the embedder text as a raw turn/steer.

#[test]
fn a_main_inject_emits_the_raw_turn_steer_and_stays_off_the_ladder() {
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut early = CodexAppServerParser::new(&watched);
    assert!(
        !early.steer_text("too soon"),
        "no channel before the turn is known"
    );

    let mut parser = started_drive();
    assert!(parser.steer_text("look at ci first"));
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["method"], "turn/steer");
    assert_eq!(steer["params"]["threadId"], "th-1");
    assert_eq!(steer["params"]["expectedTurnId"], "tu-1");
    assert_eq!(steer["params"]["input"][0]["type"], "text");
    assert_eq!(steer["params"]["input"][0]["text"], "look at ci first");

    // The inject id space never feeds the ladder's delivery marker.
    let id = steer["id"].as_u64().unwrap();
    assert!(
        parser
            .feed_line(&format!(r#"{{"id":{id},"result":{{"turnId":"tu-1"}}}}"#))
            .is_empty()
    );
    assert_eq!(parser.steered(), 0);

    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(
        !parser.steer_text("gone"),
        "no channel once the turn is over"
    );
}

#[test]
fn an_async_inject_reject_degrades_without_touching_the_turn() {
    let mut parser = started_drive();
    assert!(parser.steer_text("late text"));
    let frames = parser.take_stdin();
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    let id = steer["id"].as_u64().unwrap();
    let events = parser.feed_line(&format!(
        r#"{{"id":{id},"error":{{"code":-32600,"message":"no active turn to steer"}}}}"#
    ));
    assert!(events.is_empty(), "the reject is not an engine failure");
    assert!(!parser.turn_over());
    assert_eq!(parser.steered(), 0);
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
}

#[test]
fn a_child_inject_targets_its_in_flight_turn_and_idle_windows_refuse() {
    const CHILD: &str = "019f90eb-c3f2-7510-aad1-e8c422ed22cc";
    const TURN_1: &str = "019f90eb-c410-7f11-908d-134941c75019";
    const TURN_2: &str = "019f90eb-d59f-7371-97f8-64414ae0450a";
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/codex/native-child-multiturn.jsonl"),
    )
    .unwrap();
    let mut lines = text.lines();

    // At the spawn announcement the child is known but has no in-flight
    // turn: the steer refuses without an engine round-trip.
    for line in lines.by_ref() {
        parser.feed_line(line);
        let opened = parser
            .take_native_ops()
            .iter()
            .any(|op| matches!(op, NativeOp::Open { key, .. } if key == CHILD));
        if opened {
            break;
        }
    }
    assert_eq!(parser.child_turn(CHILD), None);
    assert!(!parser.steer_native_text(CHILD, "not yet"));

    // Mid first child turn: the frame rides the child's own thread and
    // its current turn id, the text verbatim.
    for line in lines.by_ref() {
        parser.feed_line(line);
        if parser.child_turn(CHILD) == Some(TURN_1) {
            break;
        }
    }
    parser.take_stdin();
    assert!(!parser.steer_native_text("th-unknown", "hi"));
    assert!(parser.steer_native_text(CHILD, "make it red"));
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["method"], "turn/steer");
    assert_eq!(steer["params"]["threadId"], CHILD);
    assert_eq!(steer["params"]["expectedTurnId"], TURN_1);
    assert_eq!(steer["params"]["input"][0]["text"], "make it red");

    // Idle after its turn/completed: the closed entry refuses.
    for line in lines.by_ref() {
        parser.feed_line(line);
        if parser.child_turn(CHILD).is_none() {
            break;
        }
    }
    assert!(!parser.steer_native_text(CHILD, "too late"));

    // The re-driven second turn steers under its own turn id.
    for line in lines.by_ref() {
        parser.feed_line(line);
        if parser.child_turn(CHILD) == Some(TURN_2) {
            break;
        }
    }
    parser.take_stdin();
    assert!(parser.steer_native_text(CHILD, "make it blue"));
    let frames = parser.take_stdin();
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["params"]["threadId"], CHILD);
    assert_eq!(steer["params"]["expectedTurnId"], TURN_2);
    assert_eq!(steer["params"]["input"][0]["text"], "make it blue");
}

// What the engine writes about a failure on its way out of the adapter.

const BODY: &str = "BODYMARKER";
const TOKEN: &str = "sk-proj-MARKERTOKEN0123456789abcdef";

/// The forms in which codex passes on the answer of a provider, each with
/// what is left of it.
fn provider_answers() -> Vec<(String, &'static str)> {
    let object = json!({
        "error": {"message": format!("Bad field, see {TOKEN} now"), "param": BODY},
        "detail": BODY,
    });
    let html = format!("<html>\n<body>\n{BODY} {TOKEN}\n</body>\n</html>");
    let sentence = "Bad field, see [redacted] now";
    vec![
        (object.to_string(), sentence),
        (json!([object]).to_string(), sentence),
        (
            format!("unexpected status 500 Internal Server Error: {html}, url: https://h/v1"),
            "unexpected status 500 Internal Server Error",
        ),
        (
            format!("GET https://h/usage failed: 401 Unauthorized; content-type=x; body={object}"),
            "GET https://h/usage failed: 401 Unauthorized",
        ),
        (
            format!("Error running remote compact task: {object}"),
            "Error running remote compact task: Bad field, see [redacted] now",
        ),
        (
            format!(
                "Falling back from WebSockets to HTTPS transport. unexpected status 403 Forbidden: {object}"
            ),
            "Falling back from WebSockets to HTTPS transport. unexpected status 403 Forbidden",
        ),
    ]
}

/// Whether a text holds what codex wrote and nothing else of an answer.
fn is_fit(text: &str, kept: &str) -> bool {
    text.contains(kept) && !text.contains(BODY) && !text.contains("MARKERTOKEN")
}

/// What a parser is given: a line of stdout or of stderr.
enum Fed {
    Out(serde_json::Value),
    Plain(String),
    Err(String),
}

type Feed = fn(&str) -> Fed;

/// Every place where a text of the engine enters an event, the outcome of a
/// turn, or a native node on `codex exec`.
const EXEC_ENTRIES: &[(&str, Feed)] = &[
    ("the failure of the turn", |text| {
        Fed::Out(json!({"type": "turn.failed", "error": {"message": text}}))
    }),
    ("an error", |text| {
        Fed::Out(json!({"type": "error", "message": text}))
    }),
    ("a repeated request", |text| {
        Fed::Out(json!({"type": "error", "message": format!("Reconnecting... 1/5 ({text})")}))
    }),
    ("the detail of a limit", |text| {
        Fed::Out(json!({"type": "error", "message": format!("rate limit exceeded: {text}")}))
    }),
    ("the detail of a limit it waits out", |text| {
        let report = format!("Reconnecting... 1/5 (rate limit exceeded: {text})");
        Fed::Out(json!({"type": "error", "message": report}))
    }),
    ("a warning", |text| {
        exec_item(&json!({"id": "item_0", "type": "error", "message": text}))
    }),
    ("the state of a child", |text| {
        let states = json!({"ch-1": {"status": "errored", "message": text}});
        exec_item(
            &json!({"id": "item_0", "type": "collab_tool_call", "tool": "wait", "agents_states": states}),
        )
    }),
    ("the error of an MCP call", |text| {
        exec_item(
            &json!({"id": "item_0", "type": "mcp_tool_call", "server": "s", "tool": "t", "status": "failed", "error": {"message": text}}),
        )
    }),
    ("an unknown item", |text| {
        exec_item(&json!({"id": "item_0", "type": "novel", "reason": text}))
    }),
    ("an unknown event", |text| {
        Fed::Out(json!({"type": "novel", "reason": [text]}))
    }),
    ("a line that is no JSON", |text| {
        Fed::Plain(format!("warning: {text}"))
    }),
    ("stderr", |text| Fed::Err(text.to_owned())),
];

/// The same on `codex app-server`.
const APP_SERVER_ENTRIES: &[(&str, Feed)] = &[
    ("the failure of the turn", |text| {
        let turn = json!({"id": "tu-1", "status": "failed", "error": {"message": text}});
        notification("turn/completed", &json!({"turn": turn}))
    }),
    ("a failed turn", |text| {
        notification("turn/failed", &json!({"error": {"message": text}}))
    }),
    ("an error", |text| {
        notification("error", &json!({"error": {"message": text}}))
    }),
    ("a repeated request", |text| {
        let error = json!({"message": "Reconnecting... 1/5", "additionalDetails": text});
        notification("error", &json!({"willRetry": true, "error": error}))
    }),
    ("the detail of a limit it waits out", |text| {
        let error = json!({"message": "Reconnecting... 1/5", "additionalDetails": format!("rate limit exceeded: {text}")});
        notification("error", &json!({"willRetry": true, "error": error}))
    }),
    ("the refusal of the handshake", |text| refusal(1, text)),
    ("the refusal of the thread", |text| refusal(2, text)),
    ("the refusal of the turn", |text| refusal(3, text)),
    ("the refusal of the interrupt", |text| refusal(9, text)),
    ("a warning", |text| {
        notification("warning", &json!({"threadId": "th-1", "message": text}))
    }),
    ("a warning about the config", |text| {
        notification("configWarning", &json!({"summary": text}))
    }),
    ("the name of a limit", |text| {
        let limits = json!({"limitName": text, "rateLimitReachedType": "rate_limit_reached"});
        notification("account/rateLimits/updated", &json!({"rateLimits": limits}))
    }),
    ("the state of a child", |text| {
        let states = json!({"ch-1": {"status": "errored", "message": text}});
        app_item(
            &json!({"id": "c-1", "type": "collabAgentToolCall", "tool": "wait", "agentsStates": states}),
        )
    }),
    ("the failed turn of a child", |text| {
        notification(
            "turn/failed",
            &json!({"threadId": "ch-1", "error": {"message": text}}),
        )
    }),
    ("the end of a child's turn", |text| {
        let turn = json!({"id": "tu-9", "status": "failed", "error": {"message": text}});
        notification("turn/completed", &json!({"threadId": "ch-1", "turn": turn}))
    }),
    ("the error of an MCP call", |text| {
        app_item(
            &json!({"id": "m-1", "type": "mcpToolCall", "server": "s", "tool": "t", "status": "failed", "error": {"message": text}}),
        )
    }),
    ("an unknown item", |text| {
        app_item(&json!({"id": "n-1", "type": "novel", "reason": text}))
    }),
    ("an unknown notification", |text| {
        notification("novel/event", &json!({"reason": [text]}))
    }),
    ("a request of the server", |text| {
        Fed::Out(json!({"id": 77, "method": "novel/ask", "params": {"reason": text}}))
    }),
    ("a line that is no JSON", |text| {
        Fed::Plain(format!("warning: {text}"))
    }),
    ("stderr", |text| Fed::Err(text.to_owned())),
];

fn exec_item(item: &serde_json::Value) -> Fed {
    Fed::Out(json!({"type": "item.completed", "item": item}))
}

fn notification(method: &str, params: &serde_json::Value) -> Fed {
    Fed::Out(json!({"method": method, "params": params}))
}

fn app_item(item: &serde_json::Value) -> Fed {
    notification("item/completed", &json!({"threadId": "th-1", "item": item}))
}

fn refusal(id: u64, text: &str) -> Fed {
    Fed::Out(json!({"id": id, "error": {"code": -32600, "message": text}}))
}

/// Feeds one line and returns all that leaves the parser because of it.
fn let_out(mut parser: Box<dyn TurnParser>, fed: Fed) -> String {
    let events: Vec<Event> = match fed {
        Fed::Out(line) => parser.feed_line(&line.to_string()),
        Fed::Plain(line) => parser.feed_line(&line.replace('\n', " ")),
        Fed::Err(text) => {
            let record = format!("2026-12-26T06:45:13.4Z ERROR codex_core: {text}");
            let lines = record.lines();
            lines
                .flat_map(|line| parser.feed_stderr_line(line))
                .collect()
        }
    };
    let ops = parser.take_native_ops();
    let outcome = parser.finish();
    let events: Vec<_> = events.iter().map(|e| e.to_data().unwrap()).collect();
    format!(
        "{events:?} {ops:?} {:?} {:?}",
        outcome.rate_limit, outcome.overload
    )
}

#[test]
fn no_text_of_the_engine_brings_the_answer_of_a_provider_with_it() {
    let exec = || Box::new(CodexParser::default()) as Box<dyn TurnParser>;
    // One child runs, and its thread is known.
    let app_server = || {
        let mut parser = started_drive();
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"tu-9"}}}"#,
        );
        parser.take_native_ops();
        Box::new(parser) as Box<dyn TurnParser>
    };
    let inject = || {
        let mut parser = CodexAppServerParser::new(&carrying_spec(Some("th-1"), CARRY_TEXT));
        open_thread(&mut parser);
        Box::new(parser) as Box<dyn TurnParser>
    };
    let mut wrong = Vec::new();
    for (answer, kept) in provider_answers() {
        let mut left = Vec::new();
        for (entry, feed) in EXEC_ENTRIES {
            left.push((format!("exec, {entry}"), let_out(exec(), feed(&answer))));
        }
        for (entry, feed) in APP_SERVER_ENTRIES {
            left.push((
                format!("app-server, {entry}"),
                let_out(app_server(), feed(&answer)),
            ));
        }
        let entry = "app-server, the refusal of a carry".to_owned();
        left.push((entry, let_out(inject(), refusal(4, &answer))));
        left.retain(|(_, text)| !is_fit(text, kept));
        wrong.extend(left);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
/// The text of a completed child is the model's, not an error.
#[test]
fn the_answer_of_a_completed_child_stays_as_it_is() {
    let answer = format!("it said unexpected status 500: {BODY}");
    let states = json!({"ch-1": {"status": "completed", "message": answer}});
    let item = json!({"id": "item_0", "type": "collab_tool_call", "tool": "wait", "agents_states": states});
    let left = let_out(Box::new(CodexParser::default()), exec_item(&item));
    assert!(left.contains(&answer), "{left}");
}

/// Every place where a text of the engine enters an [`EngineError`]: the
/// two answers a query waits for, and the last line of a login.
#[tokio::test]
async fn no_engine_error_brings_the_answer_of_a_provider_with_it() {
    let mut wrong = Vec::new();
    for (answer, kept) in provider_answers() {
        let mut left = Vec::new();
        for (entry, id) in [("the handshake of a query", 1_usize), ("a query", 2)] {
            let handshake = json!({"id": 1, "result": {}}).to_string();
            let error = json!({"id": id, "error": {"code": -32600, "message": answer}}).to_string();
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join("auth.json"), r#"{"OPENAI_API_KEY":"k"}"#).unwrap();
            let responses = [handshake.as_str(), error.as_str()];
            let bin = fake_app_server(dir.path(), "", &responses[(2 - id)..]);
            let engine = CodexEngine::new().with_app_server_binary(bin);
            let error = engine.usage(&profile_in(dir.path())).await.unwrap_err();
            left.push((entry, error.to_string()));
            let error = engine.models(&profile_in(dir.path())).await.unwrap_err();
            left.push((entry, error.to_string()));
        }
        for (entry, method) in [
            ("a device login", LoginMethod::DeviceAuth),
            ("a key login", LoginMethod::ApiKey),
        ] {
            let script = format!("#stdin\nError logging in: {answer}\n#exit 1\n");
            let mut rig = login_rig(&script);
            rig.input_tx.send("a-pasted-key".to_owned()).await.unwrap();
            let flow = run_login_flow(
                &rig.env,
                method,
                Path::new("/nonexistent-bin"),
                &rig.profile,
                &rig.sink,
                &mut rig.inputs,
                &rig.cancel,
            );
            let error = timeout(LOGIN_WAIT, flow).await.unwrap().unwrap_err();
            left.push((entry, error.to_string()));
        }
        left.retain(|(_, text)| !is_fit(text, kept));
        wrong.extend(left);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_v2_child_opens_from_sub_agent_activity_and_refuses_steer() {
    const CHILD: &str = "01a2ab22-8eb2-7470-91df-c3f64e0ad599";
    let run = drive_fixture("app-server/child-v2.jsonl");
    assert!(
        !run.events.iter().any(
            |e| matches!(e, Event::Log(l) if l.message.contains("unrecognized engine output"))
        ),
        "no v2 child line degrades: {:?}",
        warnings(&run.events)
    );
    assert_eq!(run.outcome.end, Some(TurnEnd::Completed));
    assert_eq!(run.outcome.final_text.as_deref(), Some("root done"));

    let opens: Vec<_> = run
        .ops
        .iter()
        .filter_map(|op| match op {
            NativeOp::Open {
                key,
                name,
                model,
                turn_live,
                steerable,
                ..
            } => Some((
                key.as_str(),
                name.as_deref(),
                model.as_deref(),
                *turn_live,
                *steerable,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        opens.first().copied(),
        Some((CHILD, Some("kid"), Some("gpt-6-luna"), false, false)),
        "subAgentActivity opens the v2 child with name, model, and steerable=false: {opens:#?}"
    );
    assert!(
        opens.iter().all(|(_, _, _, _, steerable)| !steerable),
        "re-driven v2 child stays non-steerable: {opens:#?}"
    );

    // Steering a live v2 child refuses before writing any stdin frame.
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    let mut parser = CodexAppServerParser::new(&watched);
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/codex/app-server/child-v2.jsonl"),
    )
    .unwrap();
    for line in text.lines() {
        parser.feed_line(line);
        if parser.child_turn(CHILD).is_some() {
            break;
        }
    }
    parser.take_stdin();
    assert!(
        !parser.steer_native_text(CHILD, "redirect"),
        "v2 child must refuse native steer"
    );
    assert!(
        parser.take_stdin().is_empty(),
        "refused v2 steer must write no frame"
    );
}

#[test]
fn app_server_waits_for_live_children_and_nudges_once_they_end() {
    for v2 in [false, true] {
        let mut parser = started_drive();
        if v2 {
            parser.feed_line(
                r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna","reasoningEffort":"low"},"threadId":"th-1","turnId":"tu-1"}}"#,
            );
        } else {
            parser.feed_line(
                r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"s0","tool":"spawnAgent","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-1"],"prompt":"work","model":"gpt-5.6-luna","agentsStates":{"ch-1":{"status":"pendingInit","message":null}}},"threadId":"th-1","turnId":"tu-1"}}"#,
            );
        }
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
        );
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial answer","phase":"final_answer"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":2100,"inputTokens":2000,"cachedInputTokens":800,"outputTokens":100},"last":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"modelContextWindow":258400}}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
        );

        assert!(!parser.turn_over(), "v2={v2}: waits for live child");
        assert!(parser.background_wait(), "v2={v2}: holds stall timer");
        assert!(parser.answer_waiting(), "v2={v2}: parent answer is ready");
        assert!(parser.take_stdin().is_empty(), "v2={v2}: no nudge yet");

        // Child finishes: parser wakes the idle parent with an empty turn/start.
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"mk-1","text":"kid result"},"threadId":"ch-1","turnId":"ct-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
        );
        assert!(!parser.turn_over(), "v2={v2}: nudge turn is running");
        assert!(
            !parser.background_wait(),
            "v2={v2}: nudge turn is active on parent"
        );
        assert!(!parser.answer_waiting(), "v2={v2}: waiting for nudge reply");
        let frames = parser.take_stdin();
        assert_eq!(frames.len(), 1, "v2={v2}: one nudge frame");
        let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(nudge["method"], "turn/start", "v2={v2}");
        assert_eq!(nudge["params"]["threadId"], "th-1", "v2={v2}");
        assert_eq!(nudge["params"]["input"], json!([]), "v2={v2}");
        let nudge_id = nudge["id"].as_u64().unwrap();

        // Nudge turn completes with updated usage and final reply.
        parser.feed_line(&format!(
            r#"{{"id":{nudge_id},"result":{{"turn":{{"id":"tu-2","status":"inProgress"}}}}}}"#
        ));
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#,
        );
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"final after child"},"threadId":"th-1","turnId":"tu-2"}}"#,
        );
        parser.feed_line(
            r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-2","tokenUsage":{"total":{"totalTokens":3150,"inputTokens":3000,"cachedInputTokens":1200,"outputTokens":150},"last":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"modelContextWindow":258400}}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#,
        );

        assert!(parser.turn_over(), "v2={v2}: turn ends after nudge");
        assert!(!parser.background_wait(), "v2={v2}");
        assert!(parser.take_stdin().is_empty(), "v2={v2}: no second nudge");
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "v2={v2}");
        assert_eq!(
            outcome.final_text.as_deref(),
            Some("final after child"),
            "v2={v2}"
        );
        assert_eq!(
            outcome.usage,
            Some(TurnUsage {
                input_tokens: 3000,
                cached_input_tokens: Some(1200),
                output_tokens: 150,
                cost_usd: None,
            }),
            "v2={v2}: nudge usage accumulates into turn total"
        );
    }
}

#[test]
fn app_server_nudges_for_v2_child_ending_during_answer_but_not_after_tool() {
    // v2 child finishes while parent answers, with no parent tool completing after it.
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(!parser.turn_over(), "unseen v2 child result needs a nudge");
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));

    // v2 child finishes before a synchronous parent tool completes: already delivered.
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"fileChange","id":"fc-1","changes":[],"status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"fileChange","id":"fc-1","changes":[],"status":"completed"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"saw it"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(
        parser.turn_over(),
        "tool completion already delivered the v2 result"
    );
    assert!(parser.take_stdin().is_empty());
}

#[test]
fn app_server_failed_child_triggers_nudge_when_parent_idle() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"failed","error":{"message":"kid broke"}}}}"#,
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn app_server_steer_while_idle_starts_a_turn_and_keeps_ended() {
    let mut parser = started_drive();
    // Spawn two v2 children.
    for (id, thread, path) in [("s0", "ch-1", "/root/k1"), ("s1", "ch-2", "/root/k2")] {
        parser.feed_line(&format!(
            r#"{{"method":"item/started","params":{{"item":{{"type":"subAgentActivity","id":"{id}","kind":"started","agentThreadId":"{thread}","agentPath":"{path}","model":"gpt-6-luna"}},"threadId":"th-1","turnId":"tu-1"}}}}"#
        ));
        parser.feed_line(&format!(
            r#"{{"method":"turn/started","params":{{"threadId":"{thread}","turn":{{"id":"ct-{id}","status":"inProgress"}}}}}}"#
        ));
    }
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    // First child ends while parent waits.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-s0","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    // Steer arrives while parent is idle: sends turn/start, not turn/steer.
    assert!(parser.steer_text("check ch-1 too"));
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let frame: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(frame["method"], "turn/start");
    assert_eq!(frame["params"]["threadId"], "th-1");
    assert_eq!(frame["params"]["input"][0]["text"], "check ch-1 too");
    let steer_id = frame["id"].as_u64().unwrap();

    // Steer turn answers without calling a tool (so queued v2 mail was not sampled).
    parser.feed_line(&format!(
        r#"{{"id":{steer_id},"result":{{"turn":{{"id":"tu-2","status":"inProgress"}}}}}}"#
    ));
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-2","content":[{"type":"text","text":"check ch-1 too"}]},"threadId":"th-1","turnId":"tu-2"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"acknowledged"},"threadId":"th-1","turnId":"tu-2"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#,
    );
    // ch-2 is still live, so parent waits again and answer_waiting is true again.
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    // Now ch-2 finishes: nudge turn/start with empty input must still fire.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-2","turn":{"id":"ct-s1","status":"completed"}}}"#,
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn app_server_interrupt_while_waiting_and_terminal_parent_statuses() {
    // Interrupt while waiting settles interrupted and closes stdin.
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.interrupt());
    assert!(parser.turn_over());
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());
    assert!(parser.take_stdin().is_empty());
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Interrupted));

    // Parent failed or interrupted ends immediately even with a live child.
    for (status, expected) in [
        ("failed", TurnEnd::Failed),
        ("interrupted", TurnEnd::Interrupted),
    ] {
        let mut parser = started_drive();
        parser.feed_line(
            r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
        );
        parser.feed_line(&format!(
            r#"{{"method":"turn/completed","params":{{"threadId":"th-1","turn":{{"id":"tu-1","status":"{status}"}}}}}}"#
        ));
        assert!(parser.turn_over(), "status={status}");
        assert!(!parser.background_wait(), "status={status}");
        assert!(!parser.answer_waiting(), "status={status}");
        assert_eq!(
            Box::new(parser).finish().end,
            Some(expected),
            "status={status}"
        );
    }
}

#[test]
fn commands_left_open_at_turn_end_report_stopped_commands_without_waiting() {
    // App-server: two commands started, one completed, one left running.
    let mut app = started_drive();
    app.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"c1","command":"echo ok","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    app.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"c1","command":"echo ok","status":"completed","exitCode":0,"aggregatedOutput":"ok\n"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    app.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"c2","command":"sleep 60","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    app.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    app.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(app.turn_over(), "app-server never waits for shell commands");
    assert!(!app.background_wait());
    let outcome = Box::new(app).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(1));

    // Exec: two commands started and left open.
    let mut exec = CodexParser::default();
    exec.feed_line(r#"{"type":"thread.started","thread_id":"th-1"}"#);
    exec.feed_line(r#"{"type":"turn.started"}"#);
    exec.feed_line(
        r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"sleep 60","status":"in_progress"}}"#,
    );
    exec.feed_line(
        r#"{"type":"item.started","item":{"id":"item_2","type":"command_execution","command":"sleep 90","status":"in_progress"}}"#,
    );
    exec.feed_line(
        r#"{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"done"}}"#,
    );
    exec.feed_line(r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#);
    let outcome = Box::new(exec).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(2));
}

#[test]
fn prompt_delivery_and_steer_confirmation_on_codex_drives() {
    // App-server: EOF or error before turn/start reply marks input_undelivered.
    let watched = TurnSpec {
        watched: true,
        ..spec(Some("th-1"))
    };
    let mut before_reply = CodexAppServerParser::new(&watched);
    before_reply.feed_line(r#"{"id":1,"result":{"userAgent":"codex"}}"#);
    before_reply.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#);
    assert!(Box::new(before_reply).finish().input_undelivered);

    let mut resume_err = CodexAppServerParser::new(&watched);
    resume_err.feed_line(r#"{"id":1,"result":{"userAgent":"codex"}}"#);
    resume_err.feed_line(r#"{"id":2,"error":{"code":-32603,"message":"failed to read thread"}}"#);
    let outcome = Box::new(resume_err).finish();
    assert!(!outcome.lost_session);
    assert!(outcome.input_undelivered);

    // App-server: after turn/start reply, input_undelivered is false.
    let mut after_reply = started_drive();
    after_reply.feed_line(
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"boom"}}}}"#,
    );
    assert!(!Box::new(after_reply).finish().input_undelivered);

    // Exec: failure before turn.started marks input_undelivered; after turn.started does not.
    let mut exec_early = CodexParser::default();
    exec_early
        .feed_stderr_line("Error: thread/resume: thread/resume failed: failed to read thread");
    let outcome = Box::new(exec_early).finish();
    assert!(!outcome.lost_session);
    assert!(outcome.input_undelivered);

    let mut exec_started = CodexParser::default();
    exec_started.feed_line(r#"{"type":"thread.started","thread_id":"th-1"}"#);
    exec_started.feed_line(r#"{"type":"turn.started"}"#);
    exec_started.feed_line(r#"{"type":"turn.failed","error":{"message":"boom"}}"#);
    assert!(!Box::new(exec_started).finish().input_undelivered);

    // App-server: turn/steer reply alone does not confirm delivery; userMessage does.
    let mut parser = started_drive();
    assert!(parser.steer(1, "wrap up now"));
    let frames = parser.take_stdin();
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    let id = steer["id"].as_u64().unwrap();
    parser.feed_line(&format!(r#"{{"id":{id},"result":{{"turnId":"tu-1"}}}}"#));
    assert_eq!(
        parser.steered(),
        0,
        "turn/steer reply arrives before the model request and must not confirm delivery"
    );
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"userMessage","id":"u-s1","content":[{"type":"text","text":"wrap up now"}]},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert_eq!(parser.steered(), 1, "userMessage confirms steer delivery");
}

#[test]
fn failed_idle_ladder_turn_start_recovers_background_wait() {
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    assert!(parser.steer(1, "wrap up"));
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let req: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(req["method"], "turn/start");
    let id = req["id"].as_u64().unwrap();
    assert!(!parser.background_wait());

    let events = parser.feed_line(&format!(
        r#"{{"id":{id},"error":{{"code":-32600,"message":"cannot start turn"}}}}"#
    ));
    assert!(events.is_empty());
    assert!(!parser.turn_over());
    assert_eq!(parser.steered(), 0);
    assert!(
        parser.background_wait(),
        "failed idle ladder turn/start must restore background_wait"
    );
    assert!(
        parser.answer_waiting(),
        "failed idle ladder turn/start must restore answer_waiting"
    );

    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
    );
    let frames = parser.take_stdin();
    assert_eq!(
        frames.len(),
        1,
        "child completion must still trigger the empty nudge"
    );
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn rejected_steer_before_turn_completed_promotes_while_child_lives() {
    // With a live child, a -32600 arriving before turn/completed promotes to
    // turn/start once turn/completed parks the parent in idle.
    let mut parser = started_drive();
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    assert!(parser.steer_text("follow up"));
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1);
    let steer: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(steer["method"], "turn/steer");
    let steer_id = steer["id"].as_u64().unwrap();

    parser.feed_line(&format!(
        r#"{{"id":{steer_id},"error":{{"code":-32600,"message":"no active turn to steer"}}}}"#
    ));
    assert!(
        parser.take_stdin().is_empty(),
        "no promotion while the parent turn has not completed yet"
    );

    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(!parser.turn_over());
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());
    let frames = parser.take_stdin();
    assert_eq!(
        frames.len(),
        1,
        "rejected steer must promote to turn/start when turn/completed enters idle"
    );
    let promoted: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(promoted["method"], "turn/start");
    assert_eq!(promoted["params"]["input"][0]["text"], "follow up");
    let promoted_id = promoted["id"].as_u64().unwrap();
    assert_ne!(promoted_id, steer_id);

    parser.feed_line(&format!(
        r#"{{"id":{promoted_id},"result":{{"turn":{{"id":"tu-2","status":"inProgress"}}}}}}"#
    ));
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-2","content":[{"type":"text","text":"follow up"}]},"threadId":"th-1","turnId":"tu-2"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"got it"},"threadId":"th-1","turnId":"tu-2"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#,
    );
    assert!(parser.unconfirmed_steers().is_empty());
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    // Without live children, a rejected steer is not promoted and stays
    // unconfirmed for requeuing while answer_waiting stays true.
    let mut no_child = started_drive();
    assert!(no_child.steer_text("requeue me"));
    let frames = no_child.take_stdin();
    let id = serde_json::from_str::<serde_json::Value>(&frames[0]).unwrap()["id"]
        .as_u64()
        .unwrap();
    no_child.feed_line(&format!(
        r#"{{"id":{id},"error":{{"code":-32600,"message":"no active turn to steer"}}}}"#
    ));
    no_child.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    no_child.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(no_child.turn_over());
    assert!(no_child.answer_waiting());
    assert_eq!(no_child.unconfirmed_steers(), vec![0]);
    assert!(no_child.take_stdin().is_empty());
}

#[test]
fn unconfirmed_steer_at_turn_completed_keeps_answer_waiting() {
    // Without live children: a turn/steer racing turn/completed leaves the
    // turn completed with answer_waiting true and the steer unconfirmed.
    let mut parser = started_drive();
    assert!(parser.steer_text("racing steer"));
    parser.take_stdin();
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.turn_over());
    assert!(
        parser.answer_waiting(),
        "an unconfirmed turn/steer racing turn/completed must not clear answer_waiting"
    );
    assert_eq!(parser.unconfirmed_steers(), vec![0]);
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));

    // With a live child: an unconfirmed turn/steer in pending_injects during
    // idle background wait keeps answer_waiting true.
    let mut waiting = started_drive();
    waiting.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid0","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    waiting.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    assert!(waiting.steer_text("racing while child lives"));
    waiting.take_stdin();
    waiting.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"parent answer"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    waiting.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(!waiting.turn_over());
    assert!(waiting.background_wait());
    assert!(
        waiting.answer_waiting(),
        "parent answer is ready during child wait even with a racing turn/steer"
    );
    assert_eq!(waiting.unconfirmed_steers(), vec![0]);
}

#[test]
fn late_command_completion_from_earlier_turn_keeps_unseen_children() {
    let mut parser = started_drive();
    // tu-1 starts a yielded command and spawns two v2 children.
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"cmd-1","command":"sleep 5","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    for (id, thread, path) in [("s0", "ch-1", "/root/k1"), ("s1", "ch-2", "/root/k2")] {
        parser.feed_line(&format!(
            r#"{{"method":"item/started","params":{{"item":{{"type":"subAgentActivity","id":"{id}","kind":"started","agentThreadId":"{thread}","agentPath":"{path}","model":"gpt-6-luna"}},"threadId":"th-1","turnId":"tu-1"}}}}"#
        ));
        parser.feed_line(&format!(
            r#"{{"method":"turn/started","params":{{"threadId":"{thread}","turn":{{"id":"ct-{id}","status":"inProgress"}}}}}}"#
        ));
    }
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(parser.background_wait());

    // ch-1 finishes while parent is idle; operator steers into the wait (tu-2).
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-s0","status":"completed"}}}"#,
    );
    assert!(parser.steer_text("follow up"));
    let frames = parser.take_stdin();
    let steer_id = serde_json::from_str::<serde_json::Value>(&frames[0]).unwrap()["id"]
        .as_u64()
        .unwrap();
    parser.feed_line(&format!(
        r#"{{"id":{steer_id},"result":{{"turn":{{"id":"tu-2","status":"inProgress"}}}}}}"#
    ));
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-2","content":[{"type":"text","text":"follow up"}]},"threadId":"th-1","turnId":"tu-2"}}"#,
    );

    // While tu-2 answers with no tools of its own, ch-2 finishes and the
    // yielded command from tu-1 emits item/completed under turnId tu-1.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-2","turn":{"id":"ct-s1","status":"completed"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"cmd-1","command":"sleep 5","status":"completed","exitCode":0,"aggregatedOutput":""},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"answered steer"},"threadId":"th-1","turnId":"tu-2"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#,
    );

    assert!(
        !parser.turn_over(),
        "late command completion from tu-1 must not clear unseen v2 child results"
    );
    let frames = parser.take_stdin();
    assert_eq!(
        frames.len(),
        1,
        "tu-2 completion must send the empty nudge turn/start"
    );
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn resumed_turn_sub_agent_activity_interacted_preserves_v2_identity() {
    let mut parser = started_drive();
    // Resumed turn receives interacted without a prior started frame.
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"r3","kind":"interacted","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(
        parser.take_native_ops().is_empty(),
        "interacted does not open a live child node"
    );
    // A subsequent frame with null model keeps the recorded model.
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"subAgentActivity","id":"r3","kind":"interacted","agentThreadId":"ch-1","agentPath":"/root/kid","model":null},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(parser.take_native_ops().is_empty());

    // Child turn/started opens the v2 child non-steerable with preserved name and model.
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    let ops = parser.take_native_ops();
    assert!(
        matches!(
            ops.first(),
            Some(NativeOp::Open {
                key,
                name,
                model,
                turn_live: true,
                steerable: false,
                ..
            }) if key == "ch-1"
                && name.as_deref() == Some("kid")
                && model.as_deref() == Some("gpt-6-luna")
        ),
        "expected non-steerable v2 open with preserved metadata, got {ops:#?}"
    );
    assert!(
        !parser.steer_native_text("ch-1", "redirect"),
        "v2 child must refuse native steer"
    );
    assert!(
        parser.take_stdin().is_empty(),
        "refused v2 steer writes no stdin frame"
    );

    // Child completes while parent answers: parent completion triggers empty nudge turn/start.
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "unseen v2 child result requires an empty nudge turn"
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1, "expected one empty nudge turn/start");
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn resumed_collab_terminal_states_do_not_hold_background_wait() {
    for (tool, status, message, expect_completed) in [
        ("wait", "completed", Some("pong"), true),
        ("closeAgent", "shutdown", None, false),
    ] {
        let mut parser = started_drive();
        let msg_json = match message {
            Some(m) => json!(m),
            None => serde_json::Value::Null,
        };
        let frame = json!({
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "collabAgentToolCall",
                    "id": "call_r1",
                    "tool": tool,
                    "status": "completed",
                    "senderThreadId": "th-1",
                    "receiverThreadIds": ["ch-old"],
                    "prompt": null,
                    "model": null,
                    "reasoningEffort": null,
                    "agentsStates": {
                        "ch-old": {"status": status, "message": msg_json}
                    }
                },
                "threadId": "th-1",
                "turnId": "tu-1"
            }
        });
        parser.feed_line(&frame.to_string());
        let ops = parser.take_native_ops();
        let closed = ops.iter().find_map(|op| match op {
            NativeOp::Close { key, end } if key == "ch-old" => Some(end),
            _ => None,
        });
        if expect_completed {
            assert_eq!(
                closed,
                Some(&NativeEnd::Completed {
                    message: Some("pong".to_owned())
                }),
                "tool={tool} status={status}: {ops:#?}"
            );
        } else {
            assert_eq!(
                closed,
                Some(&NativeEnd::Failed {
                    cause: StopCause::Error,
                    message: status.to_owned()
                }),
                "tool={tool} status={status}: {ops:#?}"
            );
        }
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
        );
        assert!(
            !parser.background_wait(),
            "tool={tool} status={status}: terminal child must not hold background_wait"
        );
        assert!(
            parser.turn_over(),
            "tool={tool} status={status}: turn ends over on parent turn/completed"
        );
        assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
    }
}

#[test]
fn tracked_child_terminal_agents_states_closes_and_settles_idle_parent() {
    for (tool, status, raw_message, expected_end, cause) in [
        (
            "wait",
            "errored",
            Some(format!("unexpected status 500: <html>{BODY}</html>")),
            "errored: unexpected status 500",
            StopCause::Error,
        ),
        ("closeAgent", "shutdown", None, "shutdown", StopCause::Error),
        (
            "wait",
            "interrupted",
            None,
            "interrupted",
            StopCause::Interrupted,
        ),
    ] {
        let mut parser = started_drive();
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"collabAgentToolCall","id":"call_s1","tool":"spawnAgent","status":"completed","senderThreadId":"th-1","receiverThreadIds":["ch-1"],"prompt":"work","model":"gpt-5.6-luna","agentsStates":{"ch-1":{"status":"pendingInit","message":null}}},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
        );
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
        );
        parser.take_native_ops();
        assert!(parser.background_wait(), "status={status}");

        let msg_json = match &raw_message {
            Some(m) => json!(m),
            None => serde_json::Value::Null,
        };
        let frame = json!({
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "collabAgentToolCall",
                    "id": "call_s2",
                    "tool": tool,
                    "status": "completed",
                    "senderThreadId": "th-1",
                    "receiverThreadIds": ["ch-1"],
                    "prompt": null,
                    "model": null,
                    "reasoningEffort": null,
                    "agentsStates": {
                        "ch-1": {"status": status, "message": msg_json}
                    }
                },
                "threadId": "th-1",
                "turnId": "tu-1"
            }
        });
        parser.feed_line(&frame.to_string());
        if status == "interrupted" {
            parser.feed_line(
                r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"interrupted"}}}"#,
            );
        }
        let ops = parser.take_native_ops();
        assert_eq!(
            ops.iter()
                .filter(|op| matches!(op, NativeOp::Close { .. }))
                .count(),
            1
        );
        let closed = ops.iter().find_map(|op| match op {
            NativeOp::Close { key, end } if key == "ch-1" => Some(end),
            _ => None,
        });
        assert_eq!(
            closed,
            Some(&NativeEnd::Failed {
                cause,
                message: expected_end.to_owned()
            }),
            "status={status}: {ops:#?}"
        );
        assert!(
            !parser.background_wait(),
            "status={status}: closing last child leaves background_wait false"
        );
        assert!(
            parser.turn_over(),
            "status={status}: idle parent settles once last child closes"
        );
        assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
    }
}

#[test]
fn sub_agent_activity_terminal_kind_closes_open_v2_child_and_nudges() {
    for (kind, expected_end) in [
        (
            "completed",
            NativeEnd::Completed {
                message: Some("kid partial".to_owned()),
            },
        ),
        (
            "interrupted",
            NativeEnd::Failed {
                cause: StopCause::Interrupted,
                message: "interrupted".to_owned(),
            },
        ),
    ] {
        let mut parser = started_drive();
        parser.feed_line(
            r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
        );
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"mk-1","text":"kid partial"},"threadId":"ch-1","turnId":"ct-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#,
        );
        parser.feed_line(
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
        );
        parser.take_native_ops();
        assert!(parser.background_wait(), "kind={kind}");

        // subAgentActivity arrives without a preceding child turn/completed.
        parser.feed_line(&format!(
            r#"{{"method":"item/started","params":{{"item":{{"type":"subAgentActivity","id":"s-end","kind":"{kind}","agentThreadId":"ch-1","agentPath":"/root/kid","model":null}},"threadId":"th-1","turnId":"tu-1"}}}}"#
        ));
        let ops = parser.take_native_ops();
        let closed = ops.iter().find_map(|op| match op {
            NativeOp::Close { key, end } if key == "ch-1" => Some(end),
            _ => None,
        });
        assert_eq!(closed, Some(&expected_end), "kind={kind}: {ops:#?}");
        assert!(!parser.background_wait(), "kind={kind}");
        assert!(!parser.turn_over(), "kind={kind}: nudge turn starts");
        let frames = parser.take_stdin();
        assert_eq!(frames.len(), 1, "kind={kind}: one empty nudge turn/start");
        let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(nudge["method"], "turn/start");
        assert_eq!(nudge["params"]["input"], json!([]));

        // The matching item/completed does not duplicate the close or trigger a second nudge.
        parser.feed_line(&format!(
            r#"{{"method":"item/completed","params":{{"item":{{"type":"subAgentActivity","id":"s-end","kind":"{kind}","agentThreadId":"ch-1","agentPath":"/root/kid","model":null}},"threadId":"th-1","turnId":"tu-1"}}}}"#
        ));
        assert!(
            parser.take_native_ops().is_empty(),
            "kind={kind}: closed child is not closed twice"
        );
        assert!(
            parser.take_stdin().is_empty(),
            "kind={kind}: closed child does not send a second nudge"
        );
    }
}

#[test]
fn same_turn_yielded_command_completion_keeps_unseen_v2_children() {
    let mut parser = started_drive();
    // cmd-1 starts and yields in tu-1; v2 child ch-1 finishes while tu-1 answers.
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"cmd-1","command":"sleep 5","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#,
    );
    // Yielded command finishes on the same turnId without re-sampling the model.
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"cmd-1","command":"sleep 5","status":"completed","exitCode":0,"aggregatedOutput":""},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    // An item completion missing turnId also does not clear unseen child results.
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"fileChange","id":"fc-1","changes":[],"status":"completed"},"threadId":"th-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial"},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    parser.feed_line(
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#,
    );
    assert!(
        !parser.turn_over(),
        "yielded command completion must not clear unseen v2 child results"
    );
    let frames = parser.take_stdin();
    assert_eq!(frames.len(), 1, "expected one empty nudge turn/start");
    let nudge: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(nudge["method"], "turn/start");
    assert_eq!(nudge["params"]["input"], json!([]));
}

#[test]
fn empty_user_message_started_does_not_drop_completed_confirmation() {
    let mut parser = started_drive();
    assert!(parser.steer_text("check build"));
    parser.take_stdin();
    // An item/started userMessage with empty content must not block item/completed with the same id.
    parser.feed_line(
        r#"{"method":"item/started","params":{"item":{"type":"userMessage","id":"u-9","content":[]},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert_eq!(parser.unconfirmed_steers(), vec![0]);
    parser.feed_line(
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-9","content":[{"type":"text","text":"check build"}]},"threadId":"th-1","turnId":"tu-1"}}"#,
    );
    assert!(
        parser.unconfirmed_steers().is_empty(),
        "populated item/completed must confirm the steer"
    );
}
