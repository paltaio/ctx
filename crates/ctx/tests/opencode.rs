//! The opencode adapter seam: turn exec construction, the inline
//! `OPENCODE_CONFIG_CONTENT` config, the session-owned prologue file,
//! the env-kind auth surface, and stream normalization over captured
//! CLI streams.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use ctx::config::EngineSettingsConfig;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, ExecSpec, ForkPrefix, LoginCtx, LoginInputs,
    LoginSink, NativeEnd, NativeOp, ProfileAuth, SteerAdvert, StopCause, TurnCarry, TurnEnd,
    TurnOutcome, TurnParser, TurnSpec, TurnUsage,
};
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::wire::{CarryDelivery, Event};
use ctx_adapters::antigravity::AntigravityAcpParser;
use ctx_adapters::grok::GrokAcpParser;
use ctx_adapters::opencode::{OpencodeAcpParser, OpencodeEngine, OpencodeParser, OpencodeSettings};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;
use common_turn::{TurnExec, sandbox_exec};

const MODEL: &str = "openrouter/openai/gpt-4.1-nano";

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec(MODEL, engine_session)
}

fn parse_fixture(name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(Box::new(OpencodeParser::default()), "opencode", name)
}

/// Feeds a captured stream through a fresh parser and returns its
/// occupancy snapshot, read before `finish` consumes the parser.
fn fixture_occupancy(name: &str) -> Option<u64> {
    let mut parser = OpencodeParser::default();
    for line in std::fs::read_to_string(common_turn::fixture_path("opencode", name))
        .unwrap()
        .lines()
    {
        let _ = parser.feed_line(line);
    }
    parser.occupancy()
}

/// The exec env's inline config, parsed.
fn config_of(env: &[(String, String)]) -> Value {
    let (_, content) = env
        .iter()
        .find(|(key, _)| key == "OPENCODE_CONFIG_CONTENT")
        .expect("every exec carries the inline config");
    serde_json::from_str(content).expect("the inline config is json")
}

/// The default `tools` deny map rendered on `opencode run`.
fn default_run_tools() -> Value {
    serde_json::json!({
        "execute": false,
        "websearch": false,
        "automation*": false,
        "opencode*": false,
        "generate*": false,
        "classify": false,
        "machine*": false,
        "question": false,
    })
}

/// The default `plugins` array rendered on `opencode run`.
fn default_run_plugins() -> Value {
    serde_json::json!([
        {
            "package": "/ctx/engine/opencode/ctx-turn",
            "options": {
                "hold": false,
                "backgroundTimeoutMs": 600_000,
            }
        }
    ])
}

/// The base inline config rendered on `opencode run` with empty settings.
fn default_run_config() -> Value {
    serde_json::json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": MODEL,
        "plugins": default_run_plugins(),
        "tools": default_run_tools(),
    })
}

/// The full `[engines.opencode.settings]` surface, every key set.
fn full_settings() -> EngineSettingsConfig {
    EngineSettingsConfig {
        deny: Some(vec!["webfetch".to_owned(), "todowrite".to_owned()]),
        disable_bundled_skills: true,
        disable_workflows: true,
        compaction_auto: Some(false),
        compaction_preserve_recent_tokens: Some(1000),
        compaction_reserved: Some(2000),
        subagent_depth: Some(2),
        tool_output_max_lines: Some(200),
        tool_output_max_bytes: Some(65_536),
        shell: Some("/bin/dash".to_owned()),
        snapshot: Some(false),
        thinking: Some(false),
        ..EngineSettingsConfig::default()
    }
}

#[test]
fn a_foreign_engine_settings_key_is_refused() {
    // Each claude/codex-owned key, set alone.
    for line in [
        "disable_remote_control = true",
        "disable_claude_ai_connectors = true",
        "disable_artifact = true",
        "output_style = \"Concise\"",
        "web_search = \"live\"",
        "model_reasoning_summary = \"none\"",
        "update_plan_enabled = false",
        "background_terminal_max_timeout = 60000",
        "agents_enabled = false",
        "default_subagent_model = \"gpt-5.6-luna\"",
        "default_subagent_reasoning_effort = \"low\"",
        "max_concurrent_threads_per_session = 4",
    ] {
        let config: EngineSettingsConfig = toml::from_str(line).unwrap();
        let key = line.split(' ').next().unwrap();
        let err = OpencodeSettings::from_config(&config).unwrap_err();
        assert!(
            err.contains("not an opencode settings key") && err.contains(key),
            "the foreign key is named: {err}"
        );
    }
}

#[test]
fn settings_validation_rejects_wildcards_zeroes_and_empty_values() {
    let deny = |entries: &[&str]| EngineSettingsConfig {
        deny: Some(entries.iter().map(|e| (*e).to_owned()).collect()),
        ..EngineSettingsConfig::default()
    };
    for entry in ["*", "web*", "*fetch"] {
        let err = OpencodeSettings::from_config(&deny(&[entry])).unwrap_err();
        assert!(
            err.contains("wildcard") && err.contains(entry),
            "{entry:?} rejects as a wildcard: {err}"
        );
    }
    for entry in ["", "web fetch", "1tool", "bash(rm)"] {
        let err = OpencodeSettings::from_config(&deny(&[entry])).unwrap_err();
        assert!(
            err.contains("not a bare tool name") && err.contains(&format!("{entry:?}")),
            "{entry:?} rejects naming the entry: {err}"
        );
    }
    for key in ["tool_output_max_lines", "tool_output_max_bytes"] {
        let config: EngineSettingsConfig = toml::from_str(&format!("{key} = 0")).unwrap();
        let err = OpencodeSettings::from_config(&config).unwrap_err();
        assert!(
            err.contains(key) && err.contains("greater than zero"),
            "a zero {key} is refused at config load: {err}"
        );
    }
    let empty_shell = EngineSettingsConfig {
        shell: Some(String::new()),
        ..EngineSettingsConfig::default()
    };
    let err = OpencodeSettings::from_config(&empty_shell).unwrap_err();
    assert!(err.contains("shell") && err.contains("non-empty"), "{err}");
}

#[test]
fn the_full_settings_surface_is_accepted() {
    assert!(OpencodeSettings::from_config(&full_settings()).is_ok());
    assert_eq!(
        OpencodeSettings::from_config(&EngineSettingsConfig::default()),
        Ok(OpencodeSettings::default())
    );
}

#[test]
fn removed_compaction_keys_are_rejected_as_unknown() {
    for line in ["compaction_prune = true", "compaction_tail_turns = 3"] {
        let err = toml::from_str::<EngineSettingsConfig>(line).unwrap_err();
        assert!(
            err.to_string().contains("unknown field"),
            "{line} must be rejected: {err}"
        );
    }
}

#[test]
fn min_version_matches_the_pin() {
    assert_eq!(OpencodeEngine::new().min_version(), Some("2.6.7"));
}

#[test]
fn the_guard_is_declared_verified_and_the_ask_mode_is_not() {
    let engine = OpencodeEngine::new();
    assert!(engine.guard_verified());
    assert!(!engine.ask_verified());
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
        "--standalone",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
        "--thinking",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin.as_deref(), Some("do the thing"));

    let config = default_run_config();
    assert_eq!(config_of(&env), config);
    assert!(
        config.get("permission").is_none(),
        "permission must never be rendered"
    );
    let keys: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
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
        ]
    );
}

#[test]
fn a_resume_turn_wraps_lookup_and_passes_ids_positionally() {
    let stored = "ses_8f2c1b8e6d0f4a4e";
    let argv = sandbox_exec(OpencodeEngine::new().turn_command(&spec(Some(stored)))).argv;

    assert_eq!(argv[0], "sh");
    assert_eq!(argv[1], "-c");
    assert!(
        argv[2].contains("api session.get")
            && argv[2].contains("SessionNotFoundError")
            && argv[2].contains("CTX_OPENCODE_SESSION_NOT_FOUND")
            && argv[2].contains("CTX_OPENCODE_LOOKUP_FAILED")
            && argv[2].contains("exec \"$bin\" \"$@\""),
        "unexpected lookup wrapper script: {}",
        argv[2]
    );
    assert!(
        !argv[2].contains(stored) && !argv[2].contains(MODEL),
        "ids and model slugs must never be interpolated into script text: {}",
        argv[2]
    );
    let expected_tail = [
        "_",
        "/ctx/engine-bin/opencode/opencode",
        stored,
        "run",
        "--standalone",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
        "--thinking",
        "--session",
        stored,
    ];
    assert_eq!(&argv[3..], &expected_tail.map(str::to_owned));
}

#[test]
fn effort_appends_to_model_slug_without_variant_flag() {
    let engine = OpencodeEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(!argv.iter().any(|a| a == "--variant"));

    let fresh = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(None)
    };
    let TurnExec { argv, env, .. } = sandbox_exec(engine.turn_command(&fresh));
    let expected = [
        "/ctx/engine-bin/opencode/opencode",
        "run",
        "--standalone",
        "--format",
        "json",
        "--auto",
        "-m",
        "openrouter/openai/gpt-4.1-nano#high",
        "--thinking",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
    assert_eq!(
        config_of(&env)["small_model"],
        MODEL,
        "small_model keeps the bare model slug without #effort"
    );

    let resumed = TurnSpec {
        effort: Some("high".to_owned()),
        ..spec(Some("ses_1"))
    };
    let argv = sandbox_exec(engine.turn_command(&resumed)).argv;
    assert!(!argv.iter().any(|a| a == "--variant"));
    assert_eq!(
        &argv[3..],
        &[
            "_",
            "/ctx/engine-bin/opencode/opencode",
            "ses_1",
            "run",
            "--standalone",
            "--format",
            "json",
            "--auto",
            "-m",
            "openrouter/openai/gpt-4.1-nano#high",
            "--thinking",
            "--session",
            "ses_1",
        ]
        .map(str::to_owned)
    );
}

#[test]
fn thinking_rides_every_exec_unless_settings_turn_it_off() {
    for config in [
        EngineSettingsConfig::default(),
        EngineSettingsConfig {
            thinking: Some(true),
            ..EngineSettingsConfig::default()
        },
    ] {
        let engine =
            OpencodeEngine::new().with_settings(OpencodeSettings::from_config(&config).unwrap());
        let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
        assert!(
            argv.iter().any(|a| a == "--thinking"),
            "--thinking is on by default and when set true: {argv:?}"
        );
    }

    let off = EngineSettingsConfig {
        thinking: Some(false),
        ..EngineSettingsConfig::default()
    };
    let engine = OpencodeEngine::new().with_settings(OpencodeSettings::from_config(&off).unwrap());
    let TurnExec { argv, env, .. } = sandbox_exec(engine.turn_command(&spec(None)));
    let expected = [
        "/ctx/engine-bin/opencode/opencode",
        "run",
        "--standalone",
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
    assert_eq!(
        config_of(&env),
        default_run_config(),
        "thinking is an argv switch, never a config key"
    );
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
    assert!(engine.extra_in_prompt());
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
    assert_eq!(object.len(), 6, "six contract keys with prologue: {config}");
    assert_eq!(config["share"], "disabled");
    assert_eq!(config["autoupdate"], false);
    assert_eq!(config["small_model"], MODEL);
    assert_eq!(config["plugins"], default_run_plugins());
    assert_eq!(config["tools"], default_run_tools());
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
    assert_eq!(object.len(), 5, "no instructions key: {config}");
    assert!(object.get("instructions").is_none());
}

#[test]
fn the_settings_surface_renders_into_the_inline_config() {
    let engine = OpencodeEngine::new()
        .with_settings(OpencodeSettings::from_config(&full_settings()).unwrap());
    let config = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    assert!(config.get("permission").is_none());
    assert!(config.get("subagent_depth").is_none());
    assert_eq!(
        config,
        serde_json::json!({
            "share": "disabled",
            "autoupdate": false,
            "small_model": MODEL,
            "plugins": default_run_plugins(),
            "tools": {
                "execute": false,
                "websearch": false,
                "automation*": false,
                "opencode*": false,
                "generate*": false,
                "classify": false,
                "machine*": false,
                "question": false,
                "skill": false,
                "task": false,
                "todowrite": false,
                "webfetch": false,
            },
            "compaction": {
                "auto": false,
                "preserve_recent_tokens": 1000,
                "reserved": 2000,
            },
            "experimental": {"subagent_depth": 2},
            "tool_output": {"max_bytes": 65536, "max_lines": 200},
            "shell": "/bin/dash",
            "snapshot": false,
        })
    );
}

#[test]
fn an_empty_settings_table_leaves_the_inline_config_at_defaults() {
    let engine = OpencodeEngine::new().with_settings(OpencodeSettings::default());
    let config = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    assert_eq!(config, default_run_config());
}

#[test]
fn deny_and_the_switches_merge_into_one_tools_map() {
    let config = EngineSettingsConfig {
        deny: Some(vec![
            "task".to_owned(),
            "grep".to_owned(),
            "grep".to_owned(),
        ]),
        disable_workflows: true,
        ..EngineSettingsConfig::default()
    };
    let engine =
        OpencodeEngine::new().with_settings(OpencodeSettings::from_config(&config).unwrap());
    let rendered = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    let mut expected_tools = default_run_tools();
    expected_tools["grep"] = serde_json::json!(false);
    expected_tools["task"] = serde_json::json!(false);
    assert_eq!(
        rendered["tools"], expected_tools,
        "operator denies merge into the always-denied tools map"
    );
    assert_eq!(
        rendered.as_object().unwrap().len(),
        5,
        "five base keys with merged tools: {rendered}"
    );
}

#[test]
fn partial_compaction_and_tool_output_objects_carry_only_set_fields() {
    let config = EngineSettingsConfig {
        compaction_auto: Some(false),
        tool_output_max_lines: Some(10),
        ..EngineSettingsConfig::default()
    };
    let engine =
        OpencodeEngine::new().with_settings(OpencodeSettings::from_config(&config).unwrap());
    let rendered = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    assert_eq!(rendered["compaction"], serde_json::json!({"auto": false}));
    assert_eq!(
        rendered["tool_output"],
        serde_json::json!({"max_lines": 10})
    );
    assert_eq!(
        rendered.as_object().unwrap().len(),
        7,
        "no unset nested field is rendered: {rendered}"
    );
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
        "OPENCODE_PASSWORD",
        "OPENCODE_SERVER_PASSWORD",
        "OPENCODE_FLAGS",
        "OPENCODE_MODELS_URL",
        "OPENCODE_MODELS_PATH",
        "OPENCODE_CLI_CONFIG_CONTENT",
        "OPENCODE_TEST_HOME",
    ]
    .map(str::to_owned)
    .to_vec();
    expected.sort();
    assert_eq!(reserved, expected);
    for key in ["OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"] {
        assert!(
            !reserved.iter().any(|reserved| reserved == key),
            "{key}: what env-kind profiles exist to set must stay unreserved"
        );
    }

    assert_eq!(engine.required_auth_keys(), ["OPENROUTER_API_KEY"]);
    assert_eq!(engine.base_url_keys(), ["OPENROUTER_BASE_URL"]);
    assert_eq!(engine.provider_domains(), ["openrouter.ai"]);
}

/// The CLI reads no base URL from its env, so the config names it.
#[test]
fn a_base_url_reaches_the_config_of_both_drives() {
    let engine = OpencodeEngine::new();
    let url = "https://proxy.example/openrouter/v1";
    for base in [spec(None), watched_spec(None), watched_spec(Some("ses_1"))] {
        let plain = config_of(&sandbox_exec(engine.turn_command(&base)).env);
        assert!(plain.get("provider").is_none(), "{plain}");
        let routed = TurnSpec {
            base_url: Some(url.to_owned()),
            ..base
        };
        let mut config = config_of(&sandbox_exec(engine.turn_command(&routed)).env);
        let provider = config.as_object_mut().unwrap().remove("provider");
        let expected = json!({"openrouter": {"options": {"baseURL": url}}});
        assert_eq!(provider, Some(expected));
        assert_eq!(config, plain, "nothing else changes");
    }
}

/// The CLI expands `{env:NAME}` and `{file:path}` in the config text before
/// it parses it, so the value of a variable could close the string.
#[test]
fn a_base_url_brings_no_expansion_into_the_config() {
    let engine = OpencodeEngine::new();
    let url = "https://proxy.example/{env:FOO}?q={file:/etc/passwd}#{env:BAR}";
    for base in [spec(None), watched_spec(None)] {
        let routed = TurnSpec {
            base_url: Some(url.to_owned()),
            ..base
        };
        let env = sandbox_exec(engine.turn_command(&routed)).env;
        let (_, content) = env
            .iter()
            .find(|(key, _)| key == "OPENCODE_CONFIG_CONTENT")
            .unwrap();
        assert!(!content.contains("{env:"), "{content}");
        assert!(!content.contains("{file:"), "{content}");
        assert_eq!(
            config_of(&env)["provider"]["openrouter"]["options"]["baseURL"],
            "https://proxy.example/%7Benv:FOO%7D?q=%7Bfile:/etc/passwd%7D#%7Benv:BAR%7D"
        );
    }
}

#[test]
fn profiles_are_env_kind_by_declaration() {
    assert_eq!(
        OpencodeEngine::new().supported_profile_kinds(),
        [ProfileKind::Env]
    );
}

#[test]
fn session_files_materialize_the_turn_plugin_and_optional_prologue() {
    let engine = OpencodeEngine::new();
    let files = engine.session_files(
        Some("harness instructions\nwith lines"),
        None,
        &ProfileAuth::default(),
    );
    let [pkg, index, prologue] = files.as_slice() else {
        panic!("expected plugin files plus prologue, got {files:?}");
    };
    assert_eq!(pkg.name, "ctx-turn/package.json");
    assert_eq!(
        serde_json::from_str::<Value>(&pkg.content).unwrap(),
        serde_json::json!({"private": true, "type": "module"})
    );
    assert_eq!(index.name, "ctx-turn/index.js");
    assert!(index.content.contains("opencode_worktree_remove"));
    assert!(index.content.contains("backgroundTimeoutMs"));
    assert!(
        index
            .content
            .contains("for (const s of sessions.values()) dropped += s.dropped.size")
    );
    assert!(index.content.contains("state.done"));
    assert_eq!(prologue.name, "prologue.md");
    assert_eq!(prologue.content, "harness instructions\nwith lines");

    let without_prologue = engine.session_files(None, None, &ProfileAuth::default());
    let names: Vec<&str> = without_prologue.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["ctx-turn/package.json", "ctx-turn/index.js"]);

    let kit = ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest::default(),
    };
    let auth = ProfileAuth {
        kind: ProfileKind::Env,
        env: BTreeMap::from([("OPENROUTER_API_KEY".to_owned(), "sk-or-value".to_owned())]),
    };
    let files = engine.session_files(Some("p"), Some(&kit), &auth);
    assert_eq!(files.len(), 3);
    assert_eq!(files[2].name, "prologue.md");
}

#[test]
fn window_and_cap_surfaces_attest_runtime_window() {
    let engine = OpencodeEngine::new();
    assert!(engine.runtime_window());
    assert_eq!(engine.context_window(MODEL), None);
    assert_eq!(engine.input_cap(), None);
    assert_eq!(engine.shell_ceiling_s(120), None);
}

#[test]
fn the_adapter_declares_cost_reporting() {
    assert!(OpencodeEngine::new().reports_cost());
}

#[test]
fn the_advert_exposes_injected_steer_on_watched_acp_turns_only() {
    let engine = OpencodeEngine::new();
    let expected = SteerAdvert {
        main: Some(ctx::engine::SteerClass::Injected),
        native: None,
    };
    assert_eq!(engine.steer_advert(), expected);
    assert_eq!(engine.turn_steer(&spec(None)), SteerAdvert::default());
    let watched = TurnSpec {
        watched: true,
        ..spec(None)
    };
    assert_eq!(engine.turn_steer(&watched), expected);
    let slash = TurnSpec {
        watched: true,
        prompt: "  /compact".to_owned(),
        ..spec(None)
    };
    assert_eq!(engine.turn_steer(&slash), SteerAdvert::default());
    let oversized = TurnSpec {
        watched: true,
        prompt: "a".repeat(4 * 1024 * 1024 + 1),
        ..spec(None)
    };
    assert_eq!(engine.turn_steer(&oversized), SteerAdvert::default());
}

#[test]
fn the_adapter_declares_no_tool_surface() {
    assert!(OpencodeEngine::new().tool_surface().is_none());
}

#[test]
fn kit_skills_have_no_native_dir() {
    assert_eq!(OpencodeEngine::new().kit_skills_dir("tools"), None);
}

#[test]
fn native_forks_are_unsupported() {
    let engine = OpencodeEngine::new();
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(engine.fork_transcript(dir.path(), "ses_abc"), None);
    let prefix = ForkPrefix {
        native_id: "ses_abc".to_owned(),
        path: Path::new("ses_abc.json").to_path_buf(),
        bytes: b"{}\n".to_vec(),
    };
    let Err(EngineError::Unsupported { op }) = engine.plant_fork(&prefix, dir.path()) else {
        panic!("expected unsupported fork planting");
    };
    assert_eq!(op, "fork planting");
}

#[test]
fn a_basic_turn_normalizes_to_final_text_and_usage() {
    let (events, outcome) = parse_fixture("basic-turn.jsonl");

    let [Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(text.text.starts_with("Hello-ctx!"), "{}", text.text);
    assert_eq!(text.r#final, Some(true), "text arrives whole, never delta");

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ses_050eb79cfffe9sSVqQHulmIq78")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some(text.text.as_str()));
    assert!(!outcome.lost_session);
    // input 754 + cache.read 5888 + cache.write 0; output 38.
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (6642, 38));
    assert!((usage.cost_usd.unwrap() - 0.000_237_8).abs() < 1e-9);
}

#[test]
fn a_bash_turn_sums_usage_element_wise_across_steps() {
    let (events, outcome) = parse_fixture("bash-turn.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(text),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.call_id, "call_U15hE6hECdsGjnmP0G3nZSXi");
    assert_eq!(started.args["command"], "echo fixture-ok");
    assert_eq!(finished.call_id, started.call_id);
    assert!(finished.ok);
    let result = finished.result.as_ref().unwrap();
    assert_eq!(result["output"], "fixture-ok\n");
    assert_eq!(result["metadata"]["exit"], 0);
    assert_eq!(
        result["exit_code"], 0,
        "the bash exit status maps beside it"
    );
    assert!(text.text.contains("fixture-ok"));

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    // The two steps sum element-wise: input 114+153, output 31+17,
    // cache.read 6528 charged per request and never deduplicated, cost
    // 0.000187+0.0001853. The wire fold counts cache input-side:
    // 267 + 13056 + 0.
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (13_323, 48));
    assert!((usage.cost_usd.unwrap() - 0.000_372_3).abs() < 1e-9);
}

#[test]
fn the_cached_input_sums_the_cache_reads_of_the_steps() {
    for (name, expected) in [
        ("basic-turn.jsonl", (6642, Some(5888))),
        // 6528 on each of the two steps.
        ("bash-turn.jsonl", (13_323, Some(13_056))),
        ("reasoning-turn.jsonl", (6314, Some(0))),
    ] {
        let usage = parse_fixture(name).1.usage.unwrap();
        assert_eq!(
            (usage.input_tokens, usage.cached_input_tokens),
            expected,
            "{name}"
        );
    }

    let bare = r#"{"type":"step_finish","sessionID":"ses_own","part":{"type":"step-finish","reason":"stop","sessionID":"ses_own","tokens":{"input":10,"output":5},"cost":0.5}}"#;
    let cached = r#"{"type":"step_finish","sessionID":"ses_own","part":{"type":"step-finish","reason":"stop","sessionID":"ses_own","tokens":{"input":10,"output":5,"cache":{"write":2,"read":15}},"cost":0.5}}"#;
    for (steps, expected) in [
        (vec![bare], (10, None)),
        (vec![bare, cached, bare], (47, Some(15))),
    ] {
        let mut parser = OpencodeParser::default();
        for step in steps {
            assert!(parser.feed_line(step).is_empty());
        }
        let usage = Box::new(parser).finish().usage.unwrap();
        assert_eq!((usage.input_tokens, usage.cached_input_tokens), expected);
    }
}

#[test]
fn a_nonzero_bash_exit_finishes_the_call_not_ok() {
    let mut parser = OpencodeParser::default();
    let line = r#"{"type":"tool_use","timestamp":1,"sessionID":"ses_own","part":{"type":"tool","tool":"bash","callID":"call_exit1","state":{"status":"completed","input":{"command":"false"},"output":"","metadata":{"output":"","exit":1,"truncated":false}},"sessionID":"ses_own"}}"#;
    let events = parser.feed_line(line);
    let [Event::ToolStarted(_), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert!(!finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["exit_code"], 1);
}

#[test]
fn a_file_write_carries_the_lock_observer_path() {
    let (events, outcome) = parse_fixture("file-write-turn.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(_),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "write");
    assert_eq!(started.args["file_path"], "/home/agent/work/probe.txt");
    assert_eq!(started.args["content"], "hello-ctx");
    assert!(
        started.args.get("filePath").is_none(),
        "the native spelling is renamed, not duplicated"
    );
    assert!(finished.ok);
    assert_eq!(
        finished.result.as_ref().unwrap()["output"],
        "Wrote file successfully."
    );
    assert!(
        finished.result.as_ref().unwrap().get("exit_code").is_none(),
        "only bash maps an exit code"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_file_edit_carries_the_lock_observer_path() {
    let (events, outcome) = parse_fixture("file-edit-turn.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(_),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "edit");
    assert_eq!(started.args["file_path"], "/home/agent/work/probe.txt");
    assert_eq!(started.args["oldString"], "hello-ctx");
    assert_eq!(started.args["newString"], "hello-edited");
    assert!(finished.ok);
    let metadata = &finished.result.as_ref().unwrap()["metadata"];
    assert_eq!(metadata["filediff"]["additions"], 1);
    assert_eq!(metadata["filediff"]["deletions"], 1);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_step_can_carry_multiple_tool_calls() {
    let (events, outcome) = parse_fixture("multi-tool-turn.jsonl");

    let [
        Event::ToolStarted(write),
        Event::ToolFinished(write_done),
        Event::ToolStarted(bash),
        Event::ToolFinished(bash_done),
        Event::AgentText(_),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(write.tool, "write");
    assert_eq!(write.args["file_path"], "/home/agent/work/multi.txt");
    assert!(write_done.ok);
    assert_eq!(bash.tool, "bash");
    assert_eq!(bash.args["command"], "cat multi.txt");
    assert!(bash_done.ok);
    assert_ne!(write.call_id, bash.call_id);

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    // input 771+207, output 74+39, cache.read 5888+6528; the fold is
    // 978 + 12416 input-side.
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (13_394, 113));
    assert!((usage.cost_usd.unwrap() - 0.000_453_4).abs() < 1e-9);
}

#[test]
fn resume_turns_reharvest_the_same_session_id() {
    const SESSION: &str = "ses_050ea1742ffercL675pABuJ1Oh";
    for name in [
        "resume-turn-1.jsonl",
        "resume-turn-2.jsonl",
        "resume-turn-3-new-container.jsonl",
    ] {
        let (events, outcome) = parse_fixture(name);
        assert_eq!(outcome.engine_session.as_deref(), Some(SESSION), "{name}");
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{name}");
        assert!(
            matches!(events.as_slice(), [Event::AgentText(_)]),
            "{name}: a resumed stream re-announces nothing: {events:?}"
        );
    }
    let (_, outcome) = parse_fixture("resume-turn-3-new-container.jsonl");
    assert_eq!(outcome.final_text.as_deref(), Some("kumquat"));
}

#[test]
fn a_bad_model_or_variant_fails_the_turn() {
    let (events, outcome) = parse_fixture("error-bad-model.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "opencode turn failed: provider.no-route: Variant unavailable for openrouter/openai/gpt-4.1-nano: nope"
    );

    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ses_050e99357ffeafVDxG7BjzdEWt"),
        "even a sole error line hands back the session id"
    );
    assert_eq!(outcome.usage, None, "no step_finish means no usage");
    assert!(!outcome.lost_session);
}

#[test]
fn a_bad_key_fails_the_turn_without_the_response_body() {
    let (events, outcome) = parse_fixture("error-bad-key.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "opencode turn failed: provider.auth: User not found. (status 401)"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.rate_limit, None, "only status 429 is a rate limit");
}

#[test]
fn a_429_error_flags_the_rate_limit_with_reset_and_still_fails_the_turn() {
    let (events, outcome) = parse_fixture("error-rate-limit-synthetic.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "opencode turn failed: provider.rate-limit: Rate limit exceeded (status 429)"
    );

    assert_eq!(
        outcome.end,
        Some(TurnEnd::Failed),
        "the signal never reclassifies the turn"
    );
    let signal = outcome.rate_limit.expect("status 429 is the signal");
    assert!(
        signal.reset_unix.is_some(),
        "retryAfterMs sets reset_unix on the rate-limit signal"
    );
    assert!(signal.detail.contains("status 429"), "{}", signal.detail);
    assert_eq!(outcome.overload, None, "a 429 is never an overload");
    assert!(!outcome.lost_session);
}

#[test]
fn an_overloaded_or_at_capacity_error_flags_the_overload() {
    for (name, detail) in [
        (
            "error-overloaded-synthetic.jsonl",
            "opencode turn failed: provider.internal: Overloaded (status 529)",
        ),
        (
            "v2-error-503.jsonl",
            "opencode turn failed: provider.internal: Service unavailable (status 503)",
        ),
        (
            "error-at-capacity-synthetic.jsonl",
            "opencode turn failed: provider.internal: Provider is currently at capacity. \
             Please try again later.",
        ),
    ] {
        let (_, outcome) = parse_fixture(name);
        assert_eq!(outcome.end, Some(TurnEnd::Failed), "{name}");
        assert_eq!(outcome.rate_limit, None, "{name}");
        let signal = outcome
            .overload
            .expect("the capacity failure is the signal");
        assert_eq!(signal.detail, detail, "{name}");
    }
}

#[test]
fn a_transport_or_quota_error_is_neither_rate_limit_nor_overload() {
    for (name, expected) in [
        (
            "v2-error-402.jsonl",
            "opencode turn failed: provider.quota: Insufficient credits (status 402)",
        ),
        (
            "v2-error-transport.jsonl",
            "opencode turn failed: provider.transport: ECONNREFUSED: Unable to connect. \
             Is the computer able to access the url?",
        ),
    ] {
        let (events, outcome) = parse_fixture(name);
        assert_eq!(outcome.end, Some(TurnEnd::Failed), "{name}");
        assert_eq!(outcome.rate_limit, None, "{name}");
        assert_eq!(outcome.overload, None, "{name}");
        let errors: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::Log(l) if l.level == "error" => Some(l.message.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(errors, [expected], "{name}");
    }
}

#[test]
fn a_500_error_is_not_a_rate_limit_or_overload() {
    let mut parser = OpencodeParser::default();
    let line = r#"{"type":"error","timestamp":1,"sessionID":"ses_1","error":{"type":"provider.internal","message":"Internal server error","status":500}}"#;
    let _ = parser.feed_line(line);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);
}

#[test]
fn a_failed_resume_flags_lost_session_from_the_lookup_marker_alone() {
    let stderr =
        std::fs::read_to_string(common_turn::fixture_path("opencode", "lost-session.stderr"))
            .unwrap();
    let mut parser = OpencodeParser::default();
    let mut events = Vec::new();
    for line in stderr.lines() {
        events.extend(parser.feed_stderr_line(line));
    }
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "opencode stderr: session not found");

    let outcome = Box::new(parser).finish();
    assert!(outcome.lost_session);
    assert!(outcome.input_undelivered);
    assert_eq!(outcome.engine_session, None);
    assert_eq!(outcome.end, None);

    // Any other lookup failure sets input_undelivered without lost_session.
    let mut parser = OpencodeParser::default();
    let _ = parser.feed_stderr_line("CTX_OPENCODE_LOOKUP_FAILED");
    let _ = parser.feed_stderr_line("Error: database disk image is malformed");
    let outcome = Box::new(parser).finish();
    assert!(!outcome.lost_session);
    assert!(outcome.input_undelivered);
}

#[test]
fn the_not_found_marker_never_counts_once_owned_output_exists() {
    let owned = r#"{"type":"step_start","timestamp":1,"sessionID":"ses_1","part":{"type":"step-start","sessionID":"ses_1"}}"#;
    let stderr = "CTX_OPENCODE_SESSION_NOT_FOUND";

    let mut parser = OpencodeParser::default();
    let _ = parser.feed_line(owned);
    let _ = parser.feed_stderr_line(stderr);
    let outcome = Box::new(parser).finish();
    assert!(!outcome.lost_session);
    assert!(!outcome.input_undelivered);

    let mut parser = OpencodeParser::default();
    let _ = parser.feed_stderr_line(stderr);
    let _ = parser.feed_line(owned);
    let outcome = Box::new(parser).finish();
    assert!(!outcome.lost_session);
    assert!(!outcome.input_undelivered);
}

#[test]
fn v2_shell_file_and_subagent_parts_normalize_with_summed_occupancy() {
    let (events, outcome) = parse_fixture("v2-shell-turn.jsonl");
    let [
        Event::AgentText(_),
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(final_text),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert_eq!(started.call_id, "call_1");
    assert!(finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["exit_code"], 0);
    assert_eq!(final_text.text, "done after tool");
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    // Latest step without tokens.total: 3435 + 5 + 0 + 10 + 0 = 3450.
    assert_eq!(fixture_occupancy("v2-shell-turn.jsonl"), Some(3450));

    let (events, _) = parse_fixture("v2-shell-exit3.jsonl");
    let [Event::ToolStarted(started), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert!(!finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["exit_code"], 3);

    let (events, _) = parse_fixture("v2-file-tools-turn.jsonl");
    let started_tools: Vec<(&str, &str)> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(s) => {
                Some((s.tool.as_str(), s.args["file_path"].as_str().unwrap_or("")))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        started_tools,
        [
            ("read", "/workspace/a.txt"),
            ("write", "/workspace/b.txt"),
            ("edit", "/workspace/b.txt"),
        ]
    );

    let (events, outcome) = parse_fixture("v2-subagent-turn.jsonl");
    assert!(events.iter().any(
        |e| matches!(e, Event::ToolStarted(s) if s.tool == "task" && s.call_id == "call_sub1")
    ));
    assert!(
        events.iter().any(
            |e| matches!(e, Event::Log(l) if l.level == "info" && l.message.contains("1 job"))
        )
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("child finished"));
}

#[test]
fn v2_retry_recovered_and_pre_session_error_parse_cleanly() {
    let (events, outcome) = parse_fixture("v2-retry-recovered.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("recovered"));
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);
    let warnings: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) if l.level == "warn" => Some(l.message.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        warnings,
        ["opencode retry: provider.rate-limit (attempt 2, next 1798167446549, status 429)"]
    );
    assert!(
        !warnings[0].contains("secret body"),
        "retry log must never expose response body"
    );
    assert_eq!(
        fixture_occupancy("v2-retry-recovered.jsonl"),
        Some(3448),
        "late error step_finish must not overwrite the stop step occupancy"
    );
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (6885, 10));
    assert_eq!(usage.cached_input_tokens, Some(20));
    assert!((usage.cost_usd.unwrap() - 0.000_2).abs() < 1e-9);

    let (events, outcome) = parse_fixture("v2-retry-exhausted-429.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.rate_limit.is_some());
    assert!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Log(l) if l.level == "warn"))
            .count()
            == 2
    );

    let (events, outcome) = parse_fixture("v2-error-pre-session.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.engine_session, None);
    assert!(outcome.input_undelivered);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected pre-session error events: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert!(log.message.contains("Expected a string starting with"));
}

/// Record orders and timestamps of four captured 2.6.7 runs that moved one
/// shell to the background. The wait record is always newer than the answer
/// and older than the wake, wherever it is printed.
#[test]
fn waiting_shells_follow_timestamps_in_every_captured_order() {
    let record = |kind: &str, at: Option<u64>| {
        let mut record = match kind {
            "wait" => json!({"type": "background_wait", "jobs": [{"id": "sh_1", "kind": "shell"}]}),
            "start" => json!({"type": "step_start", "part": {"type": "step-start"}}),
            "text" => json!({"type": "text", "part": {"type": "text", "text": "ok"}}),
            reason => json!({"type": "step_finish", "part": {"reason": reason}}),
        };
        record["sessionID"] = json!("ses_1");
        if let Some(at) = at {
            record["timestamp"] = json!(at);
        }
        record.to_string()
    };
    let stopped = |records: &[(&str, u64)], timed: &dyn Fn(&str) -> bool| {
        let mut parser = OpencodeParser::default();
        for &(kind, at) in records {
            let _ = parser.feed_line(&record(kind, timed(kind).then_some(at)));
        }
        assert!(parser.background_wait(), "{records:?}");
        Box::new(parser).finish().stopped_commands
    };

    let bg_none = [
        ("tool-calls", 71_480),
        ("start", 71_509),
        ("text", 71_520),
        ("stop", 71_526),
        ("wait", 71_565),
        ("start", 73_853),
        ("text", 73_891),
        ("stop", 73_897),
    ];
    let bg_nohold = [
        ("tool-calls", 78_087),
        ("wait", 78_240),
        ("start", 78_198),
        ("text", 78_210),
        ("stop", 78_215),
        ("start", 80_130),
        ("text", 80_142),
        ("stop", 80_152),
    ];
    let moved_none = [
        ("tool-calls", 97_257),
        ("start", 97_327),
        ("wait", 97_395),
        ("text", 97_346),
        ("stop", 97_354),
        ("start", 100_278),
        ("text", 100_291),
        ("stop", 100_300),
    ];
    let moved_nohold = [
        ("tool-calls", 4_565),
        ("start", 4_616),
        ("wait", 4_693),
        ("text", 4_632),
        ("stop", 4_643),
        ("start", 7_899),
        ("text", 7_913),
        ("stop", 7_923),
    ];
    for run in [bg_none, bg_nohold, moved_none, moved_nohold] {
        // Without a timestamp to compare, a step after the final stop is
        // the wake.
        let timings: [&dyn Fn(&str) -> bool; 3] =
            [&|_| true, &|kind| kind != "wait", &|kind| kind == "wait"];
        for timed in timings {
            assert_eq!(stopped(&run[..5], timed), Some(1), "waiting: {run:?}");
            assert_eq!(stopped(&run, timed), None, "woken: {run:?}");
        }
    }
}

#[test]
fn stop_cause_classification_run_acp_and_pending_retry() {
    use TurnEnd::{Completed, Failed, Interrupted};

    let step = |reason: &str| {
        json!({"type":"step_finish","sessionID":"s","part":{"reason":reason}}).to_string()
    };
    let text = r#"{"type":"text","sessionID":"s","part":{"text":"done"}}"#;
    let tool = r#"{"type":"tool_use","sessionID":"s","part":{"callID":"c","tool":"read","state":{"status":"completed"}}}"#;
    let mut parser = OpencodeParser::default();
    parser.feed_line(tool);
    parser.feed_line(&step("tool-calls"));
    let out = Box::new(parser).finish();
    assert_eq!((out.end, out.stop_cause), (None, None));
    for (first, reason, end, cause) in [
        (Some(text), "stop", Completed, StopCause::Completed),
        (Some(tool), "stop", Completed, StopCause::Completed),
        (None, "stop", Failed, StopCause::EmptyReply),
        (Some(text), "length", Failed, StopCause::OutputLimit),
        (None, "error", Failed, StopCause::Error),
        (None, "cancelled", Interrupted, StopCause::Interrupted),
        (None, "other", Failed, StopCause::Unknown),
    ] {
        let mut parser = OpencodeParser::default();
        if let Some(line) = first {
            parser.feed_line(line);
        }
        parser.feed_line(&step(reason));
        if matches!(
            cause,
            StopCause::Completed | StopCause::OutputLimit | StopCause::Interrupted
        ) {
            parser.feed_line(&step("error"));
        }
        assert_eq!(parser.background_wait(), end == Completed);
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(end), Some(cause)),
            "{reason}"
        );
    }
    let mut parser = OpencodeParser::default();
    parser.feed_line(r#"{"type":"step_finish","sessionID":"s","part":{}}"#);
    assert_eq!(
        Box::new(parser).finish().stop_cause,
        Some(StopCause::Unknown)
    );
    for status in [429, 529] {
        let mut parser = OpencodeParser::default();
        parser.feed_line(&json!({"type":"retry","sessionID":"s","error":{"type":"provider.internal","status":status}}).to_string());
        parser.feed_line(&step("error"));
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(Failed), Some(StopCause::Error))
        );
        assert_eq!(out.rate_limit.is_some(), status == 429);
        assert_eq!(out.overload.is_some(), status == 529);
    }
    assert_acp_stop_causes();
    let mut parser = acp_parser_with_replay("s", Some(&acp_chunk("s", "old", "previous answer")));
    for line in [
        ACP_PROMPT_DONE,
        ACP_IDLE_100,
        r#"{"jsonrpc":"2.0","id":101,"result":{}}"#,
    ] {
        parser.feed_line(line);
        parser.take_stdin();
    }
    assert!(parser.turn_over());
    let out = Box::new(parser).finish();
    assert_eq!(out.stop_cause, Some(StopCause::EmptyReply));
    assert_eq!(out.final_text, None);
}

fn assert_acp_stop_causes() {
    use TurnEnd::{Completed, Failed, Interrupted};

    let text = acp_chunk("s", "m", "done");
    let tool = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s","update":{"sessionUpdate":"tool_call","name":"read","toolCallId":"c","status":"pending"}}}"#;
    for (first, reason, end, cause) in [
        (
            Some(text.as_str()),
            "end_turn",
            Completed,
            StopCause::Completed,
        ),
        (Some(tool), "end_turn", Completed, StopCause::Completed),
        (None, "end_turn", Failed, StopCause::EmptyReply),
        (
            Some(text.as_str()),
            "max_tokens",
            Failed,
            StopCause::OutputLimit,
        ),
        (None, "refusal", Failed, StopCause::Refusal),
        (None, "max_turn_requests", Failed, StopCause::MaxTurns),
        (None, "cancelled", Interrupted, StopCause::Interrupted),
        (None, "other", Failed, StopCause::Unknown),
    ] {
        let mut parser = acp_parser_prompting("s");
        if let Some(line) = first {
            parser.feed_line(line);
        }
        parser.feed_line(&ACP_PROMPT_DONE.replace("end_turn", reason));
        if reason == "end_turn" {
            parser.take_stdin();
            parser.feed_line(ACP_IDLE_100);
            parser.take_stdin();
            parser.feed_line(r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":1}"}}"#);
        }
        assert!(parser.turn_over(), "{reason}");
        let out = Box::new(parser).finish();
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(end), Some(cause)),
            "{reason}"
        );
        assert_eq!(out.stopped_commands, (end == Completed).then_some(1));
        assert_eq!(out.usage.unwrap().output_tokens, 2);
    }
}

#[test]
fn late_error_step_finish_preserves_occupancy_and_background_wait() {
    let mut parser = OpencodeParser::default();
    for line in [
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_1","part":{"type":"step-start"}}"#,
        r#"{"type":"text","timestamp":2,"sessionID":"ses_1","part":{"type":"text","text":"done"}}"#,
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_1","part":{"type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":3433,"output":5,"reasoning":0,"cache":{"read":10,"write":0}}}}"#,
        r#"{"type":"step_finish","timestamp":0,"sessionID":"ses_1","part":{"type":"step-finish","reason":"error","cost":0.0001,"tokens":{"total":0,"input":0,"output":0,"reasoning":0,"cache":{"read":0,"write":0}}}}"#,
    ] {
        let _ = parser.feed_line(line);
    }
    assert_eq!(
        parser.occupancy(),
        Some(3448),
        "a zero-token error step_finish must not overwrite the stop step occupancy"
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (3443, 5));
    assert!((usage.cost_usd.unwrap() - 0.000_2).abs() < 1e-9);

    // An error step_finish before any non-error step leaves occupancy unset
    // while still recording cumulative usage.
    let mut err_only = OpencodeParser::default();
    let _ = err_only.feed_line(
        r#"{"type":"step_finish","timestamp":1,"sessionID":"ses_2","part":{"type":"step-finish","reason":"error","cost":0.05,"tokens":{"input":100,"output":10,"reasoning":0,"cache":{"read":0,"write":0}}}}"#,
    );
    assert_eq!(err_only.occupancy(), None);
    assert!(!err_only.background_wait());
    let err_outcome = Box::new(err_only).finish();
    assert_eq!(err_outcome.end, Some(TurnEnd::Failed));
    assert_eq!(err_outcome.stop_cause, Some(StopCause::Error));
    let err_usage = err_outcome.usage.unwrap();
    assert_eq!((err_usage.input_tokens, err_usage.output_tokens), (100, 10));
    assert!((err_usage.cost_usd.unwrap() - 0.05).abs() < 1e-9);

    // A sessionless error arriving after an owned record clears background
    // wait and preserves the session without marking input_undelivered.
    let mut post_owned = OpencodeParser::default();
    for line in [
        r#"{"type":"text","timestamp":1,"sessionID":"ses_3","part":{"type":"text","text":"hi"}}"#,
        r#"{"type":"step_finish","timestamp":2,"sessionID":"ses_3","part":{"type":"step-finish","reason":"stop","tokens":{"total":50,"input":40,"output":10}}}"#,
    ] {
        let _ = post_owned.feed_line(line);
    }
    assert!(post_owned.background_wait());
    let _ = post_owned.feed_line(
        r#"{"type":"error","timestamp":3,"sessionID":"","error":{"type":"provider.internal","message":"boom"}}"#,
    );
    assert!(!post_owned.background_wait());
    assert!(!post_owned.answer_waiting());
    assert_eq!(post_owned.engine_session().as_deref(), Some("ses_3"));
    let post_outcome = Box::new(post_owned).finish();
    assert_eq!(post_outcome.end, Some(TurnEnd::Failed));
    assert!(!post_outcome.input_undelivered);
    assert_eq!(post_outcome.engine_session.as_deref(), Some("ses_3"));
}

#[test]
fn background_wait_and_answer_waiting_track_final_step_finish() {
    let mut parser = OpencodeParser::default();
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());

    let _ = parser.feed_line(
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_1","part":{"type":"step-start"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"type":"step_finish","timestamp":2,"sessionID":"ses_1","part":{"type":"step-finish","reason":"tool-calls","tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}},"cost":0.01}}"#,
    );
    assert!(
        !parser.background_wait(),
        "tool-calls step_finish is not a final stop"
    );
    assert!(!parser.answer_waiting());

    let _ = parser.feed_line(
        r#"{"type":"step_start","timestamp":3,"sessionID":"ses_1","part":{"type":"step-start"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"type":"text","timestamp":4,"sessionID":"ses_1","part":{"type":"text","text":"waiting"}}"#,
    );
    let _ = parser.feed_line(
        r#"{"type":"step_finish","timestamp":5,"sessionID":"ses_1","part":{"type":"step-finish","reason":"stop","tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}},"cost":0.01}}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    let _ = parser.feed_line(
        r#"{"type":"background_wait","timestamp":6,"sessionID":"ses_1","jobs":[{"id":"sh_1","kind":"shell"}]}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    let _ = parser.feed_line(
        r#"{"type":"step_start","timestamp":7,"sessionID":"ses_1","part":{"type":"step-start"}}"#,
    );
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());
}

#[test]
fn a_truncated_stream_leaves_the_end_unclassified() {
    for name in ["interrupt-sigterm.jsonl", "interrupt-sigkill.jsonl"] {
        let (events, outcome) = parse_fixture(name);
        assert!(
            events.is_empty(),
            "{name}: step framing emits nothing: {events:?}"
        );
        assert_eq!(
            outcome.end, None,
            "{name}: truncation resolves through the interrupt/death machinery"
        );
        assert!(
            outcome.engine_session.is_some(),
            "{name}: an interrupted turn still hands back a resumable session id"
        );
        assert_eq!(outcome.usage, None, "{name}");
    }
}

#[test]
fn the_permission_stall_reports_the_denial_without_a_final_stop() {
    let (events, outcome) = parse_fixture("permission-denied-turn.jsonl");

    let [Event::ToolStarted(started), Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "write");
    assert_eq!(
        started.args["file_path"], "/tmp/outside-probe.txt",
        "the input survives a rejected call"
    );
    assert!(!finished.ok);
    assert_eq!(
        finished.error.as_deref(),
        Some("The user rejected permission to use this specific tool call.")
    );
    assert_eq!(
        finished.result, None,
        "a rejected call loses state.metadata entirely"
    );

    assert_eq!((outcome.end, outcome.stop_cause), (None, None));
    assert_eq!(outcome.final_text, None);
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (6646, 25));
}

#[test]
fn a_failed_task_carries_the_child_session_id() {
    let (events, outcome) = parse_fixture("task-child-failed.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(_),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "task");
    assert_eq!(started.args["subagent_type"], "general");
    assert_eq!(finished.call_id, started.call_id);
    assert!(!finished.ok);
    assert_eq!(
        finished.error.as_deref(),
        Some(
            "Subagent failed (task_id: ses_f06fdc90bffe6GV80ZsRHf8VXX): \
             mock provider rejected the child request"
        )
    );
    let metadata = &finished.result.as_ref().unwrap()["metadata"];
    assert_eq!(metadata["sessionId"], "ses_f06fdc90bffe6GV80ZsRHf8VXX");
    assert_eq!(
        metadata["parentSessionId"],
        "ses_f06fdcbb2ffeu67T2nMz6q0sFn"
    );
    assert_eq!(metadata["model"]["modelID"], "openai/gpt-4.1-nano");

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ses_f06fdcbb2ffeu67T2nMz6q0sFn")
    );
}

#[test]
fn an_in_cwd_bash_turn_normalizes_like_any_tool_turn() {
    let (events, outcome) = parse_fixture("bash-turn-no-auto-allowed.jsonl");

    let [
        Event::ToolStarted(started),
        Event::ToolFinished(finished),
        Event::AgentText(text),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(started.tool, "bash");
    assert!(finished.ok);
    assert!(text.text.contains("denied-probe"));
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_thinking_turn_emits_no_reasoning_events() {
    let (events, outcome) = parse_fixture("thinking-turn.jsonl");

    assert!(
        !events.iter().any(|e| matches!(e, Event::AgentReasoning(_))),
        "the non-reasoning pin model emits no reasoning part under --thinking: {events:?}"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::Log(_))),
        "no fixture line degrades: {events:?}"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("2 + 2 equals 4."));
}

#[test]
fn a_reasoning_turn_emits_the_part_whole_and_folds_its_tokens_into_output() {
    let (events, outcome) = parse_fixture("reasoning-turn.jsonl");

    let [Event::AgentReasoning(reasoning), Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(
        reasoning.summary,
        "The user says: \"Reply with the single word OK. Do not use any tools.\"\n\n\
         So we must output a final message containing only the single word \"OK\". \
         Should be in final channel. No extra punctuation. No formatting? Probably \
         just \"OK\". In final channel.",
        "the reasoning part's text surfaces whole, once"
    );
    assert_eq!(text.text, "OK");
    assert_eq!(text.r#final, Some(true));

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ses_feebb4319ffeK2ni35zBpdKuq4")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("OK"));
    // input 6314 + cache.read 0 + cache.write 0; output 4 + reasoning 62.
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (6314, 66));
    assert!((usage.cost_usd.unwrap() - 0.000_244_838).abs() < 1e-12);
    assert_eq!(
        fixture_occupancy("reasoning-turn.jsonl"),
        Some(6380),
        "tokens.total is input + output + reasoning + cache.read"
    );
}

#[test]
fn a_foreign_session_event_is_excluded_from_classification_and_usage() {
    let mut parser = OpencodeParser::default();
    let owned_start = r#"{"type":"step_start","timestamp":1,"sessionID":"ses_own","part":{"type":"step-start","sessionID":"ses_own"}}"#;
    let foreign_finish = r#"{"type":"step_finish","timestamp":2,"sessionID":"ses_task","part":{"type":"step-finish","reason":"stop","sessionID":"ses_task","tokens":{"total":9999,"input":9000,"output":900,"reasoning":0,"cache":{"write":9,"read":90}},"cost":9.9}}"#;
    let owned_finish = r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_own","part":{"type":"step-finish","reason":"stop","sessionID":"ses_own","tokens":{"total":30,"input":10,"output":5,"reasoning":0,"cache":{"write":0,"read":15}},"cost":0.5}}"#;
    let foreign_error = r#"{"type":"error","timestamp":4,"sessionID":"ses_task","error":{"name":"APIError","data":{"message":"boom"}}}"#;

    assert!(parser.feed_line(owned_start).is_empty());
    for line in [foreign_finish, foreign_error] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("a foreign event degrades to one log: {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains("foreign-session"), "{}", log.message);
        // The foreign id is never adopted.
        assert_eq!(parser.engine_session().as_deref(), Some("ses_own"));
    }
    parser.feed_line(r#"{"type":"text","sessionID":"ses_own","part":{"text":"done"}}"#);
    let events = parser.feed_line(owned_finish);
    assert!(events.is_empty());
    // A trailing foreign finish: a leaked harvest would leave 12345.
    let trailing_foreign_finish = r#"{"type":"step_finish","timestamp":5,"sessionID":"ses_task","part":{"type":"step-finish","reason":"stop","sessionID":"ses_task","tokens":{"total":12345,"input":12000,"output":300,"reasoning":0,"cache":{"write":0,"read":45}},"cost":1.0}}"#;
    let _ = parser.feed_line(trailing_foreign_finish);
    let _ = parser.feed_line(foreign_error);
    assert_eq!(
        parser.occupancy(),
        Some(30),
        "occupancy is the owned step_finish's total; foreign totals never feed it"
    );

    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.engine_session.as_deref(), Some("ses_own"));
    assert_eq!(
        outcome.end,
        Some(TurnEnd::Completed),
        "the last OWNED event decides; the trailing foreign error is excluded"
    );
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (25, 5));
    assert!((usage.cost_usd.unwrap() - 0.5).abs() < 1e-9);
}

#[test]
fn occupancy_is_the_latest_owned_step_finish_total() {
    assert_eq!(
        fixture_occupancy("multi-tool-turn.jsonl"),
        Some(6774),
        "the latest step's snapshot wins over the earlier 6733"
    );
}

#[test]
fn a_step_finish_without_tokens_leaves_the_last_snapshot_standing() {
    let mut parser = OpencodeParser::default();
    let with_tokens = r#"{"type":"step_finish","timestamp":1,"sessionID":"ses_1","part":{"type":"step-finish","reason":"tool-calls","tokens":{"total":42,"input":30,"output":2,"reasoning":0,"cache":{"write":0,"read":10}},"cost":0.1}}"#;
    let without_tokens = r#"{"type":"step_finish","timestamp":2,"sessionID":"ses_1","part":{"type":"step-finish","reason":"stop","cost":0.1}}"#;
    let _ = parser.feed_line(with_tokens);
    let _ = parser.feed_line(without_tokens);
    assert_eq!(parser.occupancy(), Some(42));
}

#[test]
fn occupancy_snapshots_are_monotonic_across_resumed_turns() {
    let totals = [
        "resume-turn-1.jsonl",
        "resume-turn-2.jsonl",
        "resume-turn-3-new-container.jsonl",
    ]
    .map(fixture_occupancy);
    assert_eq!(
        totals,
        [Some(6688), Some(6716), Some(6739)],
        "tokens.total is a whole-conversation snapshot, not a per-turn delta"
    );
}

#[test]
fn the_window_comes_from_config_alone() {
    let engine = OpencodeEngine::with_windows(BTreeMap::from([(MODEL.to_owned(), 1_047_576)]));
    assert_eq!(engine.context_window(MODEL), Some(1_047_576));
    assert_eq!(
        engine.context_window("openrouter/deepseek/deepseek-v4"),
        None,
        "no model-name rule exists: an unmatched model has no window"
    );
    assert_eq!(
        OpencodeEngine::with_windows(BTreeMap::from([(MODEL.to_owned(), 1_047_576)]))
            .with_default_window(200_000)
            .context_window("openrouter/deepseek/deepseek-v4"),
        Some(200_000),
        "default_window covers models the map misses"
    );
}

#[test]
fn unknown_shapes_degrade_to_log_without_failing_the_turn() {
    let mut parser = OpencodeEngine::new().parser();
    for line in [
        "not json at all",
        r#"{"no_type":true}"#,
        r#"{"type":"future_part","timestamp":1,"sessionID":"ses_1","part":{"type":"future-part","text":"hmm"}}"#,
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }
    let outcome = parser.finish();
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ses_1"),
        "an unknown owned shape still harvests the session id"
    );
    assert_eq!(
        outcome.end, None,
        "an unknown owned shape as the last event classifies truncation"
    );
}

#[test]
fn an_empty_stream_finishes_unclassified() {
    assert_eq!(
        Box::new(OpencodeParser::default()).finish(),
        TurnOutcome::default()
    );
}

#[test]
fn stderr_surfaces_ansi_stripped_as_log_warn() {
    let mut parser = OpencodeParser::default();
    assert!(parser.feed_stderr_line("").is_empty());
    assert!(
        parser
            .feed_stderr_line("\u{1b}[93m\u{1b}[1m \u{1b}[0m")
            .is_empty()
    );

    let events = parser.feed_stderr_line(
        "\u{1b}[93m\u{1b}[1m! \u{1b}[0mpermission requested: external_directory (/tmp/*); auto-rejecting",
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(
        log.message,
        "opencode stderr: ! permission requested: external_directory (/tmp/*); auto-rejecting"
    );
    assert_eq!(
        Box::new(parser).finish().end,
        None,
        "stderr never classifies the turn"
    );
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

fn watched_spec(engine_session: Option<&str>) -> TurnSpec {
    TurnSpec {
        watched: true,
        ..spec(engine_session)
    }
}

fn opencode_env_val<'a>(env: &'a [(String, String)], key: &str) -> &'a str {
    env.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .unwrap()
}

#[test]
fn acp_demotion_predicate_controls_argv_config_parser_and_steer_advert() {
    let engine = OpencodeEngine::new();
    let watched = watched_spec(None);
    let ExecSpec::Sandbox {
        argv,
        env,
        stdin,
        interactive,
        ..
    } = engine.turn_command(&watched)
    else {
        panic!("expected sandbox exec");
    };
    assert_eq!(argv, ["/ctx/engine-bin/opencode/opencode", "acp"]);
    assert!(interactive);
    let init: Value = serde_json::from_str(stdin.as_deref().unwrap().trim()).unwrap();
    assert_eq!(init["method"], "initialize");
    assert_eq!(init["params"]["protocolVersion"], 1);
    assert_eq!(
        init["params"]["clientCapabilities"]["elicitation"]["form"],
        json!({})
    );
    assert_eq!(
        init["params"]["clientCapabilities"]["session"]["compaction"],
        json!({})
    );
    assert_eq!(
        init["params"]["clientCapabilities"]["_meta"]["opencode/child-session-updates"],
        true
    );
    let cfg: Value =
        serde_json::from_str(opencode_env_val(&env, "OPENCODE_CONFIG_CONTENT")).unwrap();
    assert!(cfg.get("permission").is_none());
    for denied in [
        "execute",
        "websearch",
        "automation*",
        "opencode*",
        "generate*",
        "classify",
        "machine*",
    ] {
        assert_eq!(cfg["tools"][denied], false, "{denied}");
    }
    assert!(cfg["tools"].get("question").is_none(), "{}", cfg["tools"]);
    assert_eq!(
        cfg["plugins"][0]["options"],
        json!({"backgroundGraceMs": 5000, "shellGraceMs": 600_000})
    );
    assert_eq!(
        engine.turn_steer(&watched).main,
        Some(ctx::engine::SteerClass::Injected)
    );

    for (label, acp_turn) in [
        ("resumed", watched_spec(Some("ses_resume_1"))),
        (
            "at 4 MiB cap",
            TurnSpec {
                watched: true,
                prompt: "a".repeat(4 * 1024 * 1024),
                ..spec(None)
            },
        ),
    ] {
        let ExecSpec::Sandbox {
            argv, interactive, ..
        } = engine.turn_command(&acp_turn)
        else {
            panic!("expected sandbox exec");
        };
        assert_eq!(
            argv,
            ["/ctx/engine-bin/opencode/opencode", "acp"],
            "{label}"
        );
        assert!(interactive, "{label}");
        assert_eq!(
            engine.turn_steer(&acp_turn).main,
            Some(ctx::engine::SteerClass::Injected),
            "{label}"
        );
    }

    assert_acp_demotions_fall_back_to_run(&engine);
}

fn assert_acp_demotions_fall_back_to_run(engine: &OpencodeEngine) {
    for (label, demoted) in [
        ("unwatched", spec(None)),
        (
            "leading slash",
            TurnSpec {
                watched: true,
                prompt: "/init".to_owned(),
                ..spec(None)
            },
        ),
        (
            "leading whitespace then slash",
            TurnSpec {
                watched: true,
                prompt: " \n\t/compact".to_owned(),
                ..spec(None)
            },
        ),
        (
            "over 4 MiB",
            TurnSpec {
                watched: true,
                prompt: "a".repeat(4 * 1024 * 1024 + 1),
                ..spec(None)
            },
        ),
    ] {
        let ExecSpec::Sandbox {
            argv,
            env,
            interactive,
            ..
        } = engine.turn_command(&demoted)
        else {
            panic!("expected sandbox exec");
        };
        assert!(argv.iter().any(|a| a == "run"), "{label}: {argv:?}");
        assert!(!interactive, "{label}");
        assert_eq!(
            engine.turn_steer(&demoted),
            SteerAdvert::default(),
            "{label}"
        );
        let cfg: Value =
            serde_json::from_str(opencode_env_val(&env, "OPENCODE_CONFIG_CONTENT")).unwrap();
        assert_eq!(cfg["tools"]["question"], false, "{label}");
        assert_eq!(cfg["plugins"][0]["options"]["hold"], false, "{label}");
    }
}

struct AcpReplay {
    events: Vec<Event>,
    stdin: Vec<String>,
    native_ops: Vec<NativeOp>,
    compactions: Vec<ctx::engine::Compaction>,
    questions: Vec<ctx::engine::NativeQuestion>,
    settles: usize,
    occupancy: Option<u64>,
    window: Option<u64>,
    unconfirmed_steers: Vec<usize>,
    outcome: TurnOutcome,
}

fn replay_acp_fixture(rel: &str, steer_after_line: Option<usize>) -> AcpReplay {
    let mut parser = OpencodeAcpParser::new(&watched_spec(None));
    let mut events = Vec::new();
    let mut stdin = Vec::new();
    let mut native_ops = Vec::new();
    let mut compactions = Vec::new();
    let mut questions = Vec::new();
    let mut settles = 0;
    let mut was_over = false;

    let path = common_turn::fixture_path("opencode-acp", rel);
    for (idx, line) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
        events.extend(parser.feed_line(line));
        stdin.extend(parser.take_stdin());
        native_ops.extend(parser.take_native_ops());
        compactions.extend(parser.take_compactions());
        questions.extend(parser.take_questions());
        if steer_after_line == Some(idx) {
            assert!(parser.steer_text("mid-turn steer"));
            stdin.extend(parser.take_stdin());
        }
        if parser.turn_over() && !was_over {
            settles += 1;
            was_over = true;
        }
    }
    let occupancy = parser.occupancy();
    let window = parser.context_window();
    let unconfirmed_steers = parser.unconfirmed_steers();
    let outcome = Box::new(parser).finish();
    AcpReplay {
        events,
        stdin,
        native_ops,
        compactions,
        questions,
        settles,
        occupancy,
        window,
        unconfirmed_steers,
        outcome,
    }
}

#[test]
fn acp_replays_all_captured_scenarios_with_one_settle_each() {
    // 1. Completing scenarios settle once as Completed with zero degraded logs.
    for name in [
        "fg-shell.jsonl",
        "bg-child.jsonl",
        "two-children.jsonl",
        "bg-shell.jsonl",
        "shell-timeout.jsonl",
        "endless-shell.jsonl",
        "child-and-endless-shell.jsonl",
        "wake-starts-child.jsonl",
        "child-bg-shell.jsonl",
        "child-endless-shell.jsonl",
        "child-fails.jsonl",
        "compaction.jsonl",
        "env-permission-once.jsonl",
        "question-accept.jsonl",
        "file-tools.jsonl",
        "reasoning.jsonl",
        "retry-recovered.jsonl",
    ] {
        let r = replay_acp_fixture(name, None);
        assert_eq!(r.settles, 1, "{name}: must settle exactly once");
        assert_eq!(r.outcome.end, Some(TurnEnd::Completed), "{name}");
        assert!(r.outcome.engine_session.is_some(), "{name}");
        assert!(
            !r.events.iter().any(
                |e| matches!(e, Event::Log(l) if l.message.contains("unrecognized engine output"))
            ),
            "{name}: unexpected degraded event: {:?}",
            r.events
        );
    }

    // Specific scenario assertions:
    assert_acp_scenario_details();

    // 2. Wake error settles once as Failed.
    let wake_err = replay_acp_fixture("wake-error.jsonl", None);
    assert_eq!(wake_err.settles, 1);
    assert_eq!(wake_err.outcome.end, Some(TurnEnd::Failed));

    // 3. Cancel while waiting / during wake settles once as Interrupted.
    for name in ["cancel-while-waiting.jsonl", "cancel-during-wake.jsonl"] {
        let r = replay_acp_fixture(name, None);
        assert_eq!(r.settles, 1, "{name}");
        assert_eq!(r.outcome.end, Some(TurnEnd::Interrupted), "{name}");
    }

    // 4. Dead event stream at settle with owed > 0 completes and logs error.
    let dead = replay_acp_fixture("dead-stream-settle.jsonl", None);
    assert_eq!(dead.settles, 1);
    assert_eq!(dead.outcome.end, Some(TurnEnd::Completed));
    assert!(dead.events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "error" && l.message.contains("background result lost")
    )));

    // 5. Interactive steers settle once with steer confirmed ("injected").
    for name in [
        "interactive/steer-while-waiting.jsonl",
        "interactive/steer-during-wake.jsonl",
    ] {
        let r = replay_acp_fixture(name, Some(6));
        assert_eq!(r.settles, 1, "{name}");
        assert_eq!(r.outcome.end, Some(TurnEnd::Completed), "{name}");
        assert!(
            r.unconfirmed_steers.is_empty(),
            "{name}: injected steer must be confirmed: {:?}",
            r.unconfirmed_steers
        );
    }
}

fn assert_acp_scenario_details() {
    let child_bg = replay_acp_fixture("child-bg-shell.jsonl", None);
    let child_close: Vec<Option<&str>> = child_bg
        .native_ops
        .iter()
        .filter_map(|op| match op {
            NativeOp::Close {
                end: NativeEnd::Completed { message },
                ..
            } => Some(message.as_deref()),
            _ => None,
        })
        .collect();
    assert_eq!(
        child_close,
        [Some("done after tool")],
        "distinct child messageIds must flush separately instead of concatenating"
    );
    let child_finals: Vec<&str> = child_bg
        .native_ops
        .iter()
        .filter_map(|op| match op {
            NativeOp::Events { events, .. } => Some(events.as_slice()),
            _ => None,
        })
        .flatten()
        .filter_map(|e| match e {
            Event::AgentText(t) if t.r#final == Some(true) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(child_finals, ["done after tool", "done after tool"]);

    let endless = replay_acp_fixture("endless-shell.jsonl", None);
    assert_eq!(endless.outcome.stopped_commands, Some(1));
    assert!(endless.occupancy.is_some());

    let child_endless = replay_acp_fixture("child-and-endless-shell.jsonl", None);
    assert_eq!(child_endless.outcome.stopped_commands, Some(1));
    assert!(child_endless.native_ops.iter().any(|op| matches!(
        op,
        NativeOp::Close {
            end: NativeEnd::Completed { .. },
            ..
        }
    )));

    let child_fails = replay_acp_fixture("child-fails.jsonl", None);
    assert!(child_fails.native_ops.iter().any(|op| matches!(
        op,
        NativeOp::Close {
            end: NativeEnd::Failed { message, .. },
            ..
        } if !message.contains("\"metadata\"") && message.contains("provider.invalid-request")
    )));

    let compact = replay_acp_fixture("compaction.jsonl", None);
    assert_eq!(compact.compactions.len(), 1);
    assert_eq!(compact.window, Some(1_047_576));

    let env_perm = replay_acp_fixture("env-permission-once.jsonl", None);
    assert!(
        env_perm
            .stdin
            .iter()
            .any(|f| f.contains(r#""outcome":"selected""#) && f.contains(r#""optionId":"once""#)),
        "expected once permission reply: {:?}",
        env_perm.stdin
    );

    let q_accept = replay_acp_fixture("question-accept.jsonl", None);
    assert_eq!(q_accept.questions.len(), 1);

    let file_tools = replay_acp_fixture("file-tools.jsonl", None);
    let paths: Vec<(&str, &str)> = file_tools
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(s) => {
                Some((s.tool.as_str(), s.args["file_path"].as_str().unwrap_or("")))
            }
            _ => None,
        })
        .collect();
    assert_eq!(paths, [("write", "/tmp/outside-allow.txt")]);

    let reasoning = replay_acp_fixture("reasoning.jsonl", None);
    assert!(
        reasoning
            .events
            .iter()
            .any(|e| matches!(e, Event::AgentReasoning(_)))
    );
    let usage = reasoning.outcome.usage.unwrap();
    // inputTokens 3622 + cachedReadTokens 10 = 3632; outputTokens 5 + thoughtTokens 7 = 12.
    assert_eq!(usage.input_tokens, 3632);
    assert_eq!(usage.cached_input_tokens, Some(10));
    assert_eq!(usage.output_tokens, 12);

    let retry = replay_acp_fixture("retry-recovered.jsonl", None);
    assert_eq!(retry.outcome.rate_limit, None);
    assert!(retry.events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "warn" && l.message.starts_with("opencode retry:")
    )));
}

fn acp_parser_after_prompt(sid: &str) -> OpencodeAcpParser {
    let mut parser = acp_parser_prompting(sid);
    parser.feed_line(&acp_chunk(sid, "m1", "done"));
    parser.feed_line(ACP_PROMPT_DONE);
    parser
}

fn assert_acp_multi_and_freeform_questions(parser: &mut OpencodeAcpParser) {
    let multi_and_freeform = r#"{"jsonrpc":"2.0","id":3,"method":"elicitation/create","params":{"mode":"form","sessionId":"ses_q1","toolCallId":"c2c","message":"Questions","requestedSchema":{"type":"object","properties":{"q0":{"type":"array","title":"Tags","description":"Tags?","items":{"anyOf":[{"const":"tag_a","title":"Alpha"},{"const":"tag_b","title":"Beta"}]}},"q0_custom":{"type":"string","title":"Tags (other)","description":"Other tag"},"q1":{"type":"string","title":"Reason","description":"Why?"}},"required":[]}}}"#;
    let _ = parser.feed_line(multi_and_freeform);
    let qs = parser.take_questions();
    assert_eq!(qs.len(), 1);
    assert!(parser.answer_question(
        &qs[0].id,
        &json!({
            "q0": {"selected": ["Alpha", "Beta"], "other": "Gamma", "source": "operator"},
            "q1": {"text": "because", "source": "operator"}
        }),
    ));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert_eq!(reply["result"]["content"]["q0"], json!(["tag_a", "tag_b"]));
    assert_eq!(reply["result"]["content"]["q0_custom"], "Gamma");
    assert_eq!(reply["result"]["content"]["q1"], "because");

    // Partial answer fills omitted freeform entry with a no-answer note.
    let _ = parser.feed_line(multi_and_freeform);
    let qs = parser.take_questions();
    assert!(parser.answer_question(
        &qs[0].id,
        &json!({"q0": {"selected": ["Alpha"], "source": "operator"}}),
    ));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert_eq!(reply["result"]["content"]["q0"], json!(["tag_a"]));
    assert!(
        reply["result"]["content"]["q1"]
            .as_str()
            .unwrap()
            .contains("No answer")
    );
}

#[test]
fn acp_questions_accept_custom_decline_and_expiry() {
    let mut parser = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_q1"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_q1","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
    ] {
        let _ = parser.feed_line(line);
        let _ = parser.take_stdin();
    }

    let make_req = |req_id: u64, call_id: &str| {
        format!(
            r#"{{"jsonrpc":"2.0","id":{req_id},"method":"elicitation/create","params":{{"mode":"form","sessionId":"ses_q1","toolCallId":"{call_id}","message":"Questions","requestedSchema":{{"type":"object","properties":{{"q0":{{"type":"string","title":"Pick","description":"Pick?","oneOf":[{{"const":"opt_a","title":"A","description":"a"}},{{"const":"opt_b","title":"B","description":"b"}}]}},"q0_custom":{{"type":"string","title":"Pick (other)","description":"Type your own answer"}}}},"required":[]}}}}}}"#
        )
    };

    // Single-select option object -> accept with q0 mapped to const value.
    let _ = parser.feed_line(&make_req(0, "c1"));
    let qs = parser.take_questions();
    assert_eq!(qs.len(), 1);
    assert!(parser.answer_question(
        &qs[0].id,
        &json!({"q0": {"selected": ["B"], "source": "operator"}}),
    ));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert_eq!(reply["result"]["content"]["q0"], "opt_b");
    assert!(reply["result"]["content"].get("q0_custom").is_none());

    // Custom `other` field -> accept with q0_custom.
    let _ = parser.feed_line(&make_req(1, "c2"));
    let qs = parser.take_questions();
    assert!(parser.answer_question(
        &qs[0].id,
        &json!({"q0": {"other": "custom text", "source": "operator"}}),
    ));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert!(reply["result"]["content"].get("q0").is_none());
    assert_eq!(reply["result"]["content"]["q0_custom"], "custom text");

    // Selected option plus `other` -> both keys populated.
    let _ = parser.feed_line(&make_req(2, "c2b"));
    let qs = parser.take_questions();
    assert!(parser.answer_question(
        &qs[0].id,
        &json!({"q0": {"selected": ["A"], "other": "extra detail", "source": "operator"}}),
    ));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert_eq!(reply["result"]["content"]["q0"], "opt_a");
    assert_eq!(reply["result"]["content"]["q0_custom"], "extra detail");

    assert_acp_multi_and_freeform_questions(&mut parser);

    // Decline / empty -> accept with note (never decline/cancel).
    let _ = parser.feed_line(&make_req(4, "c3"));
    let qs = parser.take_questions();
    assert!(parser.answer_question(&qs[0].id, &json!({})));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert!(
        reply["result"]["content"]["q0_custom"]
            .as_str()
            .unwrap()
            .contains("No answer")
    );

    // Expiry -> accept with note (never decline/cancel).
    let _ = parser.feed_line(&make_req(5, "c4"));
    let qs = parser.take_questions();
    assert!(parser.expire_question(&qs[0].id));
    let reply: Value = serde_json::from_str(&parser.take_stdin()[0]).unwrap();
    assert_eq!(reply["result"]["action"], "accept");
    assert!(
        reply["result"]["content"]["q0_custom"]
            .as_str()
            .unwrap()
            .contains("No answer")
    );

    // $/cancel_request clears open elicitation without replying.
    let _ = parser.feed_line(&make_req(6, "c5"));
    let qs = parser.take_questions();
    let _ = parser
        .feed_line(r#"{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":6}}"#);
    assert!(parser.take_stdin().is_empty());
    assert_eq!(parser.take_closed_questions(), [qs[0].id.as_str()]);
    assert!(parser.take_closed_questions().is_empty(), "reported once");
    assert!(!parser.answer_question(
        &qs[0].id,
        &json!({"q0": {"selected": ["A"], "source": "operator"}}),
    ));
}

#[test]
fn acp_cost_diff_across_acp_failed_and_run_turns() {
    let engine = OpencodeEngine::new();
    let run_acp = |session: Option<&str>, baseline: Option<TurnUsage>, total_cost: Option<f64>| {
        let mut s = watched_spec(session);
        s.usage_baseline = baseline;
        let mut p = engine.turn_parser(&s);
        let sid = session.unwrap_or("ses_cost_1");
        let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
        let _ = p.feed_line(&format!(
            r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid}"}}}}"#
        ));
        let _ = p.feed_line(&format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
        ));
        let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#);
        let _ = p.feed_line(
            r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        );
        if let Some(cost) = total_cost {
            let _ = p.feed_line(&format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":100,"size":1047576,"cost":{{"amount":{cost},"currency":"USD"}}}}}}}}"#
            ));
            let _ = p.feed_line(
                r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":80,"outputTokens":20,"totalTokens":100}}}"#,
            );
            let _ = p.feed_line(
                r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
            );
            let _ = p.feed_line(
                r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
            );
        } else {
            let _ = p.feed_line(
                r#"{"jsonrpc":"2.0","id":6,"error":{"code":-32603,"message":"Internal error: boom","data":{"errorName":"provider.internal","status":500}}}"#,
            );
        }
        p.finish()
    };

    // Turn 1: ACP fresh, total 0.05 -> delta 0.05, baseline 0.05.
    let t1 = run_acp(None, None, Some(0.05));
    assert!((t1.usage.unwrap().cost_usd.unwrap() - 0.05).abs() < 1e-9);
    let b1 = t1.reported_totals.unwrap();
    assert!((b1.cost_usd.unwrap() - 0.05).abs() < 1e-9);

    // Turn 2: ACP resume, total 0.12 -> delta 0.07, baseline 0.12.
    let t2 = run_acp(Some("ses_cost_1"), Some(b1), Some(0.12));
    assert!((t2.usage.unwrap().cost_usd.unwrap() - 0.07).abs() < 1e-9);
    let b2 = t2.reported_totals.unwrap();
    assert!((b2.cost_usd.unwrap() - 0.12).abs() < 1e-9);

    // Turn 3: Failed ACP emits no reported_totals -> stored baseline stays 0.12.
    let t3 = run_acp(Some("ses_cost_1"), Some(b2.clone()), None);
    assert_eq!(t3.end, Some(TurnEnd::Failed));
    assert_eq!(t3.reported_totals, None);

    // Turn 4: ACP after failed ACP, total 0.17 -> delta 0.05, baseline 0.17.
    let t4 = run_acp(Some("ses_cost_1"), Some(b2), Some(0.17));
    assert!((t4.usage.unwrap().cost_usd.unwrap() - 0.05).abs() < 1e-9);
    let b4 = t4.reported_totals.unwrap();

    // Turn 5: `run` turn (demoted via leading `/`) adds its own 0.03 to running total -> 0.20.
    let mut run_spec = TurnSpec {
        watched: true,
        prompt: "/compact".to_owned(),
        ..spec(Some("ses_cost_1"))
    };
    run_spec.usage_baseline = Some(b4);
    let mut run_p = engine.turn_parser(&run_spec);
    let _ = run_p.feed_line(
        r#"{"type":"step_finish","timestamp":1,"sessionID":"ses_cost_1","part":{"type":"step-finish","reason":"stop","cost":0.03,"tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}}}}"#,
    );
    let t5 = run_p.finish();
    assert!((t5.usage.unwrap().cost_usd.unwrap() - 0.03).abs() < 1e-9);
    let b5 = t5.reported_totals.unwrap();
    assert!((b5.cost_usd.unwrap() - 0.20).abs() < 1e-9);

    // Turn 6: ACP after `run`, total 0.26 -> delta 0.06, baseline 0.26.
    let t6 = run_acp(Some("ses_cost_1"), Some(b5), Some(0.26));
    assert!((t6.usage.unwrap().cost_usd.unwrap() - 0.06).abs() < 1e-9);
    assert!((t6.reported_totals.unwrap().cost_usd.unwrap() - 0.26).abs() < 1e-9);
}

#[tokio::test(start_paused = true)]
async fn opencode_settle_is_bounded() {
    // 1. Plugin marker wait is bounded at 5 s.
    let mut p = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_b1"}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
    ] {
        let _ = p.feed_line(line);
    }
    let d = p.deadline().expect("5 s marker deadline");
    tokio::time::advance(Duration::from_secs(5)).await;
    assert!(tokio::time::Instant::now() >= d);
    let events = p.on_deadline();
    assert!(p.turn_over());
    assert_eq!(p.deadline(), None);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "error" && l.message.contains("ctx-turn-hold")
    )));
    let outcome = Box::new(p).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.input_undelivered);

    // 2. Busy probe is bounded at 100 probes / 10 s at 100 ms intervals even when always busy.
    let mut p = acp_parser_after_prompt("ses_b2");
    let frames = p.take_stdin();
    let first_probe: Value = serde_json::from_str(frames.last().unwrap()).unwrap();
    let mut next_probe_id = first_probe["id"].as_u64().unwrap();
    let mut probes_seen = 1u32;
    let start = tokio::time::Instant::now();
    while !p.turn_over() {
        let _ = p.feed_line(&format!(
            r#"{{"jsonrpc":"2.0","id":{next_probe_id},"error":{{"code":-32602,"message":"busy"}}}}"#
        ));
        if p.turn_over() {
            break;
        }
        let d = p.deadline().expect("100 ms probe wait deadline");
        let now = tokio::time::Instant::now();
        assert!(d > now);
        tokio::time::advance(d - now).await;
        let _ = p.on_deadline();
        for f in p.take_stdin() {
            let v: Value = serde_json::from_str(&f).unwrap();
            if v["method"] == "_session/steering" {
                next_probe_id = v["id"].as_u64().unwrap();
                probes_seen += 1;
            }
        }
        assert!(probes_seen <= 100, "exceeded 100 probes: {probes_seen}");
    }
    assert!(probes_seen <= 100 && start.elapsed() <= Duration::from_secs(10));
    assert_eq!(p.deadline(), None);
    assert_eq!(Box::new(p).finish().end, Some(TurnEnd::Completed));

    // 3. Hung busy probe (no RPC reply) times out at 10 s budget.
    let mut p = acp_parser_after_prompt("ses_b3");
    let _ = p.take_stdin();
    let d = p.deadline().expect("10 s probe budget");
    tokio::time::advance(d - tokio::time::Instant::now()).await;
    let _ = p.on_deadline();
    assert!(p.turn_over());
    assert_eq!(Box::new(p).finish().end, Some(TurnEnd::Completed));

    // 4. Hung hold query settles as completed inside the settle budget.
    assert_hung_hold_query_bounds().await;

    // 5. Flush prompts are capped at 5 even when hold_query keeps reporting queued: 1.
    assert_flush_cap_and_shell_cancel_bounds().await;
}

fn assert_hold_query_warning(events: &[Event]) {
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::Log(l) if l.level == "warn"
                && l.message.contains("did not answer the hold query")
        )),
        "{events:?}"
    );
}

async fn assert_hung_hold_query_bounds() {
    let start = tokio::time::Instant::now();
    let mut p = acp_parser_after_prompt("ses_b6");
    let _ = p.feed_line(ACP_IDLE_100);
    let d = p.deadline().expect("hold query deadline");
    tokio::time::advance(d - tokio::time::Instant::now()).await;
    assert_hold_query_warning(&p.on_deadline());
    assert!(p.turn_over());
    assert_eq!(p.deadline(), None);
    assert_eq!(start.elapsed(), Duration::from_secs(10));
    assert_eq!(Box::new(p).finish().end, Some(TurnEnd::Completed));

    // A query sent when the wait for a steer runs out gets time of its own.
    let mut p = acp_parser_prompting("ses_b7");
    p.feed_line(&acp_chunk("ses_b7", "m1", "done"));
    assert!(p.steer_text("lost steer"));
    let _ = p.feed_line(ACP_PROMPT_DONE);
    let _ = p.feed_line(
        r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
    );
    let drained = p.deadline().expect("steer drain deadline");
    tokio::time::advance(drained - tokio::time::Instant::now()).await;
    let _ = p.on_deadline();
    let queried = p.deadline().expect("hold query deadline after the drain");
    assert_eq!(queried - drained, Duration::from_secs(2));
    tokio::time::advance(queried - drained).await;
    assert_hold_query_warning(&p.on_deadline());
    assert!(p.turn_over());
    assert_eq!(p.unconfirmed_steers(), [0]);
    assert_eq!(Box::new(p).finish().end, Some(TurnEnd::Completed));
}

async fn assert_flush_cap_and_shell_cancel_bounds() {
    let mut p = acp_parser_after_prompt("ses_b4");
    let mut flushes = 0u32;
    while !p.turn_over() {
        let frames = p.take_stdin();
        let last: Value = serde_json::from_str(frames.last().unwrap()).unwrap();
        let id = last["id"].as_u64().unwrap();
        match last["method"].as_str() {
            Some("_session/steering") => {
                let _ = p.feed_line(&format!(
                    r#"{{"jsonrpc":"2.0","id":{id},"result":{{"outcome":"promptRequired","reason":"noRunningTurn"}}}}"#
                ));
            }
            Some("session/prompt") => {
                let is_empty = last["params"]["prompt"].as_array().unwrap().is_empty();
                if is_empty {
                    flushes += 1;
                    let _ = p.feed_line(&format!(
                        r#"{{"jsonrpc":"2.0","id":{id},"result":{{"stopReason":"end_turn","usage":{{"inputTokens":5,"outputTokens":1,"totalTokens":6}}}}}}"#
                    ));
                } else {
                    let _ = p.feed_line(&format!(
                        r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":-32603,"message":"Internal error: {{\"queued\":1,\"owed\":0,\"dropped\":0}}","data":{{"service":"command","errorName":"CommandExecutionError"}}}}}}"#
                    ));
                }
            }
            other => panic!("unexpected settle frame {other:?}"),
        }
    }
    assert_eq!(flushes, 5);
    let outcome = Box::new(p).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.usage.unwrap().input_tokens, 35);

    // 6. Root shell hold is bounded at 630 s; interrupt cancel grace is bounded at 2 s.
    let mut p = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_b5"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_b5","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_b5","update":{"sessionUpdate":"tool_call","toolCallId":"c1","name":"shell","status":"pending","rawInput":{}}}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_b5","update":{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"completed","content":[],"rawOutput":{"metadata":{"status":"running","shellID":"sh_1"}}}}}"#,
    ] {
        let _ = p.feed_line(line);
    }
    assert!(p.background_wait());
    let hold_deadline = p.deadline().expect("630 s root shell hold");
    tokio::time::advance(Duration::from_secs(630)).await;
    assert!(tokio::time::Instant::now() >= hold_deadline);
    let _ = p.on_deadline();
    assert!(!p.background_wait());
    assert_eq!(p.deadline(), None);

    assert!(p.interrupt());
    let cancel_deadline = p.deadline().expect("2 s cancel grace");
    tokio::time::advance(Duration::from_secs(2)).await;
    assert!(tokio::time::Instant::now() >= cancel_deadline);
    let _ = p.on_deadline();
    assert!(p.turn_over());
    assert_eq!(Box::new(p).finish().end, Some(TurnEnd::Interrupted));
}

#[tokio::test(start_paused = true)]
async fn opencode_plugin_faults() {
    // 1. Missing plugin marker -> fails after 5 s naming plugin, input_undelivered = true.
    let mut missing = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_pf1"}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
    ] {
        let _ = missing.feed_line(line);
    }
    tokio::time::advance(Duration::from_secs(5)).await;
    let events = missing.on_deadline();
    assert!(missing.turn_over());
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "error" && l.message.contains("ctx-turn-hold")
    )));
    let out = Box::new(missing).finish();
    assert_eq!(out.end, Some(TurnEnd::Failed));
    assert!(out.input_undelivered);

    // 2. Dead event stream before prompt -> fails naming plugin, input_undelivered = true.
    let mut dead_pre = OpencodeAcpParser::new(&watched_spec(None));
    let mut events = Vec::new();
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_pf2"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_pf2","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0,\"dead\":\"ended\"}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
    ] {
        events.extend(dead_pre.feed_line(line));
    }
    assert!(dead_pre.turn_over());
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "error" && l.message.contains("ctx-turn-hold") && l.message.contains("dead")
    )));
    let out = Box::new(dead_pre).finish();
    assert_eq!(out.end, Some(TurnEnd::Failed));
    assert!(out.input_undelivered);

    // 3. Dead event stream during wait (owed > 0 at settle) -> completes with answer + error log.
    let mut dead_settle = OpencodeAcpParser::new(&watched_spec(None));
    let mut events = Vec::new();
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_pf3"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_pf3","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_pf3","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"answer before loss"}}}}"#,
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":20,"outputTokens":4,"totalTokens":24}}}"#,
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
        r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":1,\"dropped\":0,\"dead\":\"stream closed\"}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
    ] {
        events.extend(dead_settle.feed_line(line));
    }
    assert!(dead_settle.turn_over());
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Log(l) if l.level == "error" && l.message.contains("background result lost")
    )));
    let out = Box::new(dead_settle).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(out.final_text.as_deref(), Some("answer before loss"));
    assert!(!out.input_undelivered);
}

#[test]
fn acp_parsers_bound_their_buffers() {
    let flood_lines: usize = 1_000_000;
    let payload = "x".repeat(128);
    let oc_spec = watched_spec(None);
    let mut grok_spec = watched_spec(None);
    grok_spec.model = "grok-4.5".to_owned();

    std::thread::scope(|scope| {
        let oc_handle = scope.spawn(|| {
            let mut oc = OpencodeAcpParser::new(&oc_spec);
            for line in [
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_flood"}}"#,
                r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_flood","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
                r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
            ] {
                let _ = oc.feed_line(line);
                let _ = oc.take_stdin();
            }
            let oc_chunk = format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"ses_flood","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"{payload}"}}}}}}}}"#
            );
            for _ in 0..flood_lines {
                let _ = oc.feed_stderr_line(&payload);
                let _ = oc.feed_line(&oc_chunk);
            }
            let _ = oc.feed_line(
                r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#,
            );
            let _ = oc.feed_line(
                r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
            );
            let _ = oc.feed_line(
                r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
            );
            let oc_out = Box::new(oc).finish();
            assert_eq!(oc_out.end, Some(TurnEnd::Completed));
            assert!(
                oc_out.final_text.as_deref().unwrap_or("").len() <= 1024 * 1024,
                "opencode ACP delta buffer must be capped"
            );
        });

        let gr_handle = scope.spawn(|| {
            let mut gr = GrokAcpParser::new(&grok_spec);
            let _ = gr.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
            let _ = gr.feed_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"gr_flood"}}"#);
            let _ = gr.take_stdin();
            let gr_chunk = format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"gr_flood","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"{payload}"}}}}}}}}"#
            );
            for _ in 0..flood_lines {
                let _ = gr.feed_stderr_line(&payload);
                let _ = gr.feed_line(&gr_chunk);
            }
            let _ = gr.feed_line(
                r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"gr_flood","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"costUsdTicks":100}}}}"#,
            );
            let gr_out = Box::new(gr).finish();
            assert_eq!(gr_out.end, Some(TurnEnd::Completed));
            assert!(
                gr_out.final_text.as_deref().unwrap_or("").len() <= 1024 * 1024,
                "grok ACP delta buffer must be capped"
            );
        });

        let agy_handle = scope.spawn(|| {
            let mut agy = AntigravityAcpParser::new(&watched_spec(None));
            for line in [
                common_antigravity::initialized(),
                common_antigravity::opened(),
                common_antigravity::configured(),
            ] {
                let _ = agy.feed_line(&line);
                let _ = agy.take_stdin();
            }
            let chunk = common_antigravity::text(1, &payload);
            let logged = format!("E1225 04:11:24 1 errorreport.go:271] {payload}");
            for index in 0..flood_lines {
                let line = if index % 2 == 0 { &payload } else { &logged };
                let _ = agy.feed_stderr_line(line);
                let _ = agy.feed_line(&chunk);
            }
            // One line of the log can be as long as the runner allows.
            let _ = agy.feed_stderr_line(&format!(
                "errorreport.go:271] {}",
                "\u{e9}".repeat(8_000_000)
            ));
            let kept = format!("{agy:?}").len();
            assert!(
                kept < 1024 * 1024 + 2 * 64 * 1024,
                "antigravity keeps 1 MiB of text and 64 KiB of the log, got {kept}"
            );
            let _ = agy.feed_line(&common_antigravity::count(600, 400, 50));
            let _ = agy.feed_line(&common_antigravity::ended("end_turn"));
            let out = Box::new(agy).finish();
            assert_eq!(out.end, Some(TurnEnd::Completed));
            assert!(out.final_text.as_deref().unwrap_or("").len() <= 1024 * 1024);
        });

        oc_handle.join().unwrap();
        gr_handle.join().unwrap();
        agy_handle.join().unwrap();
    });
}

#[test]
fn acp_pre_prompt_eof_and_undrained_prompt_mark_input_undelivered() {
    let mut with_effort = watched_spec(None);
    with_effort.effort = Some("high".to_owned());

    let phases: [(&str, &[&str]); 6] = [
        ("init", &[]),
        (
            "session",
            &[r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#],
        ),
        (
            "configuring_model",
            &[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u1"}}"#,
            ],
        ),
        (
            "configuring_effort",
            &[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u1"}}"#,
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
            ],
        ),
        (
            "waiting_marker",
            &[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u1"}}"#,
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
                r#"{"jsonrpc":"2.0","id":4,"result":{"configOptions":[]}}"#,
            ],
        ),
        (
            "pre_prompt_check",
            &[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u1"}}"#,
                r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_u1","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
                r#"{"jsonrpc":"2.0","id":4,"result":{"configOptions":[]}}"#,
            ],
        ),
    ];

    for (label, lines) in phases {
        let mut parser = OpencodeAcpParser::new(&with_effort);
        for line in lines {
            let _ = parser.feed_line(line);
            let _ = parser.take_stdin();
        }
        let outcome = Box::new(parser).finish();
        assert!(
            outcome.input_undelivered,
            "eof during {label} must set input_undelivered"
        );
    }

    // Main prompt queued in pending_stdin but EOF before take_stdin() drains it.
    let pre_hold_ok = r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#;
    let mut undrained = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u2"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_u2","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
    ] {
        let _ = undrained.feed_line(line);
        let _ = undrained.take_stdin();
    }
    let _ = undrained.feed_line(pre_hold_ok);
    let outcome = Box::new(undrained).finish();
    assert!(
        outcome.input_undelivered,
        "eof before take_stdin drains session/prompt must set input_undelivered"
    );

    // Once take_stdin() drains session/prompt, a subsequent EOF leaves input_undelivered false.
    let mut drained = OpencodeAcpParser::new(&watched_spec(None));
    for line in [
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_u3"}}"#,
        r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_u3","update":{"sessionUpdate":"available_commands_update","availableCommands":[{"name":"ctx-turn-hold","description":"2"}]}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#,
        pre_hold_ok,
    ] {
        let _ = drained.feed_line(line);
        let _ = drained.take_stdin();
    }
    let outcome = Box::new(drained).finish();
    assert!(
        !outcome.input_undelivered,
        "eof after take_stdin drained session/prompt must not set input_undelivered"
    );
}

/// A session keeps the effort of its last turn, also onto another model. A
/// model without efforts answers with no such option.
#[test]
fn an_acp_turn_without_an_effort_resets_the_sessions_own() {
    let holds = |value: &str| {
        json!([
            {"id": "model", "type": "select", "currentValue": MODEL, "options": []},
            {"id": "effort", "type": "select", "currentValue": value,
             "options": [{"value": "high"}, {"value": "default"}]},
        ])
    };
    for (effort, options, sent) in [
        (None, holds("high"), Some("default")),
        (None, holds("default"), None),
        (None, json!([]), None),
        (Some("low"), holds("high"), Some("low")),
    ] {
        let case = format!("{effort:?} on {options}");
        let mut turn = watched_spec(Some("ses_e1"));
        turn.effort = effort.map(str::to_owned);
        let mut parser = OpencodeAcpParser::new(&turn);
        let model = json!({"jsonrpc": "2.0", "id": 3, "result": {"configOptions": options}});
        for line in [
            json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}),
            json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "ses_e1"}}),
        ] {
            let _ = parser.feed_line(&line.to_string());
            let _ = parser.take_stdin();
        }
        let _ = parser.feed_line(&model.to_string());
        let frames: Vec<Value> = parser
            .take_stdin()
            .iter()
            .map(|frame| serde_json::from_str(frame).unwrap())
            .collect();
        let efforts: Vec<&str> = frames
            .iter()
            .filter(|frame| frame["params"]["configId"] == "effort")
            .map(|frame| frame["params"]["value"].as_str().unwrap())
            .collect();
        assert_eq!(efforts, Vec::from_iter(sent), "{case}");
    }
}

fn acp_parser_prompting(sid: &str) -> OpencodeAcpParser {
    acp_parser_with_replay(sid, None)
}

fn acp_parser_with_replay(sid: &str, replay: Option<&str>) -> OpencodeAcpParser {
    let mut p = OpencodeAcpParser::new(&watched_spec(replay.map(|_| sid)));
    p.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    p.take_stdin();
    if let Some(line) = replay {
        p.feed_line(line);
    }
    for line in [
        format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid}"}}}}"#),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
        ),
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
    ] {
        let _ = p.feed_line(&line);
        let _ = p.take_stdin();
    }
    p
}

const ACP_PROMPT_DONE: &str = r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#;
const ACP_BUSY_100: &str = r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32602,"message":"busy"}}"#;
const ACP_IDLE_100: &str =
    r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#;

fn acp_chunk(sid: &str, message_id: &str, text: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"{message_id}","content":{{"type":"text","text":"{text}"}}}}}}}}"#
    )
}

fn final_texts(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::AgentText(t) if t.r#final == Some(true) => Some(t.text.as_str()),
            _ => None,
        })
        .collect()
}

/// A parser whose prompt answered `prompt answer`, with the first busy
/// probe (id 100) sent, and the events so far.
fn acp_parser_settling(sid: &str) -> (OpencodeAcpParser, Vec<Event>) {
    let mut p = acp_parser_prompting(sid);
    let mut events = p.feed_line(&acp_chunk(sid, "m1", "prompt answer"));
    events.extend(p.feed_line(ACP_PROMPT_DONE));
    let _ = p.take_stdin();
    (p, events)
}

#[tokio::test(start_paused = true)]
async fn acp_text_of_a_wake_during_settle_is_logged_as_the_result() {
    let (mut p, mut events) = acp_parser_settling("ses_st1");
    events.extend(p.feed_line(ACP_BUSY_100));
    events.extend(p.feed_line(&acp_chunk("ses_st1", "m2", "wake ")));
    events.extend(p.feed_line(&acp_chunk("ses_st1", "m2", "answer")));
    tokio::time::advance(Duration::from_millis(100)).await;
    events.extend(p.on_deadline());
    events.extend(p.feed_line(
        r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#,
    ));
    events.extend(p.feed_line(r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#));
    assert!(p.turn_over());
    let out = Box::new(p).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(out.final_text.as_deref(), Some("wake answer"));
    assert_eq!(final_texts(&events), ["prompt answer", "wake answer"]);
}

#[tokio::test(start_paused = true)]
async fn acp_wake_that_outlasts_the_settle_budget_keeps_the_prompt_answer() {
    // The budget ends during the pause between two probes, and during a probe.
    for reply_to_last_probe in [true, false] {
        let (mut p, mut events) = acp_parser_settling("ses_st2");
        events.extend(p.feed_line(ACP_BUSY_100));
        events.extend(p.feed_line(&acp_chunk("ses_st2", "m2", "half a sen")));
        if reply_to_last_probe {
            tokio::time::advance(Duration::from_secs(10)).await;
            events.extend(p.on_deadline());
        } else {
            tokio::time::advance(Duration::from_millis(100)).await;
            events.extend(p.on_deadline());
            assert!(!p.turn_over());
            tokio::time::advance(Duration::from_millis(9_900)).await;
            events.extend(p.on_deadline());
        }
        assert!(p.turn_over());
        let out = Box::new(p).finish();
        assert_eq!(out.end, Some(TurnEnd::Completed));
        assert_eq!(out.final_text.as_deref(), Some("prompt answer"));
        assert_eq!(final_texts(&events), ["prompt answer"]);
    }
}

#[tokio::test(start_paused = true)]
async fn acp_ceiling_during_settle_logs_the_text_it_returns() {
    for step in ["probing", "probe wait", "querying"] {
        let (mut p, mut events) = acp_parser_settling("ses_st3");
        match step {
            "probe wait" => events.extend(p.feed_line(ACP_BUSY_100)),
            "querying" => events.extend(p.feed_line(ACP_IDLE_100)),
            _ => {}
        }
        let _ = p.take_stdin();
        events.extend(p.feed_line(&acp_chunk("ses_st3", "m2", "wake answer")));
        assert!(p.answer_waiting(), "{step}");
        let (grace, flushed) = p.on_ceiling().unwrap_or_else(|| panic!("{step}"));
        events.extend(flushed);
        assert_eq!(grace, Duration::ZERO, "{step}");
        assert!(
            p.take_stdin().is_empty(),
            "{step}: nothing is left to cancel"
        );
        let out = Box::new(p).finish();
        assert_eq!(out.end, Some(TurnEnd::Completed), "{step}");
        assert_eq!(out.final_text.as_deref(), Some("wake answer"), "{step}");
        assert_eq!(
            final_texts(&events),
            ["prompt answer", "wake answer"],
            "{step}"
        );
    }
}

#[test]
fn blank_root_text_with_a_live_child_cannot_complete_at_the_ceiling() {
    for blank in ["", "   "] {
        let mut parser = acp_parser_prompting("ses_c1");
        parser.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_c1","childSessionId":"ses_k1","parentSessionId":"ses_c1","depth":1,"title":"kid","type":"status","status":"running"}}"#);
        parser.feed_line(&acp_chunk("ses_c1", "m1", blank));
        assert!(parser.background_wait());
        assert!(!parser.answer_waiting());
        assert!(parser.on_ceiling().is_none());
        assert!(parser.interrupt());
        parser.on_deadline();
        assert_eq!(
            Box::new(parser).finish().stop_cause,
            Some(StopCause::Interrupted)
        );
    }
}

#[test]
fn whitespace_after_a_tool_or_thought_cannot_restore_a_ceiling_answer() {
    for updates in [
        vec![
            json!({"sessionUpdate":"tool_call","toolCallId":"c","name":"read","status":"pending"}),
            json!({"sessionUpdate":"tool_call_update","toolCallId":"c","status":"completed"}),
        ],
        vec![
            json!({"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"thinking"}}),
        ],
    ] {
        let mut parser = acp_parser_prompting("ses_c1");
        parser.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_c1","childSessionId":"ses_k1","parentSessionId":"ses_c1","depth":1,"title":"kid","type":"status","status":"running"}}"#);
        parser.feed_line(&acp_chunk("ses_c1", "m1", "checking"));
        assert!(parser.answer_waiting());
        for update in updates {
            parser.feed_line(
                &json!({"jsonrpc":"2.0","method":"session/update",
                    "params":{"sessionId":"ses_c1","update":update}})
                .to_string(),
            );
        }
        assert!(!parser.answer_waiting());
        parser.feed_line(&acp_chunk("ses_c1", "m2", "   "));
        assert!(parser.background_wait());
        assert!(!parser.answer_waiting());
        assert!(parser.on_ceiling().is_none());
        parser.feed_line(&acp_chunk("ses_c1", "m2", "done"));
        assert!(parser.answer_waiting());
    }
}

#[test]
fn acp_ceiling_emits_final_agent_text_and_handles_settle_flush() {
    // 1. Ceiling during Prompting: on_ceiling returns flushed final AgentText
    // and ignores mid-cancel content/tool updates while accepting usage + cancel reply.
    let mut p = acp_parser_prompting("ses_c1");
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_c1","childSessionId":"ses_k1","parentSessionId":"ses_c1","depth":1,"title":"kid","type":"status","status":"running"}}"#);
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"prompt ceiling reply"}}}}"#);
    assert!(p.answer_waiting());
    let (grace, flushed) = p.on_ceiling().expect("ceiling grace expected");
    assert_eq!(grace, Duration::from_secs(2));
    assert!(
        flushed.iter().any(|e| matches!(
            e,
            Event::AgentText(t) if t.r#final == Some(true) && t.text == "prompt ceiling reply"
        )),
        "on_ceiling must flush final AgentText immediately: {flushed:?}"
    );
    assert!(
        p.take_stdin()
            .iter()
            .any(|f| f.contains(r#""method":"session/cancel""#))
    );
    // Mid-cancel content and tool frames are ignored and must not corrupt final_text.
    assert!(
        p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{"type":"text","text":"mid-cancel noise"}}}}"#)
            .is_empty()
    );
    assert!(
        p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c1","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"late thought"}}}}"#)
            .is_empty()
    );
    assert!(
        p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c1","update":{"sessionUpdate":"tool_call","toolCallId":"late_1","name":"shell","status":"pending","rawInput":{}}}}"#)
            .is_empty()
    );
    // Usage updates and the matching prompt_id cancel reply still apply cleanly.
    assert!(
        p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c1","update":{"sessionUpdate":"usage_update","used":45,"size":1047576,"cost":{"amount":0.02,"currency":"USD"}}}}"#)
            .is_empty()
    );
    let cancel_events = p.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":40,"outputTokens":5,"totalTokens":45}}}"#);
    assert!(
        cancel_events.is_empty(),
        "final AgentText was already emitted by on_ceiling: {cancel_events:?}"
    );
    let out = Box::new(p).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(out.final_text.as_deref(), Some("prompt ceiling reply"));
    assert_eq!(out.usage.unwrap().input_tokens, 40);

    // 2. Ceiling during SettleStep::Flushing: on_ceiling flushes final AgentText,
    // sends session/cancel, and folds flush usage when cancel reply arrives.
    let mut pf = acp_parser_prompting("ses_c2");
    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c2","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"initial reply"}}}}"#);
    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"totalTokens":110}}}"#);
    let _ = pf.take_stdin();
    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#);
    let _ = pf.take_stdin();
    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":1,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#);
    let flush_frames = pf.take_stdin();
    let flush_req: Value = serde_json::from_str(flush_frames.last().unwrap()).unwrap();
    let flush_id = flush_req["id"].as_u64().unwrap();
    assert_eq!(flush_req["method"], "session/prompt");

    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_c2","childSessionId":"ses_k2","parentSessionId":"ses_c2","depth":1,"title":"kid","type":"status","status":"running"}}"#);
    let _ = pf.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_c2","update":{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{"type":"text","text":"flush ceiling reply"}}}}"#);
    assert!(pf.answer_waiting());
    let (grace, flushed) = pf.on_ceiling().expect("flush ceiling grace expected");
    assert_eq!(grace, Duration::from_secs(2));
    assert!(
        flushed.iter().any(|e| matches!(
            e,
            Event::AgentText(t) if t.r#final == Some(true) && t.text == "flush ceiling reply"
        )),
        "flush on_ceiling must emit final AgentText: {flushed:?}"
    );
    assert!(
        pf.take_stdin()
            .iter()
            .any(|f| f.contains(r#""method":"session/cancel""#))
    );
    let cancel_events = pf.feed_line(&format!(
        r#"{{"jsonrpc":"2.0","id":{flush_id},"result":{{"stopReason":"cancelled","usage":{{"inputTokens":50,"outputTokens":5,"totalTokens":55}}}}}}"#
    ));
    assert!(cancel_events.is_empty());
    let out = Box::new(pf).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(out.final_text.as_deref(), Some("flush ceiling reply"));
    assert_eq!(out.usage.unwrap().input_tokens, 150);
}

#[test]
fn acp_retry_null_keeps_pending_retry_until_progress() {
    let cases = [
        (
            "429",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_rn","update":{"sessionUpdate":"session_info_update","_meta":{"opencode/retry":{"attempt":2,"nextRetryAt":"2026-12-25T03:39:04.864Z","error":{"type":"provider.rate-limit","message":"rate limited","status":429}}}}}}"#,
            true,
        ),
        (
            "503",
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_rn","update":{"sessionUpdate":"session_info_update","_meta":{"opencode/retry":{"attempt":2,"nextRetryAt":"2026-12-25T03:39:04.864Z","error":{"type":"provider.internal","message":"unavailable","status":503}}}}}}"#,
            false,
        ),
    ];
    for (label, retry_line, expect_limit) in cases {
        let mut p = acp_parser_prompting("ses_rn");
        let _ = p.feed_line(retry_line);
        let null_events = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_rn","update":{"sessionUpdate":"session_info_update","_meta":{"opencode/retry":null}}}}"#);
        assert!(null_events.is_empty(), "{label}: retry null must be silent");
        let out = Box::new(p).finish();
        if expect_limit {
            assert!(
                out.rate_limit.is_some() && out.overload.is_none(),
                "{label}: retry null before EOF must preserve rate_limit: {out:?}"
            );
        } else {
            assert!(
                out.overload.is_some() && out.rate_limit.is_none(),
                "{label}: retry null before EOF must preserve overload: {out:?}"
            );
        }
    }
}

#[test]
fn acp_answer_waiting_tracks_injected_steer_and_settling_phases() {
    // 1. Accepted steer during background wait clears answer_waiting until the model replies.
    let mut p = acp_parser_prompting("ses_aw1");
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_aw1","childSessionId":"ses_k1","parentSessionId":"ses_aw1","depth":1,"title":"kid","type":"status","status":"running"}}"#);
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_aw1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"waiting"}}}}"#);
    assert!(p.answer_waiting());
    assert!(p.steer_text("change course"));
    let _ = p.take_stdin();
    assert!(
        !p.answer_waiting(),
        "in-flight steer must clear answer_waiting"
    );
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#);
    assert!(
        !p.answer_waiting(),
        "accepted steer must keep answer_waiting false until answered"
    );
    assert!(
        p.on_ceiling().is_none(),
        "ceiling during unanswered steer must not trigger answer_waiting cancel grace"
    );
    let _ = p.feed_line(&acp_chunk("ses_aw1", "m1", " for the kid"));
    assert!(
        !p.answer_waiting(),
        "the rest of a message begun before the steer must not answer it"
    );
    let _ = p.feed_line(&acp_chunk("ses_aw1", "m2", "steered answer"));
    assert!(
        p.answer_waiting(),
        "new root text chunk after injected steer restores answer_waiting"
    );

    // 2. Post-prompt Settling (Probing, ProbeWait, Querying) reports answer_waiting == true
    // when final_text is present and no steer is unanswered or in flight.
    let mut s = acp_parser_prompting("ses_aw2");
    let _ = s.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_aw2","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"done"}}}}"#);
    let _ = s.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#);
    let _ = s.take_stdin();
    assert!(
        s.answer_waiting(),
        "Settling::Probing with final_text must report answer_waiting"
    );
    let _ = s.feed_line(r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32602,"message":"busy"}}"#);
    assert!(
        s.answer_waiting(),
        "Settling::ProbeWait with final_text must report answer_waiting"
    );
    let _ = s.on_deadline();
    let _ = s.take_stdin();
    let _ = s.feed_line(r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#);
    let _ = s.take_stdin();
    assert!(
        s.answer_waiting(),
        "Settling::Querying with final_text must report answer_waiting"
    );
    assert_eq!(
        s.on_ceiling(),
        Some((Duration::ZERO, Vec::new())),
        "no active prompt to cancel during Settling::Querying"
    );
    assert!(s.take_stdin().is_empty());
}

#[test]
fn acp_message_that_was_thinking_at_the_steer_does_not_answer_it() {
    let sid = "ses_aw3";
    let mut p = acp_parser_prompting(sid);
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"ses_aw3","childSessionId":"ses_k1","parentSessionId":"ses_aw3","depth":1,"title":"kid","type":"status","status":"running"}}"#);
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_aw3","update":{"sessionUpdate":"agent_thought_chunk","messageId":"m1:reasoning:0","content":{"type":"text","text":"hm"}}}}"#);
    assert!(p.steer_text("change course"));
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#);
    let _ = p.feed_line(&acp_chunk(sid, "m1", "waiting"));
    assert!(!p.answer_waiting(), "m1 began before the steer");
    let _ = p.feed_line(&acp_chunk(sid, "m2", "steered answer"));
    assert!(p.answer_waiting());
}

#[test]
fn acp_resume_is_lost_only_when_the_session_is_not_found() {
    let path = common_turn::fixture_path("opencode", "lookups/acp.jsonl");
    let mut lost = Vec::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let case = record["case"].as_str().unwrap().to_owned();
        let mut p = OpencodeAcpParser::new(&watched_spec(Some("ses_old")));
        for frame in record["stream"].as_array().unwrap() {
            let _ = p.feed_line(&frame.to_string());
        }
        let out = Box::new(p).finish();
        assert_eq!(out.end, Some(TurnEnd::Failed), "{case}");
        assert!(out.input_undelivered, "{case}");
        if out.lost_session {
            lost.push(case);
        }
    }
    assert_eq!(lost, ["unknown", "deleted"]);
}

/// The turn plugin waits for background work inside the engine, against an
/// event stream that can trail it. The harness drives the shipped file
/// through those races on a virtual clock.
#[test]
#[ignore = "requires node 24 on PATH, which the dev shell does not have"]
fn the_turn_plugin_survives_its_event_races() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = std::process::Command::new("node")
        .arg(common_turn::fixture_path("opencode", "plugin_harness.mjs"))
        .arg(root.join("../ctx-adapters/src/opencode_plugin/index.js"))
        .output()
        .expect("node runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}{stderr}");
    assert_eq!(
        stdout.lines().filter(|l| l.starts_with("ok ")).count(),
        6,
        "{stdout}"
    );
}

#[test]
fn run_retry_clears_background_wait_and_surfaces_limit_or_overload() {
    let cases = [
        (
            "429",
            r#"{"type":"retry","timestamp":4,"sessionID":"ses_r1","attempt":1,"nextRetryAt":100,"error":{"type":"provider.rate-limit","message":"limited","status":429}}"#,
            true,
        ),
        (
            "503",
            r#"{"type":"retry","timestamp":4,"sessionID":"ses_r1","attempt":1,"nextRetryAt":100,"error":{"type":"provider.internal","message":"unavailable","status":503}}"#,
            false,
        ),
    ];
    for (label, retry_line, expect_limit) in cases {
        let mut p = OpencodeParser::default();
        let _ = p.feed_line(r#"{"type":"step_start","timestamp":1,"sessionID":"ses_r1","part":{"id":"p1","type":"step-start"}}"#);
        let _ = p.feed_line(r#"{"type":"text","timestamp":2,"sessionID":"ses_r1","part":{"id":"p2","type":"text","text":"waiting"}}"#);
        let _ = p.feed_line(r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_r1","part":{"id":"p3","type":"step-finish","reason":"stop","cost":0.001,"tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}}}}"#);
        assert!(p.background_wait(), "{label}");
        assert!(p.answer_waiting(), "{label}");

        let _ = p.feed_line(retry_line);
        assert!(
            !p.background_wait(),
            "{label}: retry after step_finish(stop) must clear WaitingBackground"
        );
        assert!(
            !p.answer_waiting(),
            "{label}: retry after step_finish(stop) must clear answer_waiting"
        );
        let out = Box::new(p).finish();
        assert_eq!(out.end, None, "{label}: retry must clear prior Completed");
        if expect_limit {
            assert!(out.rate_limit.is_some(), "{label}: {out:?}");
            assert!(out.overload.is_none(), "{label}: {out:?}");
        } else {
            assert!(out.overload.is_some(), "{label}: {out:?}");
            assert!(out.rate_limit.is_none(), "{label}: {out:?}");
        }
    }
}

#[test]
fn acp_settle_waits_for_inflight_steer_and_bounds_on_deadline() {
    // 1. session/prompt (id 6) returns before in-flight _session/steering (id 100).
    let mut p = acp_parser_prompting("ses_ds1");
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_ds1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"initial"}}}}"#);
    assert!(p.steer_text("late steer"));
    let steer_frames = p.take_stdin();
    let steer_req: Value = serde_json::from_str(&steer_frames[0]).unwrap();
    assert_eq!(steer_req["id"], 100);
    assert_eq!(steer_req["method"], "_session/steering");

    // Prompt finishes before id 100 responds; busy probe (id 101) arrives first.
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":20,"outputTokens":4,"totalTokens":24}}}"#);
    let probe_frames = p.take_stdin();
    let probe_req: Value = serde_json::from_str(&probe_frames[0]).unwrap();
    assert_eq!(probe_req["id"], 101);
    assert_eq!(probe_req["method"], "_session/steering");

    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#);
    assert!(
        p.take_stdin().is_empty(),
        "hold_query must wait while id 100 is still in flight"
    );
    assert!(!p.turn_over());
    assert!(
        !p.answer_waiting(),
        "DrainingSteers must return false from answer_waiting"
    );
    assert!(
        p.deadline().is_some(),
        "DrainingSteers must be bounded by the settle deadline"
    );

    // Late id 100 arrives as injected -> immediately sends hold_query (id 102).
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#);
    assert!(
        !p.answer_waiting(),
        "injected steer awaiting flush must keep answer_waiting false during Querying"
    );
    let query_frames = p.take_stdin();
    assert_eq!(query_frames.len(), 1);
    let query_req: Value = serde_json::from_str(&query_frames[0]).unwrap();
    assert_eq!(query_req["id"], 102);
    assert_eq!(query_req["method"], "session/prompt");

    // hold_query reports queued: 1 -> parser sends empty flush prompt (id 103).
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32603,"message":"Internal error: {\"queued\":1,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#);
    let flush_frames = p.take_stdin();
    let flush_req: Value = serde_json::from_str(&flush_frames[0]).unwrap();
    assert_eq!(flush_req["id"], 103);
    assert_eq!(flush_req["params"]["prompt"], json!([]));

    // Flush completes and settle finishes cleanly with steer confirmed.
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_ds1","update":{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{"type":"text","text":"after steer"}}}}"#);
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":103,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":3,"totalTokens":13}}}"#);
    let _ = p.take_stdin();
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":104,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#);
    let _ = p.take_stdin();
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","id":105,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#);
    assert!(p.turn_over());
    assert!(p.unconfirmed_steers().is_empty());
    let out = Box::new(p).finish();
    assert_eq!(out.end, Some(TurnEnd::Completed));
    assert_eq!(out.final_text.as_deref(), Some("after steer"));

    // 2. Boundedness: if id 100 never replies, on_deadline advances out of DrainingSteers.
    let mut b = acp_parser_prompting("ses_ds2");
    let _ = b.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_ds2","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"initial"}}}}"#);
    assert!(b.steer_text("lost steer"));
    let _ = b.take_stdin();
    let _ = b.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#);
    let _ = b.take_stdin();
    let _ = b.feed_line(r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#);
    assert!(b.take_stdin().is_empty());
    assert!(b.deadline().is_some());

    // Simulate settle deadline expiry: parser proceeds to hold_query and completes.
    let _ = b.on_deadline();
    let query_frames = b.take_stdin();
    assert_eq!(query_frames.len(), 1);
    let query_req: Value = serde_json::from_str(&query_frames[0]).unwrap();
    assert_eq!(query_req["id"], 102);
    let _ = b.feed_line(r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#);
    assert!(b.turn_over());
    assert_eq!(b.unconfirmed_steers(), [0]);
}

/// A turn that owes a carry.
fn carrying(engine_session: Option<&str>) -> TurnSpec {
    let mut t = spec(engine_session);
    t.carry = Some(TurnCarry {
        text: "what happened meanwhile".to_owned(),
        send: "go on".to_owned(),
    });
    t
}

#[test]
fn a_resumed_run_reports_its_carry_at_the_first_record_of_its_own() {
    let record = r#"{"type":"step_start","timestamp":1,"sessionID":"ses_1","part":{}}"#;
    let mut parser = OpencodeParser::new(&carrying(Some("ses_1")));
    assert!(parser.reports_carry());
    // The lookup ahead of `run` can still refuse.
    let _ = parser.feed_stderr_line("some warning");
    assert_eq!(parser.take_carry_delivery(), None);
    let _ = parser.feed_line(record);
    assert_eq!(parser.take_carry_delivery(), Some(CarryDelivery::Prompt));
    let _ = parser.feed_line(record);
    assert_eq!(parser.take_carry_delivery(), None, "reported once");

    // An error ahead of any session is no delivery.
    let mut refused = OpencodeParser::new(&carrying(Some("ses_1")));
    let _ = refused.feed_line(r#"{"type":"error","timestamp":1,"sessionID":"","error":{}}"#);
    assert_eq!(refused.take_carry_delivery(), None);

    // A new conversation has the prompt on stdin from the start, and a turn
    // without a carry has nothing to report.
    assert!(!OpencodeParser::new(&carrying(None)).reports_carry());
    assert!(!OpencodeParser::new(&spec(Some("ses_1"))).reports_carry());
}

#[test]
fn an_acp_turn_without_a_carry_reports_none() {
    assert!(OpencodeAcpParser::new(&carrying(None)).reports_carry());
    assert!(OpencodeAcpParser::new(&carrying(Some("ses_1"))).reports_carry());
    assert!(!OpencodeAcpParser::new(&spec(None)).reports_carry());
}

fn write_fake_lookup_opencode(dir: &Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let fake_bin = dir.join("fake-opencode");
    std::fs::write(
        &fake_bin,
        r#"#!/bin/sh
if [ "$1" = "--standalone" ] && [ "$2" = "api" ] && [ "$3" = "session.get" ]; then
  cat > "$CAPTURE_LOOKUP_STDIN"
  case "$FAKE_MODE" in
    not_found)
      printf '%s\n' '{"_tag":"SessionNotFoundError","message":"missing"}' >&2
      exit 1
      ;;
    other_fail)
      printf '%s\n' 'database locked' >&2
      printf '%s\n' 'CTX_OPENCODE_SESSION_NOT_FOUND' >&2
      exit 23
      ;;
    ok)
      printf '%s\n' '{"id":"ok"}'
      exit 0
      ;;
  esac
fi
printf '%s\n' "$$" > "$CAPTURE_PID"
printf '%s\n' "$@" > "$CAPTURE_ARGS"
cat > "$CAPTURE_STDIN"
exit 0
"#,
    )
    .unwrap();
    let mut perms = std::fs::metadata(&fake_bin).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&fake_bin, perms).unwrap();
    fake_bin
}

#[test]
fn resume_lookup_wrapper_executes_through_sh() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let stored = "ses_8f2c1b8e6d0f4a4e";
    let argv = sandbox_exec(OpencodeEngine::new().turn_command(&spec(Some(stored)))).argv;
    assert_eq!(argv[0], "sh");
    assert_eq!(argv[1], "-c");

    let dir = tempfile::tempdir().unwrap();
    let fake_bin = write_fake_lookup_opencode(dir.path());
    let capture_stdin = dir.path().join("run-stdin.bin");
    let capture_args = dir.path().join("run-args.txt");
    let capture_pid = dir.path().join("run-pid.txt");
    let capture_lookup_stdin = dir.path().join("lookup-stdin.bin");

    let run_case = |mode: &str, stdin_bytes: &[u8]| {
        let mut sh_args = argv[1..].to_vec();
        sh_args[3] = fake_bin.to_string_lossy().into_owned();
        let mut child = Command::new("/bin/sh")
            .args(&sh_args)
            .env("FAKE_MODE", mode)
            .env("CAPTURE_STDIN", &capture_stdin)
            .env("CAPTURE_ARGS", &capture_args)
            .env("CAPTURE_PID", &capture_pid)
            .env("CAPTURE_LOOKUP_STDIN", &capture_lookup_stdin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let child_pid = child.id();
        let written = child.stdin.take().unwrap().write_all(stdin_bytes);
        if let Err(error) = written {
            // A lookup that refuses exits without reading the prompt.
            let refused = mode != "ok" && error.kind() == std::io::ErrorKind::BrokenPipe;
            assert!(refused, "{mode}: {error}");
        }
        let output = child.wait_with_output().unwrap();
        (child_pid, output)
    };

    // (a) SessionNotFoundError -> exit 66 + CTX_OPENCODE_SESSION_NOT_FOUND.
    let (_, not_found) = run_case("not_found", b"prompt");
    assert_eq!(not_found.status.code(), Some(66));
    assert!(not_found.stdout.is_empty());
    let stderr = String::from_utf8(not_found.stderr).unwrap();
    assert_eq!(stderr.trim(), "CTX_OPENCODE_SESSION_NOT_FOUND");
    let mut p_nf = OpencodeParser::default();
    for line in stderr.lines() {
        let _ = p_nf.feed_stderr_line(line);
    }
    let out_nf = Box::new(p_nf).finish();
    assert!(out_nf.lost_session && out_nf.input_undelivered);

    // (b) Non-not-found failure with trailing CTX_OPENCODE_SESSION_NOT_FOUND in output:
    // original exit code + CTX_OPENCODE_LOOKUP_FAILED first -> parser keeps Failed, not NotFound.
    let (_, other_fail) = run_case("other_fail", b"prompt");
    assert_eq!(other_fail.status.code(), Some(23));
    assert!(other_fail.stdout.is_empty());
    let stderr = String::from_utf8(other_fail.stderr).unwrap();
    let stderr_lines: Vec<&str> = stderr.lines().collect();
    assert_eq!(stderr_lines[0], "CTX_OPENCODE_LOOKUP_FAILED");
    assert!(stderr_lines.contains(&"CTX_OPENCODE_SESSION_NOT_FOUND"));
    let mut p_fail = OpencodeParser::default();
    for line in &stderr_lines {
        let _ = p_fail.feed_stderr_line(line);
    }
    let out_fail = Box::new(p_fail).finish();
    assert!(
        !out_fail.lost_session && out_fail.input_undelivered,
        "first lookup marker must stay authoritative: {out_fail:?}"
    );

    // (c) Lookup success -> exec replaces shell PID, lookup gets /dev/null,
    // and run receives exact args + byte-exact stdin (quotes, newlines, UTF-8).
    let payload = "café 'single' \"double\" $HOME `id`\nline 2\n\0";
    let (sh_pid, ok_out) = run_case("ok", payload.as_bytes());
    assert_eq!(ok_out.status.code(), Some(0));
    assert!(ok_out.stdout.is_empty());
    assert!(ok_out.stderr.is_empty());
    let recorded_pid: u32 = std::fs::read_to_string(&capture_pid)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(
        recorded_pid, sh_pid,
        "wrapper must exec into opencode without forking"
    );
    assert!(
        std::fs::read(&capture_lookup_stdin).unwrap().is_empty(),
        "lookup must read from /dev/null"
    );
    assert_eq!(
        std::fs::read(&capture_stdin).unwrap(),
        payload.as_bytes(),
        "run must receive byte-exact stdin"
    );
    let recorded_args: Vec<String> = std::fs::read_to_string(&capture_args)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(recorded_args, argv[6..]);
}

#[test]
fn tool_failure_errors_scrub_provider_bodies_and_credentials() {
    let raw_secret = r#"upstream failed Authorization: Bearer sk-or-v1-secret-token-999 body: {"error":{"message":"bad key","code":401,"secret":"leaked-body"}}"#;

    // 1. opencode run: tool_use with status == "error".
    let mut run_p = OpencodeParser::default();
    let run_line = json!({
        "type": "tool_use",
        "timestamp": 1,
        "sessionID": "ses_scrub_run",
        "part": {
            "id": "call_1",
            "callID": "call_1",
            "type": "tool",
            "tool": "subagent",
            "state": {
                "status": "error",
                "input": {"prompt": "hi"},
                "error": raw_secret,
            }
        }
    })
    .to_string();
    let run_events = run_p.feed_line(&run_line);
    let run_err = run_events
        .iter()
        .find_map(|e| match e {
            Event::ToolFinished(f) if !f.ok => f.error.as_deref(),
            _ => None,
        })
        .expect("run ToolFinished error expected");
    assert!(
        !run_err.contains("sk-or-v1-secret-token-999") && !run_err.contains("leaked-body"),
        "run tool error must scrub credentials and bodies: {run_err}"
    );

    // 2. opencode acp: tool_call_update with status == "failed" (both content text and rawOutput.error).
    let mut acp_p = acp_parser_prompting("ses_scrub_acp");
    let _ = acp_p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_scrub_acp","update":{"sessionUpdate":"tool_call","toolCallId":"c1","name":"webfetch","status":"pending","rawInput":{}}}}"#);
    let acp_content_fail = json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "ses_scrub_acp",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c1",
                "status": "failed",
                "content": [{"type": "content", "content": {"type": "text", "text": raw_secret}}]
            }
        }
    })
    .to_string();
    let acp_events_1 = acp_p.feed_line(&acp_content_fail);
    let acp_err_1 = acp_events_1
        .iter()
        .find_map(|e| match e {
            Event::ToolFinished(f) if !f.ok => f.error.as_deref(),
            _ => None,
        })
        .expect("acp content ToolFinished error expected");
    assert!(
        !acp_err_1.contains("sk-or-v1-secret-token-999") && !acp_err_1.contains("leaked-body"),
        "acp content tool error must scrub credentials and bodies: {acp_err_1}"
    );

    let _ = acp_p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_scrub_acp","update":{"sessionUpdate":"tool_call","toolCallId":"c2","name":"subagent","status":"pending","rawInput":{}}}}"#);
    let acp_raw_fail = json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "ses_scrub_acp",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c2",
                "status": "failed",
                "rawOutput": {"error": raw_secret}
            }
        }
    })
    .to_string();
    let acp_events_2 = acp_p.feed_line(&acp_raw_fail);
    let acp_err_2 = acp_events_2
        .iter()
        .find_map(|e| match e {
            Event::ToolFinished(f) if !f.ok => f.error.as_deref(),
            _ => None,
        })
        .expect("acp rawOutput ToolFinished error expected");
    assert!(
        !acp_err_2.contains("sk-or-v1-secret-token-999") && !acp_err_2.contains("leaked-body"),
        "acp rawOutput tool error must scrub credentials and bodies: {acp_err_2}"
    );
}

#[test]
fn acp_cancelling_ignores_unrelated_response_ids() {
    let mut p = acp_parser_prompting("ses_canc");
    let _ = p.feed_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"ses_canc","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"partial"}}}}"#);
    assert!(p.interrupt());
    let _ = p.take_stdin();
    assert!(!p.turn_over());

    // Unrelated response id during Cancelling must be ignored (no settlement, no usage).
    let stray = p.feed_line(r#"{"jsonrpc":"2.0","id":999,"result":{"stopReason":"end_turn","usage":{"inputTokens":999,"outputTokens":99,"totalTokens":1098}}}"#);
    assert!(stray.is_empty());
    assert!(!p.turn_over());

    // Matching prompt_id (6) folds usage and settles Interrupted.
    let events = p.feed_line(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":30,"outputTokens":5,"totalTokens":35}}}"#);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentText(t) if t.r#final == Some(true) && t.text == "partial"
    )));
    assert!(p.turn_over());
    let out = Box::new(p).finish();
    assert_eq!(out.end, Some(TurnEnd::Interrupted));
    assert_eq!(out.usage.unwrap().input_tokens, 30);
}

#[test]
fn explicit_stops_survive_acp_cancellation() {
    for ceiling in [false, true] {
        for (reason, cause) in [
            ("refusal", StopCause::Refusal),
            ("max_tokens", StopCause::OutputLimit),
            ("max_turn_requests", StopCause::MaxTurns),
            ("other", StopCause::Unknown),
        ] {
            let mut parser = acp_parser_prompting("s");
            parser.feed_line(r#"{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{"rootSessionId":"s","childSessionId":"kid","parentSessionId":"s","depth":1,"title":"kid","type":"status","status":"running"}}"#);
            parser.feed_line(&acp_chunk("s", "m", "answer"));
            if ceiling {
                parser.on_ceiling().unwrap();
            } else {
                assert!(parser.interrupt());
            }
            parser.feed_line(&ACP_PROMPT_DONE.replace("end_turn", reason));
            let out = Box::new(parser).finish();
            assert_eq!(
                (out.end, out.stop_cause),
                (Some(TurnEnd::Failed), Some(cause))
            );
        }
    }
}
