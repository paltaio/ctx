//! The opencode adapter seam: turn exec construction, the inline
//! `OPENCODE_CONFIG_CONTENT` config, the session-owned prologue file,
//! the env-kind auth surface, and stream normalization over captured
//! CLI streams.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::BTreeMap;
use std::path::Path;

use ctx::config::EngineSettingsConfig;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, ExecSpec, ForkPrefix, LoginCtx, LoginInputs,
    LoginSink, ProfileAuth, SteerAdvert, TurnEnd, TurnOutcome, TurnParser, TurnSpec,
};
use ctx::kits::{KitManifest, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::wire::Event;
use ctx_adapters::opencode::{OpencodeEngine, OpencodeParser, OpencodeSettings};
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

/// The full `[engines.opencode.settings]` surface, every key set.
fn full_settings() -> EngineSettingsConfig {
    EngineSettingsConfig {
        deny: Some(vec!["webfetch".to_owned(), "todowrite".to_owned()]),
        disable_bundled_skills: true,
        disable_workflows: true,
        compaction_auto: Some(false),
        compaction_prune: Some(true),
        compaction_tail_turns: Some(3),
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
        "--thinking",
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
        "--thinking",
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
        "--thinking",
        "--variant",
        "high",
        "--session",
        "ses_1",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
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
        "--format",
        "json",
        "--auto",
        "-m",
        MODEL,
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());
    assert_eq!(
        config_of(&env),
        serde_json::json!({
            "share": "disabled",
            "autoupdate": false,
            "small_model": MODEL,
        }),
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
fn the_settings_surface_renders_into_the_inline_config() {
    let engine = OpencodeEngine::new()
        .with_settings(OpencodeSettings::from_config(&full_settings()).unwrap());
    let config = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    assert_eq!(
        config,
        serde_json::json!({
            "share": "disabled",
            "autoupdate": false,
            "small_model": MODEL,
            "tools": {"skill": false, "task": false, "todowrite": false, "webfetch": false},
            "compaction": {
                "auto": false,
                "preserve_recent_tokens": 1000,
                "prune": true,
                "reserved": 2000,
                "tail_turns": 3
            },
            "subagent_depth": 2,
            "tool_output": {"max_bytes": 65536, "max_lines": 200},
            "shell": "/bin/dash",
            "snapshot": false,
        })
    );
}

#[test]
fn an_empty_settings_table_leaves_the_inline_config_unchanged() {
    let engine = OpencodeEngine::new().with_settings(OpencodeSettings::default());
    let config = config_of(&sandbox_exec(engine.turn_command(&spec(None))).env);
    assert_eq!(
        config,
        serde_json::json!({
            "share": "disabled",
            "autoupdate": false,
            "small_model": MODEL,
        })
    );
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
    assert_eq!(
        rendered["tools"],
        serde_json::json!({"grep": false, "task": false}),
        "deny naming task plus disable_workflows is one entry, and duplicates collapse"
    );
    assert_eq!(
        rendered.as_object().unwrap().len(),
        4,
        "the three contract keys plus tools: {rendered}"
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
        5,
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
    assert_eq!(engine.input_cap(), None);
    assert_eq!(engine.shell_ceiling_s(120), None);
}

#[test]
fn the_adapter_declares_cost_reporting() {
    assert!(OpencodeEngine::new().reports_cost());
}

#[test]
fn the_advert_carries_no_steer_channel_on_either_kind() {
    let engine = OpencodeEngine::new();
    assert_eq!(engine.steer_advert(), SteerAdvert::default());
    assert_eq!(engine.turn_steer(&spec(None)), SteerAdvert::default());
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
fn a_bad_model_fails_the_turn_with_the_opaque_ref() {
    let (events, outcome) = parse_fixture("error-bad-model.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "opencode turn failed: UnknownError: Unexpected server error. \
         Check server logs for details. (ref err_2bf729cf)"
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
fn a_bad_key_fails_the_turn_without_the_provider_header_blob() {
    let (events, outcome) = parse_fixture("error-bad-key.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    // Exact equality proves responseHeaders/responseBody never reach
    // the typed event.
    assert_eq!(
        log.message,
        "opencode turn failed: APIError: User not found. (status 401, retryable false)"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.usage, None);
    assert_eq!(outcome.rate_limit, None, "only status 429 is a rate limit");
}

#[test]
fn a_429_error_flags_the_rate_limit_and_still_fails_the_turn() {
    // Synthetic stream: no live 429 was ever elicited, so the line is
    // the captured 401 envelope with rate-limit field values.
    let (events, outcome) = parse_fixture("error-rate-limit-synthetic.jsonl");

    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(log.level, "error");
    assert_eq!(
        log.message,
        "opencode turn failed: APIError: Rate limit exceeded (status 429, retryable true)"
    );

    assert_eq!(
        outcome.end,
        Some(TurnEnd::Failed),
        "the signal never reclassifies the turn"
    );
    let signal = outcome.rate_limit.expect("status 429 is the signal");
    assert_eq!(
        signal.reset_unix, None,
        "the typed event carries no reset time"
    );
    assert!(signal.detail.contains("status 429"), "{}", signal.detail);
    assert_eq!(outcome.overload, None, "a 429 is never an overload");
    assert!(!outcome.lost_session);
}

#[test]
fn an_overloaded_or_at_capacity_error_flags_the_overload() {
    // Synthetic streams: the captured 401 envelope of error-bad-key.jsonl
    // with a 529 "Overloaded" payload, and with the statusless retryable
    // payload of a provider stream error whose message carries the
    // engine's at-capacity retry wording.
    for (name, detail) in [
        (
            "error-overloaded-synthetic.jsonl",
            "opencode turn failed: APIError: Overloaded (status 529, retryable true)",
        ),
        (
            "error-at-capacity-synthetic.jsonl",
            "opencode turn failed: APIError: Provider is currently at capacity. \
             Please try again later. (retryable true)",
        ),
    ] {
        let (_, outcome) = parse_fixture(name);
        assert_eq!(outcome.end, Some(TurnEnd::Failed));
        assert_eq!(outcome.rate_limit, None);
        let signal = outcome
            .overload
            .expect("the capacity failure is the signal");
        assert_eq!(signal.detail, detail);
    }
}

#[test]
fn a_retryable_network_error_without_a_status_is_not_an_overload() {
    // The network-unreachable shape opencode 1.18.18 reports once its
    // provider retries run out.
    let mut parser = OpencodeParser::default();
    let line = r#"{"type":"error","timestamp":1,"sessionID":"ses_1","error":{"name":"APIError","data":{"message":"Cannot connect to API: Unable to connect. Is the computer able to access the url?","isRetryable":true,"metadata":{"url":"https://openrouter.ai/api/v1/chat/completions"}}}}"#;
    let _ = parser.feed_line(line);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.overload, None);
}

#[test]
fn a_retryable_5xx_error_is_not_a_rate_limit() {
    let mut parser = OpencodeParser::default();
    let line = r#"{"type":"error","timestamp":1,"sessionID":"ses_1","error":{"name":"APIError","data":{"message":"Internal server error","statusCode":500,"isRetryable":true}}}"#;
    let _ = parser.feed_line(line);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(
        outcome.rate_limit, None,
        "neither 5xx nor isRetryable alone classifies"
    );
}

#[test]
fn a_failed_resume_flags_lost_session_from_stderr_alone() {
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
    assert_eq!(log.message, "opencode stderr: Error: Session not found");

    let outcome = Box::new(parser).finish();
    assert!(outcome.lost_session);
    assert_eq!(
        outcome.engine_session, None,
        "a failed resume writes no stdout event"
    );
    assert_eq!(outcome.end, None, "the exit code carries the failure");
}

#[test]
fn the_not_found_text_never_counts_once_owned_output_exists() {
    let owned = r#"{"type":"step_start","timestamp":1,"sessionID":"ses_1","part":{"type":"step-start","sessionID":"ses_1"}}"#;
    let stderr = "\u{1b}[91m\u{1b}[1mError: \u{1b}[0mSession not found";

    // Either ordering of the streams leaves the flag unset.
    let mut parser = OpencodeParser::default();
    let _ = parser.feed_line(owned);
    let _ = parser.feed_stderr_line(stderr);
    assert!(!Box::new(parser).finish().lost_session);

    let mut parser = OpencodeParser::default();
    let _ = parser.feed_stderr_line(stderr);
    let _ = parser.feed_line(owned);
    assert!(!Box::new(parser).finish().lost_session);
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
fn the_permission_stall_classifies_completed_with_the_denial_on_the_wire() {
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

    assert_eq!(
        outcome.end,
        Some(TurnEnd::Completed),
        "the engine ended the turn by its own decision; the denial rides the tool error"
    );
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
