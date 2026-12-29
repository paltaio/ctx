//! The claude adapter seam: turn exec construction, stream-json
//! normalization over captured CLI streams, credential-file auth
//! status, and the scripted login flow.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::Path;
use std::time::Duration;

use ctx::config::EngineSettingsConfig;
use ctx::engine::claude::{ClaudeEngine, ClaudeParser, ClaudeSettings, is_uuid, run_login_flow};
use ctx::engine::{
    AccountInfo, Compaction, Engine, EngineError, NativeEnd, NativeOp, PermissionHook, ProfileAuth,
    SteerClass, StopCause, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage,
};
use ctx::kits::{KitManifest, KitSkill, McpServer, McpTransport, ResolvedKit};
use ctx::profiles::ProfileKind;
use ctx::wire::{DenialKind, Event, TaskPhase, TaskUsage, ToolDenied, ToolFinished};
use tokio::time::timeout;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_http;
#[path = "common/login.rs"]
mod common_login;
#[path = "common/turn.rs"]
mod common_turn;
use common_login::{LOGIN_WAIT, assert_run_dir_cleaned, login_rig};
use common_turn::{TurnExec, finish_replay, flag_value, sandbox_exec};

fn parse_fixture(name: &str) -> (Vec<Event>, TurnOutcome) {
    common_turn::parse_fixture(Box::new(ClaudeParser::default()), "claude", name)
}

fn parse_fixture_with_ops(name: &str) -> (Vec<Event>, Vec<NativeOp>, TurnOutcome) {
    common_turn::parse_fixture_with_ops(Box::new(ClaudeParser::default()), "claude", name)
}

/// Feeds a captured stream through a fresh parser and returns the
/// events, the parser's harvested runtime context window, and the
/// finished outcome. The window is read before `finish` consumes the
/// parser, so a turn-end `result` window is visible.
fn parse_fixture_windowed(name: &str) -> (Vec<Event>, Option<u64>, TurnOutcome) {
    let mut parser = ClaudeParser::default();
    let mut events = Vec::new();
    for line in fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/claude")
            .join(name),
    )
    .unwrap()
    .lines()
    {
        events.extend(parser.feed_line(line));
    }
    let window = parser.context_window();
    let outcome = finish_replay(Box::new(parser));
    (events, window, outcome)
}

fn parse_fixture_with_compactions(name: &str) -> (Vec<Event>, Vec<Compaction>, TurnOutcome) {
    common_turn::parse_fixture_with_compactions(Box::new(ClaudeParser::default()), "claude", name)
}

/// The `(requested, served)` pairs of the stream's `agent.model_diverged`
/// events.
fn diverged(events: &[Event]) -> Vec<(&str, &str)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentModelDiverged(d) => Some((d.requested.as_str(), d.served.as_str())),
            _ => None,
        })
        .collect()
}

/// The lines of a captured sidechain transcript fixture.
fn sidechain_lines(name: &str) -> Vec<String> {
    fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/claude")
            .join(name),
    )
    .unwrap()
    .lines()
    .map(str::to_owned)
    .collect()
}

fn spec(engine_session: Option<&str>) -> TurnSpec {
    common_turn::spec("haiku", engine_session)
}

#[test]
fn a_first_turn_builds_the_headless_exec() {
    let TurnExec {
        argv,
        env,
        cwd,
        stdin,
    } = sandbox_exec(ClaudeEngine::new().turn_command(&spec(None)));

    let session = flag_value(&argv, "--session-id").expect("a first turn mints a session id");
    assert!(
        is_uuid(session),
        "the minted session id is a UUID: {session}"
    );
    let expected = [
        "/ctx/engine-bin/claude/claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--session-id",
        session,
        "--disallowedTools",
        "AskUserQuestion,ExitPlanMode",
        "--allowedTools",
        "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow",
        "--permission-mode",
        "dontAsk",
        "--setting-sources",
        "",
        "--thinking-display",
        "summarized",
        "--system-prompt-snapshot",
        "off",
        "--allow-account-switch",
        "--model",
        "haiku",
    ];
    assert_eq!(argv, expected.map(str::to_owned).to_vec());

    assert_eq!(cwd.as_deref(), Some("/workspace"));
    assert_eq!(stdin.as_deref(), Some("do the thing"));
    let expected_env = [
        ("CLAUDE_CONFIG_DIR", "/ctx/profile/claude"),
        ("HTTP_PROXY", "http://127.0.0.1:18080"),
        ("HTTPS_PROXY", "http://127.0.0.1:18080"),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("DISABLE_AUTOUPDATER", "1"),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
        ("CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH", "1"),
        ("CLAUDE_CODE_DISABLE_SUBSTITUTION_RM_PROMPT", "1"),
        ("CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY", "1"),
        ("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "0"),
        ("CLAUDE_CODE_RESTORE_CONFIG_FROM_BACKUP", "1"),
        // Both variables at the spec's tool_timeout_s: the pair makes a
        // hard per-call ceiling, one alone does not.
        ("BASH_DEFAULT_TIMEOUT_MS", "120000"),
        ("BASH_MAX_TIMEOUT_MS", "120000"),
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
    let engine = ClaudeEngine::new();

    let mut reserved = engine.reserved_env_keys();
    reserved.sort();
    let mut expected = [
        "CLAUDE_CONFIG_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "DISABLE_AUTOUPDATER",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH",
        "CLAUDE_CODE_DISABLE_SUBSTITUTION_RM_PROMPT",
        "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY",
        "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS",
        "CLAUDE_CODE_RESTORE_CONFIG_FROM_BACKUP",
        "BASH_DEFAULT_TIMEOUT_MS",
        "BASH_MAX_TIMEOUT_MS",
    ]
    .map(str::to_owned)
    .to_vec();
    expected.sort();
    assert_eq!(reserved, expected);

    assert_eq!(
        engine.required_auth_keys(),
        [
            "ANTHROPIC_API_KEY",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_AUTH_TOKEN"
        ]
    );
    assert_eq!(engine.base_url_keys(), ["ANTHROPIC_BASE_URL"]);
}

#[test]
fn a_resume_turn_resumes_the_stored_session() {
    let stored = "5dee42c4-1ea8-4927-b3f2-13edbb2bceb9";
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&spec(Some(stored)))).argv;
    assert_eq!(flag_value(&argv, "--resume"), Some(stored));
    assert_eq!(flag_value(&argv, "--session-id"), None);
    assert_eq!(
        flag_value(&argv, "--system-prompt-snapshot"),
        Some("off"),
        "a resume rebuilds the system prompt from this exec's flags"
    );
    assert!(
        argv.iter().any(|a| a == "--allow-account-switch"),
        "a resume permits switching accounts after failover"
    );
}

#[test]
fn an_invalid_stored_session_id_starts_a_fresh_session() {
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&spec(Some("not-a-uuid")))).argv;
    assert_eq!(flag_value(&argv, "--resume"), None);
    let session = flag_value(&argv, "--session-id").expect("an unusable id means a fresh session");
    assert!(is_uuid(session));
}

#[test]
fn effort_and_cap_flags_appear_only_when_set() {
    let engine = ClaudeEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    for flag in ["--effort", "--max-turns", "--max-budget-usd"] {
        assert!(!argv.iter().any(|a| a == flag), "{flag} absent when unset");
    }

    let capped = TurnSpec {
        effort: Some("high".to_owned()),
        max_turns: Some(3),
        max_budget_usd: Some(0.25),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&capped)).argv;
    assert_eq!(flag_value(&argv, "--effort"), Some("high"));
    assert_eq!(flag_value(&argv, "--max-turns"), Some("3"));
    assert_eq!(flag_value(&argv, "--max-budget-usd"), Some("0.25"));
}

#[test]
fn the_shell_ceiling_rides_the_exec_env_and_is_attested() {
    let engine = ClaudeEngine::new();
    let turn = TurnSpec {
        tool_timeout_s: 90,
        ..spec(None)
    };
    let env = sandbox_exec(engine.turn_command(&turn)).env;
    let value = |key: &str| env.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
    assert_eq!(value("BASH_DEFAULT_TIMEOUT_MS"), Some("90000"));
    assert_eq!(value("BASH_MAX_TIMEOUT_MS"), Some("90000"));
    assert_eq!(engine.shell_ceiling_s(90), Some(90));
}

#[test]
fn the_adapter_declares_cost_reporting() {
    assert!(ClaudeEngine::new().reports_cost());
}

#[test]
fn the_prologue_rides_append_system_prompt() {
    let engine = ClaudeEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(
        !argv.iter().any(|a| a == "--append-system-prompt"),
        "the flag is absent without a prologue"
    );

    let turn = TurnSpec {
        prologue: Some("harness instructions\nwith lines".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "--append-system-prompt"),
        Some("harness instructions\nwith lines")
    );
}

#[test]
fn the_definition_extra_appends_after_the_prologue() {
    let engine = ClaudeEngine::new();
    assert!(!engine.extra_in_prompt());
    let turn = TurnSpec {
        prologue: Some("harness instructions".to_owned()),
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "--append-system-prompt"),
        Some("harness instructions\n\nPER-AGENT EXTRA")
    );

    let bare = TurnSpec {
        system_prompt_extra: Some("PER-AGENT EXTRA".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&bare)).argv;
    assert_eq!(
        flag_value(&argv, "--append-system-prompt"),
        Some("PER-AGENT EXTRA")
    );
}

#[test]
fn a_tools_list_narrows_through_removal() {
    let engine = ClaudeEngine::new();
    let turn = TurnSpec {
        tools: Some(vec!["Read".to_owned(), "Grep".to_owned()]),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "--allowedTools"),
        Some("Read,Grep"),
        "the definition's list becomes the allowlist"
    );
    assert_eq!(
        flag_value(&argv, "--disallowedTools"),
        Some(
            "AskUserQuestion,ExitPlanMode,\
             Bash,Write,Edit,Glob,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow"
        ),
        "the containment entries stay appended and every standard \
         allowlist tool outside the list moves onto the disallow argv, \
         the native spawn surface included"
    );
}

#[test]
fn the_prompt_rides_stdin_not_argv() {
    let turn = TurnSpec {
        prompt: "multi\nline prompt with --flags".to_owned(),
        ..spec(None)
    };
    let TurnExec { argv, stdin, .. } = sandbox_exec(ClaudeEngine::new().turn_command(&turn));
    assert_eq!(stdin.as_deref(), Some("multi\nline prompt with --flags"));
    assert!(!argv.iter().any(|a| a.contains("multi")));
}

#[test]
fn the_settings_path_rides_the_settings_flag() {
    let engine = ClaudeEngine::new();
    let argv = sandbox_exec(engine.turn_command(&spec(None))).argv;
    assert!(
        !argv.iter().any(|a| a == "--settings"),
        "the flag is absent when no settings file is authored"
    );

    let turn = TurnSpec {
        settings: Some("/ctx/sock/settings-a1.json".to_owned()),
        ..spec(None)
    };
    let argv = sandbox_exec(engine.turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "--settings"),
        Some("/ctx/sock/settings-a1.json"),
        "the merged per-agent settings file is the single --settings"
    );
    assert_eq!(
        flag_value(&argv, "--setting-sources"),
        Some(""),
        "the settings exception leaves workspace settings inert"
    );
}

/// A kit named `tools` carrying the given servers and skills.
fn kit(mcp: Vec<McpServer>, skills: Vec<KitSkill>) -> ResolvedKit {
    ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest {
            mcp,
            skills,
            ..KitManifest::default()
        },
    }
}

fn stdio_server(name: &str) -> McpServer {
    McpServer {
        name: name.to_owned(),
        transport: McpTransport::Stdio,
        command: Some("npx".to_owned()),
        args: vec!["-y".to_owned(), "@upstash/context7-mcp".to_owned()],
        env: std::collections::BTreeMap::from([("API_KEY".to_owned(), "ctx7-key".to_owned())]),
        url: None,
        headers: std::collections::BTreeMap::new(),
        egress: Vec::new(),
    }
}

fn http_server(name: &str) -> McpServer {
    McpServer {
        name: name.to_owned(),
        transport: McpTransport::Http,
        command: None,
        args: Vec::new(),
        env: std::collections::BTreeMap::new(),
        url: Some("https://mcp.example.com/mcp".to_owned()),
        headers: std::collections::BTreeMap::from([(
            "Authorization".to_owned(),
            "Bearer tok".to_owned(),
        )]),
        egress: Vec::new(),
    }
}

fn skill(name: &str, engines: Option<&[&str]>) -> KitSkill {
    KitSkill {
        name: name.to_owned(),
        engines: engines.map(|list| list.iter().map(|e| (*e).to_owned()).collect()),
    }
}

#[test]
fn a_kit_turn_carries_mcp_config_allowlist_and_plugin_dir() {
    let turn = TurnSpec {
        kit: Some(kit(
            vec![stdio_server("context7"), http_server("search")],
            vec![skill("notes", None), skill("deploy", Some(&["codex"]))],
        )),
        ..spec(None)
    };
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&turn)).argv;

    assert_eq!(
        flag_value(&argv, "--mcp-config"),
        Some("/ctx/engine/claude/mcp.json")
    );
    assert!(argv.iter().any(|a| a == "--strict-mcp-config"));
    assert_eq!(
        flag_value(&argv, "--allowedTools"),
        Some(
            "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow,\
             mcp__context7,mcp__search"
        ),
        "one mcp__<name> entry per kit server, beside the standard surface"
    );
    assert_eq!(
        flag_value(&argv, "--plugin-dir"),
        Some("/ctx/engine/claude/kit-plugins/tools")
    );
    assert_eq!(
        flag_value(&argv, "--setting-sources"),
        Some(""),
        "the kit surface never widens setting sources"
    );
}

#[test]
fn a_kitless_turn_carries_no_kit_flags() {
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&spec(None))).argv;
    for flag in ["--mcp-config", "--strict-mcp-config", "--plugin-dir"] {
        assert!(
            !argv.iter().any(|a| a == flag),
            "{flag} absent without a kit"
        );
    }
    assert!(
        !flag_value(&argv, "--allowedTools")
            .unwrap()
            .contains("mcp__"),
        "no server entries without a kit"
    );
}

#[test]
fn a_kit_with_nothing_for_claude_adds_no_kit_flags() {
    let turn = TurnSpec {
        kit: Some(kit(Vec::new(), vec![skill("deploy", Some(&["codex"]))])),
        ..spec(None)
    };
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&turn)).argv;
    for flag in ["--mcp-config", "--strict-mcp-config", "--plugin-dir"] {
        assert!(!argv.iter().any(|a| a == flag), "{flag} absent");
    }
}

#[test]
fn kit_server_entries_ride_beside_a_narrowed_tools_list() {
    let turn = TurnSpec {
        tools: Some(vec!["Read".to_owned(), "Grep".to_owned()]),
        kit: Some(kit(vec![http_server("search")], Vec::new())),
        ..spec(None)
    };
    let argv = sandbox_exec(ClaudeEngine::new().turn_command(&turn)).argv;
    assert_eq!(
        flag_value(&argv, "--allowedTools"),
        Some("Read,Grep,mcp__search"),
        "a definition tools list narrows the native surface only"
    );
    assert!(
        !flag_value(&argv, "--disallowedTools")
            .unwrap()
            .contains("mcp__"),
        "server entries never move onto the disallow argv"
    );
}

#[test]
fn kit_mcp_servers_author_the_native_mcp_config() {
    // An env-kind profile's values must never reach the authored file;
    // the byte-exact assertion proves the content is kit literals only.
    let auth = ProfileAuth {
        kind: ProfileKind::Env,
        env: std::collections::BTreeMap::from([
            ("ANTHROPIC_API_KEY".to_owned(), "sk-secret".to_owned()),
            (
                "ANTHROPIC_BASE_URL".to_owned(),
                "https://proxy.example".to_owned(),
            ),
        ]),
    };
    let kit = kit(
        vec![stdio_server("context7"), http_server("search")],
        Vec::new(),
    );
    let files = ClaudeEngine::new().session_files(Some("prologue"), Some(&kit), &auth);
    let [config] = files.as_slice() else {
        panic!("expected only mcp.json, got {files:?}");
    };
    assert_eq!(config.name, "mcp.json");
    assert_eq!(
        config.content,
        "{\"mcpServers\":{\
         \"context7\":{\"args\":[\"-y\",\"@upstash/context7-mcp\"],\
         \"command\":\"npx\",\"env\":{\"API_KEY\":\"ctx7-key\"}},\
         \"search\":{\"headers\":{\"Authorization\":\"Bearer tok\"},\
         \"type\":\"http\",\"url\":\"https://mcp.example.com/mcp\"}}}\n"
    );
}

#[test]
fn kit_claude_skills_author_the_plugin_manifest() {
    let kit = kit(
        Vec::new(),
        vec![skill("notes", None), skill("deploy", Some(&["codex"]))],
    );
    let files = ClaudeEngine::new().session_files(None, Some(&kit), &ProfileAuth::default());
    let [plugin] = files.as_slice() else {
        panic!("expected only the plugin manifest, got {files:?}");
    };
    assert_eq!(plugin.name, "kit-plugins/tools/.claude-plugin/plugin.json");
    assert_eq!(plugin.content, "{\"name\":\"tools\"}\n");
}

#[test]
fn a_kitless_session_authors_no_files() {
    let files = ClaudeEngine::new().session_files(Some("prologue"), None, &ProfileAuth::default());
    assert!(files.is_empty(), "got {files:?}");
}

#[test]
fn kit_skills_target_the_kit_plugin_dir() {
    assert_eq!(
        ClaudeEngine::new().kit_skills_dir("tools").as_deref(),
        Some("kit-plugins/tools/skills")
    );
}

#[test]
fn the_window_map_wins_and_the_name_rules_cover_the_rest() {
    let engine = ClaudeEngine::with_windows(std::collections::BTreeMap::from([
        ("haiku".to_owned(), 123_000),
        ("claude-haiku-4-5-20251001".to_owned(), 150_000),
    ]));
    assert_eq!(engine.context_window("haiku"), Some(123_000));
    assert_eq!(
        engine.context_window("claude-haiku-4-5-20251001"),
        Some(150_000),
        "the map overrides the legacy 200K rule"
    );
    assert_eq!(engine.context_window("opus"), Some(1_000_000));
    assert_eq!(
        engine.context_window("claude-sonnet-4-5[1m]"),
        Some(1_000_000)
    );
    assert_eq!(
        ClaudeEngine::new().context_window("haiku"),
        Some(1_000_000),
        "haiku targets the 1M window"
    );
    assert_eq!(
        ClaudeEngine::new().context_window("claude-haiku-4-5-20251001"),
        Some(200_000),
        "dated haiku 4.5 keeps its 200K window"
    );
    assert_eq!(
        ClaudeEngine::new().context_window("claude-haiku-4-5"),
        Some(200_000),
        "canonical haiku 4.5 keeps its 200K window"
    );
}

#[test]
fn catalog_aliases_and_models_resolve_to_their_windows() {
    let engine = ClaudeEngine::new();
    for model in [
        "haiku",
        "opus",
        "default",
        "best",
        "sonnet",
        "fable",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5-2",
        "claude-unknown-9",
        "my-gateway-model",
    ] {
        assert_eq!(
            engine.context_window(model),
            Some(1_000_000),
            "{model} defaults to 1M"
        );
    }
    for legacy in ["claude-haiku-4-5", "claude-haiku-4-5-20251001"] {
        assert_eq!(
            engine.context_window(legacy),
            Some(200_000),
            "{legacy} stays 200K"
        );
    }
}

#[test]
fn default_window_covers_models_the_map_and_name_rule_miss() {
    let engine = ClaudeEngine::with_windows(std::collections::BTreeMap::from([(
        "haiku".to_owned(),
        123_000,
    )]))
    .with_default_window(500_000);
    assert_eq!(
        engine.context_window("haiku"),
        Some(123_000),
        "the map still wins"
    );
    assert_eq!(
        engine.context_window("claude-sonnet-4-5[1m]"),
        Some(1_000_000),
        "the [1m] suffix rule outranks the default"
    );
    assert_eq!(
        engine.context_window("claude-sonnet-4-5[1m]-beta"),
        Some(500_000),
        "only a [1m] suffix triggers the suffix rule"
    );
    assert_eq!(
        engine.context_window("claude-haiku-4-5-20251001"),
        Some(200_000),
        "the legacy 200K rule outranks the default"
    );
    assert_eq!(engine.context_window("glm-5"), Some(500_000));
    assert_eq!(
        ClaudeEngine::new().context_window("glm-5"),
        Some(1_000_000),
        "unset falls to the built-in 1M window"
    );
}

#[test]
fn steer_files_register_the_hook_with_container_paths_in_argv() {
    let files = ClaudeEngine::new()
        .steer_files("a2", None)
        .expect("claude steers through hooks");
    assert_eq!(files.settings_name, "settings-a2.json");
    assert_eq!(files.state_name, "ladder-a2.state.json");
    assert_eq!(files.ack_name, "ladder-a2.ack.json");
    assert_eq!(files.settings_container, "/ctx/sock/settings-a2.json");

    let settings: serde_json::Value = serde_json::from_str(&files.settings).unwrap();
    let hook = &settings["hooks"]["PostToolUse"][0];
    assert_eq!(hook["matcher"], "*");
    let command = hook["hooks"][0]["command"].as_str().unwrap();
    assert_eq!(hook["hooks"][0]["type"], "command");
    assert_eq!(
        command,
        "/usr/local/bin/ctx-shim hook /ctx/sock/ladder-a2.state.json \
         /ctx/sock/ladder-a2.ack.json"
    );
}

/// The shipped default `permissions.deny` names.
const DEFAULT_DENY: [&str; 13] = [
    "EnterPlanMode",
    "ExitPlanMode",
    "AskUserQuestion",
    "SendMessage",
    "ListAgents",
    "PushNotification",
    "RemoteTrigger",
    "ReportFindings",
    "ScheduleWakeup",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Monitor",
];

/// A surface built from `[engines.claude.settings]` values.
fn surface(deny: Option<&[&str]>) -> EngineSettingsConfig {
    EngineSettingsConfig {
        deny: deny.map(|names| names.iter().map(|n| (*n).to_owned()).collect()),
        ..EngineSettingsConfig::default()
    }
}

/// A surface that contributes nothing: no deny entries and the
/// remote-control block turned off.
fn empty_surface() -> EngineSettingsConfig {
    EngineSettingsConfig {
        disable_remote_control: Some(false),
        ..surface(Some(&[]))
    }
}

#[test]
fn an_absent_deny_key_ships_the_default_list() {
    let settings = ClaudeSettings::from_config(&EngineSettingsConfig::default()).unwrap();
    assert_eq!(settings.deny(), DEFAULT_DENY.map(str::to_owned));
    assert_eq!(settings, ClaudeSettings::default());
}

#[test]
fn a_configured_deny_replaces_the_default_wholesale() {
    let settings = ClaudeSettings::from_config(&surface(Some(&["NotebookEdit"]))).unwrap();
    assert_eq!(settings.deny(), ["NotebookEdit".to_owned()]);

    let none = ClaudeSettings::from_config(&surface(Some(&[]))).unwrap();
    assert_eq!(none.deny(), [] as [String; 0], "an empty list means none");
}

#[test]
fn deny_validation_rejects_scoped_rules_and_allowlist_names() {
    for entry in ["Bash(rm *)", "Web Fetch", "1Tool", ""] {
        let err = ClaudeSettings::from_config(&surface(Some(&[entry]))).unwrap_err();
        assert!(
            err.contains("not a bare tool name") && err.contains(entry),
            "{entry:?} rejects naming the entry: {err}"
        );
    }
    for entry in ["Bash", "Workflow", "Task", "Agent"] {
        let err = ClaudeSettings::from_config(&surface(Some(&[entry]))).unwrap_err();
        assert!(
            err.contains("standard-allowlist") && err.contains(entry),
            "{entry:?} rejects naming the entry: {err}"
        );
    }
}

#[test]
fn a_foreign_engine_settings_key_is_refused() {
    // Each codex- and opencode-owned key, set alone.
    for line in [
        "web_search = \"live\"",
        "model_reasoning_summary = \"none\"",
        "update_plan_enabled = false",
        "background_terminal_max_timeout = 60000",
        "agents_enabled = false",
        "default_subagent_model = \"gpt-5.6-luna\"",
        "default_subagent_reasoning_effort = \"low\"",
        "max_concurrent_threads_per_session = 4",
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
        let err = ClaudeSettings::from_config(&config).unwrap_err();
        assert!(
            err.contains("not a claude settings key") && err.contains(key),
            "the foreign key is named: {err}"
        );
    }
}

#[test]
fn output_style_validation_takes_the_builtin_names_case_sensitively() {
    let style = |name: &str| EngineSettingsConfig {
        output_style: Some(name.to_owned()),
        ..EngineSettingsConfig::default()
    };
    for name in ["Concise", "Explanatory", "Learning", "Proactive"] {
        assert!(
            ClaudeSettings::from_config(&style(name)).is_ok(),
            "{name:?} is a built-in style"
        );
    }
    for name in ["NoSuchStyle", "concise", "EXPLANATORY", "default", ""] {
        let err = ClaudeSettings::from_config(&style(name)).unwrap_err();
        assert!(
            err.contains("output_style") && err.contains(&format!("{name:?}")),
            "{name:?} rejects naming the value: {err}"
        );
    }
}

#[test]
fn deny_duplicates_collapse_and_unknown_names_stay_legal() {
    let settings = ClaudeSettings::from_config(&surface(Some(&[
        "DesignSync",
        "NotARealTool",
        "DesignSync",
    ])))
    .unwrap();
    assert_eq!(
        settings.deny(),
        ["DesignSync".to_owned(), "NotARealTool".to_owned()],
        "duplicates collapse, order kept; unknown names pass"
    );
}

#[test]
fn the_merged_settings_file_carries_the_surface_and_the_hook() {
    let files = ClaudeEngine::new().steer_files("a1", None).unwrap();
    let merged: serde_json::Value = serde_json::from_str(&files.settings).unwrap();
    assert_eq!(merged["autoCompactWindow"], 1_000_000);
    assert_eq!(
        merged["permissions"]["deny"],
        serde_json::json!(DEFAULT_DENY)
    );
    assert!(merged["hooks"]["PostToolUse"].is_array());
    assert_eq!(merged["disableRemoteControl"], true);
    assert_eq!(
        merged.as_object().unwrap().len(),
        4,
        "only autoCompactWindow, permissions, hooks, and disableRemoteControl: {merged}"
    );
}

#[test]
fn settings_file_omits_auto_compact_window_and_stop_classification() {
    // No ladder + default surface: the file carries the surface alone.
    let file = ClaudeEngine::new()
        .settings_file("a3", None, false)
        .expect("the default surface is non-empty");
    assert_eq!(file.name, "settings-a3.json");
    assert_eq!(file.container, "/ctx/sock/settings-a3.json");
    let content: serde_json::Value = serde_json::from_str(&file.content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "permissions": {"deny": DEFAULT_DENY},
            "disableRemoteControl": true,
        })
    );

    let empty =
        ClaudeEngine::new().with_settings(ClaudeSettings::from_config(&empty_surface()).unwrap());
    assert!(empty.settings_file("a3", None, false).is_none());
    let fallback = empty.settings_file("a3", None, true).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&fallback.content).unwrap(),
        serde_json::json!({"autoCompactWindow": 1_000_000})
    );
    let files = empty.steer_files("a3", None).unwrap();
    let merged: serde_json::Value = serde_json::from_str(&files.settings).unwrap();
    assert_eq!(merged["autoCompactWindow"], 1_000_000);
    assert!(merged["hooks"]["PostToolUse"].is_array());
    assert_eq!(
        merged.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["autoCompactWindow", "hooks"]
    );
    assert_claude_result_causes();
    assert_claude_retry_causes();
    assert_claude_reply_frames();
}

fn assert_claude_result_causes() {
    use TurnEnd::{Completed, Failed, Interrupted};
    use serde_json::json;

    for (fields, end, cause) in [
        (
            json!({"stop_reason":"refusal","is_error":true,"terminal_reason":"api_error"}),
            Failed,
            StopCause::Refusal,
        ),
        (json!({"stop_reason":"refusal"}), Failed, StopCause::Refusal),
        (
            json!({"stop_reason":"max_tokens","is_error":true,"terminal_reason":"max_turns"}),
            Failed,
            StopCause::OutputLimit,
        ),
        (
            json!({"stop_reason":"max_tokens"}),
            Failed,
            StopCause::OutputLimit,
        ),
        (
            json!({"subtype":"error_max_turns","is_error":true}),
            Failed,
            StopCause::MaxTurns,
        ),
        (
            json!({"terminal_reason":"max_turns"}),
            Failed,
            StopCause::MaxTurns,
        ),
        (
            json!({"stop_reason":"end_turn","result":"done"}),
            Completed,
            StopCause::Completed,
        ),
        (
            json!({"stop_reason":null,"result":""}),
            Failed,
            StopCause::EmptyReply,
        ),
        (
            json!({"local_command":"compact"}),
            Completed,
            StopCause::Completed,
        ),
        (json!({"num_turns":0}), Completed, StopCause::Completed),
        (
            json!({"subtype":"error_during_execution","errors":["aborted"]}),
            Interrupted,
            StopCause::Interrupted,
        ),
        (
            json!({"is_error":true,"errors":["interrupted"]}),
            Interrupted,
            StopCause::Interrupted,
        ),
        (
            json!({"is_error":true,"result":"canceled"}),
            Interrupted,
            StopCause::Interrupted,
        ),
        (
            json!({"is_error":true,"terminal_reason":"api_error"}),
            Failed,
            StopCause::Error,
        ),
        (
            json!({"stop_reason":"unexpected","result":"partial"}),
            Failed,
            StopCause::Unknown,
        ),
        (
            json!({"stop_reason":42,"is_error":true}),
            Failed,
            StopCause::Unknown,
        ),
    ] {
        let mut frame = json!({"type":"result","subtype":"success","num_turns":1,"is_error":false});
        for (field, value) in fields.as_object().unwrap() {
            frame[field] = value.clone();
        }
        let line = frame.to_string();
        let (_, out) = feed(Box::new(ClaudeParser::default()), &[&line]);
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(end), Some(cause)),
            "{line}"
        );
    }
}

#[test]
fn model_stops_clear_pending_retries() {
    use serde_json::json;

    for status in [429, 529] {
        let retry =
            json!({"type":"system","subtype":"api_retry","error_status":status}).to_string();
        for (stop, cause) in [
            ("refusal", StopCause::Refusal),
            ("max_tokens", StopCause::OutputLimit),
            ("end_turn", StopCause::EmptyReply),
        ] {
            let result = json!({"type":"result","subtype":"success","num_turns":1,
                "stop_reason":stop,"is_error":stop != "end_turn","terminal_reason":"api_error"})
            .to_string();
            let (_, out) = feed(Box::new(ClaudeParser::default()), &[&retry, &result]);
            assert_eq!(out.stop_cause, Some(cause));
            assert_eq!(
                (out.rate_limit, out.overload),
                (None, None),
                "{status} {stop}"
            );
        }
    }
}

#[test]
fn blank_root_text_with_a_live_task_never_counts_as_an_answer() {
    for blank in ["", " \t"] {
        let mut parser = ClaudeParser::default();
        parser.feed_line(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent"}]}"#);
        parser.feed_line(&serde_json::json!({"type":"assistant","message":{"content":[{"type":"text","text":blank}]}}).to_string());
        assert!(!parser.answer_waiting());
        assert!(parser.on_ceiling().is_none());
        parser.on_deadline();
        assert!(!parser.turn_over());
        parser.feed_line(
            r#"{"type":"result","subtype":"success","num_turns":1,"stop_reason":"end_turn"}"#,
        );
        assert_eq!(
            Box::new(parser).finish().stop_cause,
            Some(StopCause::EmptyReply)
        );
    }
}

fn assert_claude_retry_causes() {
    use serde_json::json;

    for status in [429, 529] {
        let line =
            json!({"type":"result","is_error":true,"terminal_reason":"other","api_error_status":status}).to_string();
        let (_, out) = feed(Box::new(ClaudeParser::default()), &[&line]);
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(TurnEnd::Failed), Some(StopCause::Error))
        );
        assert_eq!(out.overload.is_some(), status == 529);
        assert_eq!(out.rate_limit.is_some(), status == 429);
    }
}

fn assert_claude_reply_frames() {
    let text = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"done"}]}}"#;
    let tool = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"c1","name":"Read"}]}}"#;
    let delta = r#"{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}}"#;
    let preliminary = r#"{"type":"result","subtype":"success","num_turns":0,"result":""}"#;
    let done = r#"{"type":"result","subtype":"success","num_turns":1}"#;
    let used = r#"{"type":"result","subtype":"success","num_turns":1,"stop_reason":"tool_use"}"#;
    for lines in [
        &[text, delta, done][..],
        &[tool, used],
        &[preliminary, text, done],
    ] {
        let (_, out) = feed(baseline_parser(Some(CUMULATIVE_SESSION), None), lines);
        assert_eq!(
            (out.end, out.stop_cause),
            (Some(TurnEnd::Completed), Some(StopCause::Completed))
        );
    }
    let (_, out) = feed(Box::new(ClaudeParser::default()), &[text, done, delta]);
    assert_eq!((out.end, out.stop_cause), (None, None));
    let child = r#"{"type":"assistant","parent_tool_use_id":"t","message":{"content":[{"type":"text","text":"done"}]}}"#;
    let (_, out) = feed(Box::new(ClaudeParser::default()), &[child, done]);
    assert_eq!(out.stop_cause, Some(StopCause::EmptyReply));
    assert_eq!(
        parse_fixture("lost-session.jsonl").1.stop_cause,
        Some(StopCause::Error)
    );
}

const ASK_HOOK: PermissionHook = PermissionHook { timeout_s: 150 };

/// The ask mode's `PermissionRequest` entry as the settings file carries
/// it.
fn permission_entry() -> serde_json::Value {
    serde_json::json!([{
        "matcher": "Bash",
        "hooks": [{
            "type": "command",
            "command": "/usr/local/bin/ctx-shim permission",
            "timeout": 150,
        }],
    }])
}

#[test]
fn only_the_ask_mode_runs_under_the_default_permission_mode() {
    let mode = |native_ask: bool| {
        let exec = sandbox_exec(ClaudeEngine::new().turn_command(&TurnSpec {
            native_ask,
            ..spec(None)
        }));
        flag_value(&exec.argv, "--permission-mode")
            .unwrap()
            .to_owned()
    };
    assert_eq!(mode(false), "dontAsk");
    assert_eq!(mode(true), "default");

    let exec = sandbox_exec(ClaudeEngine::new().turn_command(&TurnSpec {
        native_ask: true,
        ..spec(None)
    }));
    assert_eq!(
        flag_value(&exec.argv, "--allowedTools"),
        Some("Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow"),
        "the allowlist is unchanged"
    );
}

#[test]
fn the_ask_mode_adds_the_permission_hook_to_the_settings_file() {
    let file = ClaudeEngine::new()
        .settings_file("a1", Some(ASK_HOOK), false)
        .unwrap();
    let content: serde_json::Value = serde_json::from_str(&file.content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "permissions": {"deny": DEFAULT_DENY},
            "disableRemoteControl": true,
            "hooks": {"PermissionRequest": permission_entry()},
        })
    );

    let empty =
        ClaudeEngine::new().with_settings(ClaudeSettings::from_config(&empty_surface()).unwrap());
    let file = empty.settings_file("a1", Some(ASK_HOOK), false).unwrap();
    let content: serde_json::Value = serde_json::from_str(&file.content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "hooks": {"PermissionRequest": permission_entry()},
        })
    );
}

#[test]
fn the_ask_mode_and_the_ladder_share_hooks_by_event() {
    let files = ClaudeEngine::new()
        .steer_files("a1", Some(ASK_HOOK))
        .unwrap();
    let merged: serde_json::Value = serde_json::from_str(&files.settings).unwrap();
    assert_eq!(merged["hooks"]["PermissionRequest"], permission_entry());
    assert_eq!(merged["hooks"]["PostToolUse"][0]["matcher"], "*");
    assert_eq!(
        merged["hooks"].as_object().unwrap().len(),
        2,
        "one entry per event: {merged}"
    );
    assert_eq!(
        merged["permissions"]["deny"],
        serde_json::json!(DEFAULT_DENY)
    );

    let ladder_only: serde_json::Value = serde_json::from_str(
        &ClaudeEngine::new()
            .steer_files("a1", None)
            .unwrap()
            .settings,
    )
    .unwrap();
    assert!(ladder_only["hooks"].get("PermissionRequest").is_none());
}

#[test]
fn switches_render_camel_case_keys_only_when_set() {
    let config = EngineSettingsConfig {
        deny: Some(vec!["DesignSync".to_owned()]),
        disable_bundled_skills: true,
        disable_workflows: true,
        disable_remote_control: Some(true),
        disable_claude_ai_connectors: true,
        disable_artifact: true,
        ..EngineSettingsConfig::default()
    };
    let engine = ClaudeEngine::new().with_settings(ClaudeSettings::from_config(&config).unwrap());
    let content: serde_json::Value =
        serde_json::from_str(&engine.settings_file("a1", None, false).unwrap().content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "permissions": {"deny": ["DesignSync"]},
            "disableBundledSkills": true,
            "disableWorkflows": true,
            "disableRemoteControl": true,
            "disableClaudeAiConnectors": true,
            "disableArtifact": true,
        })
    );

    let one = EngineSettingsConfig {
        disable_workflows: true,
        ..empty_surface()
    };
    let engine = ClaudeEngine::new().with_settings(ClaudeSettings::from_config(&one).unwrap());
    let content: serde_json::Value =
        serde_json::from_str(&engine.settings_file("a1", None, false).unwrap().content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "disableWorkflows": true,
        })
    );
}

#[test]
fn an_absent_remote_control_key_writes_the_block_alone() {
    // An absent key writes the block, even with no deny entries.
    let engine = ClaudeEngine::new()
        .with_settings(ClaudeSettings::from_config(&surface(Some(&[]))).unwrap());
    let content: serde_json::Value =
        serde_json::from_str(&engine.settings_file("a1", None, false).unwrap().content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "disableRemoteControl": true,
        })
    );
}

#[test]
fn output_style_renders_only_when_set() {
    let config = EngineSettingsConfig {
        output_style: Some("Concise".to_owned()),
        ..empty_surface()
    };
    let engine = ClaudeEngine::new().with_settings(ClaudeSettings::from_config(&config).unwrap());
    let content: serde_json::Value =
        serde_json::from_str(&engine.settings_file("a1", None, false).unwrap().content).unwrap();
    assert_eq!(
        content,
        serde_json::json!({
            "outputStyle": "Concise",
        })
    );

    // Beside the hook in the merged file.
    let merged: serde_json::Value =
        serde_json::from_str(&engine.steer_files("a1", None).unwrap().settings).unwrap();
    assert_eq!(merged["outputStyle"], "Concise");

    // Unset, the key is absent.
    let content: serde_json::Value = serde_json::from_str(
        &ClaudeEngine::new()
            .settings_file("a1", None, false)
            .unwrap()
            .content,
    )
    .unwrap();
    assert!(content.get("outputStyle").is_none(), "{content}");
}

#[test]
fn the_advert_is_queued_main_and_no_native_channel() {
    let advert = ClaudeEngine::new().steer_advert();
    assert_eq!(advert.main, Some(SteerClass::Queued));
    assert_eq!(advert.native, None);
}

#[test]
fn occupancy_sums_the_usage_fields_and_latest_wins() {
    let mut parser = ClaudeParser::default();
    assert_eq!(parser.occupancy(), None);
    parser.feed_line(
        r#"{"type":"assistant","message":{"role":"assistant","content":[],"usage":{"input_tokens":7,"cache_creation_input_tokens":100,"cache_read_input_tokens":2000,"output_tokens":50}}}"#,
    );
    assert_eq!(parser.occupancy(), Some(2107), "output tokens do not count");
    parser.feed_line(
        r#"{"type":"assistant","message":{"role":"assistant","content":[],"usage":{"input_tokens":3,"cache_read_input_tokens":2100}}}"#,
    );
    assert_eq!(
        parser.occupancy(),
        Some(2103),
        "the snapshot replaces, never accumulates"
    );
    parser.feed_line(r#"{"type":"assistant","message":{"role":"assistant","content":[]}}"#);
    assert_eq!(
        parser.occupancy(),
        Some(2103),
        "a snapshot without usage leaves the gauge alone"
    );
}

#[test]
fn message_start_emits_one_turn_usage_with_summed_input() {
    let mut parser = ClaudeParser::default();
    let line = r#"{"type":"stream_event","event":{"type":"message_start","message":{"model":"claude-haiku-4-5-20251001","id":"msg_01","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":9,"cache_creation_input_tokens":22997,"cache_read_input_tokens":100,"output_tokens":4,"service_tier":"standard"}}},"session_id":"a77f10c8-797c-489d-81b8-e1a16d4eedf4","uuid":"effc0bac-ad5a-4b18-9fa5-74389b3ff645"}"#;
    let events = parser.feed_line(line);
    let [Event::TurnUsage(usage)] = events.as_slice() else {
        panic!("one turn.usage and nothing else: {events:?}");
    };
    // 9 + 22997 + 100, the input side summed like the occupancy snapshot.
    assert_eq!(usage.input_tokens, 23106);
    assert_eq!(usage.output_tokens, 4);
    assert!(usage.agent_id.is_empty(), "the runner stamps the agent id");
    // The at-start readout is separate from the context ladder occupancy,
    // which only tracks assistant snapshots.
    assert_eq!(parser.occupancy(), None);
    // A second message_start in the same turn does not re-emit.
    let again = parser.feed_line(line);
    assert!(
        again.is_empty(),
        "turn.usage fires once per turn: {again:?}"
    );
}

#[test]
fn message_start_without_usage_emits_nothing() {
    let mut parser = ClaudeParser::default();
    let line = r#"{"type":"stream_event","event":{"type":"message_start","message":{"model":"claude-haiku-4-5-20251001","id":"msg_02","type":"message","role":"assistant","content":[]}}}"#;
    let events = parser.feed_line(line);
    assert!(events.is_empty(), "no usage means no readout: {events:?}");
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

    let engine = ClaudeEngine::new();
    assert_eq!(engine.id().as_str(), "claude");
    let Err(EngineError::Unsupported { op }) = engine.health(&NoSandbox).await else {
        panic!("health is not routed yet");
    };
    assert_eq!(op, "health");
}

#[test]
fn a_basic_turn_normalizes_to_reasoning_and_text() {
    let (events, outcome) = parse_fixture("basic-turn.jsonl");

    let [
        Event::Log(init),
        Event::TurnUsage(turn_usage),
        Event::AgentReasoning(reasoning),
        Event::AgentText(delta),
        Event::AgentText(full),
    ] = events.as_slice()
    else {
        panic!("unexpected event shape: {events:?}");
    };
    assert_eq!(init.level, "info");
    assert!(init.message.contains("claude-haiku-4-5-20251001"));
    // The at-start readout sums the three input-side counters (9 + 22997
    // + 0); output tokens are what the model had produced by message_start.
    assert_eq!(turn_usage.input_tokens, 23006);
    assert_eq!(turn_usage.output_tokens, 4);
    assert!(reasoning.summary.contains("magic word"));
    assert_eq!(delta.text, "MAGENTA-41");
    assert_eq!(delta.r#final, Some(false));
    assert_eq!(full.text, "MAGENTA-41");
    assert_eq!(full.r#final, Some(true));

    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("a77f10c8-797c-489d-81b8-e1a16d4eedf4")
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("MAGENTA-41"));
    let usage = outcome.usage.unwrap();
    // The modelUsage input side sums the prompt with cache reads and
    // creation; output comes from the same entries.
    assert_eq!((usage.input_tokens, usage.output_tokens), (23_528, 65));
    assert!(usage.cost_usd.unwrap() > 0.0);
}

#[test]
fn a_tool_turn_pairs_started_and_finished_with_normalized_names() {
    let (events, outcome) = parse_fixture("tool-use.jsonl");

    let wire_types: Vec<&str> = events.iter().map(Event::wire_type).collect();
    assert_eq!(
        wire_types,
        vec![
            "log",
            "turn.usage",
            "agent.reasoning",
            "tool.started",
            "tool.finished",
            "tool.started",
            "tool.finished",
            "agent.reasoning",
            "tool.started",
            "tool.finished",
            "agent.reasoning",
            "agent.text",
            "agent.text",
        ]
    );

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
    let names: Vec<&str> = started.iter().map(|t| t.tool.as_str()).collect();
    assert_eq!(names, vec!["bash", "read", "edit"]);
    assert_eq!(started[0].args["command"], "echo probe-ok");
    for (start, finish) in started.iter().zip(&finished) {
        assert_eq!(start.call_id, finish.call_id);
        assert!(finish.ok, "native tool results in this capture succeed");
        assert!(finish.result.is_some());
    }
    // The bash result keeps the block's content and adds its text as
    // `output`; other tools keep the bare content.
    let bash = finished[0].result.as_ref().unwrap();
    assert_eq!(bash["content"], "probe-ok");
    assert_eq!(bash["output"], "probe-ok");
    assert!(
        bash.get("exit_code").is_none(),
        "claude reports no exit code"
    );
    assert_eq!(finished[1].result, Some(serde_json::json!("1\talpha")));

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("Done."));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("036b8ee5-df23-401f-85a7-3d00835dda42")
    );
    let usage = outcome.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (70_486, 511));
}

/// Each `tool.started` as `(tool, display_name)`.
fn display_names(events: &[Event]) -> Vec<(&str, Option<&str>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some((t.tool.as_str(), t.display_name.as_deref())),
            _ => None,
        })
        .collect()
}

#[test]
fn mcp_tool_starts_carry_the_display_name_from_tool_use_meta() {
    let (events, _) = parse_fixture("tool-use-mcp.jsonl");

    // One tool_use per assistant frame. The two MCP frames carry
    // `tool_use_meta`, one titled by the server and one with the CLI's
    // readable form of the wire name; the ToolSearch and Bash frames
    // carry none.
    assert_eq!(
        display_names(&events),
        vec![
            ("toolsearch", None),
            ("mcp__probe2__annotated_tool", Some("Annotated Title")),
            (
                "mcp__probe2__resolve-library_id",
                Some("Resolve-Library Id")
            ),
            ("bash", None),
        ]
    );
}

#[test]
fn malformed_tool_use_meta_is_ignored() {
    let (events, _) = feed(
        Box::new(ClaudeParser::default()),
        &[
            // An entry without a name and a non-object entry sit beside
            // the one entry that matches.
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_a","name":"mcp__kit__lookup","input":{}},{"type":"tool_use","id":"toolu_b","name":"Bash","input":{"command":"ls"}}]},"tool_use_meta":[{"id":"toolu_a","display_name":"Look Up"},{"id":"toolu_b"},7]}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_c","name":"mcp__kit__lookup","input":{}}]},"tool_use_meta":"not an array"}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_d","name":"mcp__kit__lookup","input":{}}]},"tool_use_meta":[{"id":"toolu_d","display_name":42},{"id":"toolu_d","display_name":""}]}"#,
        ],
    );
    assert_eq!(
        display_names(&events),
        vec![
            ("mcp__kit__lookup", Some("Look Up")),
            ("bash", None),
            ("mcp__kit__lookup", None),
            ("mcp__kit__lookup", None),
        ]
    );
}

#[test]
fn resume_turns_keep_the_engine_session() {
    let (_, first) = parse_fixture("resume-turn-1.jsonl");
    let (_, second) = parse_fixture("resume-turn-2.jsonl");

    assert_eq!(first.end, Some(TurnEnd::Completed));
    assert_eq!(second.end, Some(TurnEnd::Completed));
    assert_eq!(
        first.engine_session.as_deref(),
        Some("5dee42c4-1ea8-4927-b3f2-13edbb2bceb9")
    );
    assert_eq!(first.engine_session, second.engine_session);
    assert_eq!(second.final_text.as_deref(), Some("4271"));
}

/// The engine session of the cumulative-report fixtures.
const CUMULATIVE_SESSION: &str = "7c1fd1da-e387-4e26-a3cf-92f82a9f3535";

/// Totals with nothing served from the cache, as [`cumulative_result`]
/// reports them.
fn totals(input_tokens: u64, output_tokens: u64, cost_usd: f64) -> TurnUsage {
    TurnUsage {
        input_tokens,
        cached_input_tokens: Some(0),
        output_tokens,
        cost_usd: Some(cost_usd),
    }
}

/// Asserts token counts exactly and cost to float tolerance.
fn assert_usage(actual: Option<&TurnUsage>, expected: &TurnUsage) {
    let actual = actual.expect("the turn reports usage");
    let tokens = |u: &TurnUsage| (u.input_tokens, u.cached_input_tokens, u.output_tokens);
    assert_eq!(tokens(actual), tokens(expected), "tokens: {actual:?}");
    let (got, want) = (actual.cost_usd.unwrap(), expected.cost_usd.unwrap());
    assert!((got - want).abs() < 1e-12, "cost {got} != {want}");
}

/// A turn parser built from a spec resuming `session` against
/// `baseline`, the way the session layer builds it.
fn baseline_parser(session: Option<&str>, baseline: Option<TurnUsage>) -> Box<dyn TurnParser> {
    ClaudeEngine::new().turn_parser(&TurnSpec {
        usage_baseline: baseline,
        ..spec(session)
    })
}

fn feed(mut parser: Box<dyn TurnParser>, lines: &[&str]) -> (Vec<Event>, TurnOutcome) {
    let events = lines
        .iter()
        .flat_map(|line| parser.feed_line(line))
        .collect();
    (events, finish_replay(parser))
}

/// The captures up to their first `result`, as a process killed there leaves
/// them. The input side equals what the `result` then reported. The output
/// side falls short for a child, whose messages stream no closing count.
#[test]
fn a_turn_cut_before_its_result_reports_the_streamed_tokens() {
    for (file, input, cached, output, reported_output) in [
        ("bgwait-agent.jsonl", 2000, 0, 10, 10),
        ("native-background.jsonl", 84_411, 62_259, 757, 793),
    ] {
        let text = fs::read_to_string(common_turn::fixture_path("claude", file)).unwrap();
        let mut parser = ClaudeParser::default();
        let mut whole = ClaudeParser::default();
        let mut cut = false;
        for line in text.lines() {
            cut |= line.contains(r#""type":"result""#);
            if !cut {
                let _ = parser.feed_line(line);
            }
            let _ = whole.feed_line(line);
        }
        assert!(cut, "{file} holds no result");
        let outcome = Box::new(parser).finish();
        let usage = outcome.usage.unwrap_or_else(|| panic!("{file}: no usage"));
        assert_eq!(usage.input_tokens, input, "{file}");
        assert_eq!(usage.cached_input_tokens, Some(cached), "{file}");
        assert_eq!(usage.output_tokens, output, "{file}");
        assert_eq!(usage.cost_usd, None, "{file}");
        assert_eq!(outcome.reported_totals, None, "{file}");

        // With the `result` its own figures stand.
        let usage = Box::new(whole).finish().usage.unwrap();
        assert_eq!(usage.input_tokens, input, "{file}");
        assert_eq!(usage.output_tokens, reported_output, "{file}");
        assert!(usage.cost_usd.is_some(), "{file}");
    }
    let nothing = Box::new(ClaudeParser::default()).finish();
    assert_eq!(nothing.usage, None);
}

fn feed_fixture(parser: Box<dyn TurnParser>, name: &str) -> (Vec<Event>, TurnOutcome) {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/claude")
            .join(name),
    )
    .unwrap();
    feed(parser, &text.lines().collect::<Vec<_>>())
}

fn warnings(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(log) if log.level == "warn" => Some(log.message.as_str()),
            _ => None,
        })
        .collect()
}

/// A `result` line reporting session totals for one model.
fn cumulative_result(input: u64, output: u64, cost: f64, extra: &str) -> String {
    format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"ok","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":{cost},"usage":{{"input_tokens":1000,"output_tokens":5}},"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":{input},"outputTokens":{output},"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"costUSD":{cost},"contextWindow":200000}}}}{extra}}}"#
    )
}

/// The input tokens and their cached part.
fn input_side(usage: Option<&TurnUsage>) -> (u64, Option<u64>) {
    let usage = usage.expect("the turn reports usage");
    (usage.input_tokens, usage.cached_input_tokens)
}

/// A [`cumulative_result`] whose input holds `cached` tokens read from the
/// cache beside `fresh` ones.
fn cached_result(fresh: u64, cached: u64, output: u64, cost: f64) -> String {
    cumulative_result(fresh, output, cost, "").replace(
        r#""cacheReadInputTokens":0"#,
        &format!(r#""cacheReadInputTokens":{cached}"#),
    )
}

#[test]
fn the_cached_input_is_what_the_models_read_from_the_cache() {
    for (name, expected) in [
        ("tool-use.jsonl", (70_486, Some(62_979))),
        // 22997 tokens written to the cache and none read from it.
        ("basic-turn.jsonl", (23_528, Some(0))),
        // An empty `modelUsage`.
        ("lost-session.jsonl", (0, None)),
    ] {
        let (_, outcome) = parse_fixture(name);
        assert_eq!(input_side(outcome.usage.as_ref()), expected, "{name}");
    }

    // One model without the figure beside two that report it.
    let (_, outcome) = feed(
        baseline_parser(None, None),
        &[
            r#"{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"ok","total_cost_usd":0.01,"modelUsage":{"a":{"inputTokens":10,"outputTokens":1,"cacheReadInputTokens":300},"b":{"inputTokens":20,"outputTokens":1},"c":{"inputTokens":30,"outputTokens":1,"cacheReadInputTokens":4}}}"#,
        ],
    );
    assert_eq!(input_side(outcome.usage.as_ref()), (364, Some(304)));
}

#[test]
fn a_cached_total_is_diffed_against_the_baselines() {
    let (_, first) = feed(
        baseline_parser(None, None),
        &[&cached_result(100, 5000, 10, 0.01)],
    );
    assert_eq!(input_side(first.usage.as_ref()), (5100, Some(5000)));

    let (_, second) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), first.reported_totals),
        &[&cached_result(150, 11_000, 20, 0.02)],
    );
    assert_eq!(input_side(second.usage.as_ref()), (6050, Some(6000)));
    assert_eq!(
        input_side(second.reported_totals.as_ref()),
        (11_150, Some(11_000))
    );
}

#[test]
fn a_baseline_without_the_cached_total_leaves_it_out_of_one_turn() {
    // As stored by a release that does not know the field.
    let stored: TurnUsage =
        serde_json::from_str(r#"{"input_tokens":5100,"output_tokens":10,"cost_usd":0.01}"#)
            .unwrap();
    let (_, next) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(stored)),
        &[&cached_result(150, 11_000, 20, 0.02)],
    );
    assert_eq!(
        input_side(next.usage.as_ref()),
        (6050, None),
        "the session's 11000 cached tokens are more than the turn's input"
    );

    let (_, after) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), next.reported_totals),
        &[&cached_result(200, 18_000, 30, 0.03)],
    );
    assert_eq!(input_side(after.usage.as_ref()), (7050, Some(7000)));
}

#[test]
fn a_cached_total_below_the_baselines_counts_as_a_restart() {
    // Every other figure is above the baseline's.
    let baseline = TurnUsage {
        cached_input_tokens: Some(3001),
        ..totals(3100, 10, 0.01)
    };
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(baseline)),
        &[&cached_result(1000, 3000, 20, 0.02)],
    );
    assert_eq!(input_side(outcome.usage.as_ref()), (4000, Some(3000)));
    assert_eq!(outcome.usage, outcome.reported_totals);
}

#[test]
fn an_uncached_part_below_the_baselines_counts_as_a_restart() {
    // Every reported figure is above the baseline's; the uncached part of
    // the input is 5000 against 6846.
    let baseline = TurnUsage {
        cached_input_tokens: Some(16_670),
        ..totals(23_516, 118, 0.0107)
    };
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(baseline)),
        &[&cached_result(5000, 250_000, 2000, 0.0412)],
    );
    assert_eq!(input_side(outcome.usage.as_ref()), (255_000, Some(250_000)));
    assert_eq!(outcome.usage, outcome.reported_totals);
}

#[test]
fn resumed_turns_report_the_difference_from_the_previous_totals() {
    let (events, first) = feed_fixture(
        baseline_parser(None, None),
        "resume-cumulative-turn-1.jsonl",
    );
    assert!(
        warnings(&events).is_empty(),
        "a fresh turn has nothing to diff"
    );
    assert_usage(first.usage.as_ref(), &totals(1000, 5, 0.001_025));
    assert_eq!(first.reported_totals, first.usage);

    let (events, second) = feed_fixture(
        baseline_parser(Some(CUMULATIVE_SESSION), first.reported_totals),
        "resume-cumulative-turn-2.jsonl",
    );
    assert!(warnings(&events).is_empty(), "{events:?}");
    assert_usage(second.usage.as_ref(), &totals(2000, 10, 0.002_05));
    assert_usage(
        second.reported_totals.as_ref(),
        &totals(3000, 15, 0.003_075),
    );
    assert_eq!(second.engine_session.as_deref(), Some(CUMULATIVE_SESSION));
}

#[test]
fn a_planted_forks_first_turn_reports_its_own_request_only() {
    // The planted prefix carries the parent's five requests; the anchor
    // hands their totals over as the fork's baseline.
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(totals(5000, 25, 0.005_125))),
        &[&cumulative_result(6000, 30, 0.006_15, "")],
    );
    assert_usage(outcome.usage.as_ref(), &totals(1000, 5, 0.001_025));
    assert_usage(
        outcome.reported_totals.as_ref(),
        &totals(6000, 30, 0.006_15),
    );
}

/// The captured manual `compact_boundary` marker, moved onto the
/// cumulative-report session.
fn compact_marker() -> String {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/claude/compact-manual.jsonl"),
    )
    .unwrap();
    text.lines()
        .find(|line| line.contains(r#""subtype":"compact_boundary""#))
        .unwrap()
        .replace("ca924755-e947-4cb9-8a72-1d56012f9f0d", CUMULATIVE_SESSION)
}

#[test]
fn a_compact_turn_and_the_turn_after_it_each_diff_against_the_prior_totals() {
    let mut parser = baseline_parser(Some(CUMULATIVE_SESSION), Some(totals(4000, 20, 0.0041)));
    let mut events = parser.feed_line(&compact_marker());
    let compactions = parser.take_compactions();
    events.extend(parser.feed_line(&cumulative_result(
        5000,
        25,
        0.005_125,
        r#","local_command":"compact""#,
    )));
    let compacted = parser.finish();
    assert_eq!(
        compactions,
        vec![Compaction {
            tokens_before: 25_699,
            tokens_after: 1_485,
            trigger: Some("manual".to_owned()),
        }]
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::Log(log)
            if log.message.contains("unrecognized engine output"))),
        "{events:?}"
    );
    assert_eq!(compacted.end, Some(TurnEnd::Completed));
    assert_usage(compacted.usage.as_ref(), &totals(1000, 5, 0.001_025));
    assert_usage(
        compacted.reported_totals.as_ref(),
        &totals(5000, 25, 0.005_125),
    );

    let (_, next) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), compacted.reported_totals),
        &[&cumulative_result(6000, 30, 0.006_15, "")],
    );
    assert_usage(next.usage.as_ref(), &totals(1000, 5, 0.001_025));
}

#[test]
fn totals_below_the_baseline_start_a_new_baseline() {
    let reported = totals(1000, 5, 0.001_025);
    for baseline in [
        totals(9000, 45, 0.009_225),
        // One field lower is enough.
        totals(1001, 4, 0.001),
        totals(900, 6, 0.001),
        totals(900, 4, 0.002),
    ] {
        let (_, outcome) = feed(
            baseline_parser(Some(CUMULATIVE_SESSION), Some(baseline)),
            &[&cumulative_result(1000, 5, 0.001_025, "")],
        );
        assert_usage(outcome.usage.as_ref(), &reported);
        assert_usage(outcome.reported_totals.as_ref(), &reported);
    }
}

#[test]
fn a_cost_missing_on_one_side_is_never_diffed() {
    let tokens_only = |input_tokens, output_tokens| TurnUsage {
        input_tokens,
        cached_input_tokens: Some(0),
        output_tokens,
        cost_usd: None,
    };

    // The baseline has no cost: the reported cost is taken whole.
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(tokens_only(900, 4))),
        &[&cumulative_result(1000, 5, 0.001_025, "")],
    );
    assert_usage(outcome.usage.as_ref(), &totals(100, 1, 0.001_025));
    assert_usage(
        outcome.reported_totals.as_ref(),
        &totals(1000, 5, 0.001_025),
    );

    // The report has no cost: the turn has none either.
    let costless =
        cumulative_result(1000, 5, 0.001_025, "").replace(r#""total_cost_usd":0.001025,"#, "");
    assert!(!costless.contains("total_cost_usd"));
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(totals(900, 4, 0.0009))),
        &[&costless],
    );
    assert_eq!(outcome.usage, Some(tokens_only(100, 1)));
    assert_eq!(outcome.reported_totals, Some(tokens_only(1000, 5)));
}

#[test]
fn a_resume_without_a_baseline_takes_the_report_whole_and_warns_once() {
    let result = cumulative_result(2000, 10, 0.002_05, "");
    let (events, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), None),
        &[&result, &result],
    );
    assert_usage(outcome.usage.as_ref(), &totals(2000, 10, 0.002_05));
    assert_eq!(outcome.reported_totals, outcome.usage);
    let warned = warnings(&events);
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(
        warned[0].contains(CUMULATIVE_SESSION) && warned[0].contains("no stored usage baseline"),
        "{warned:?}"
    );
}

/// A claude init line reporting `version` on the cumulative-report session.
fn init_at(version: &str) -> String {
    format!(
        r#"{{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"{version}","session_id":"{CUMULATIVE_SESSION}"}}"#
    )
}

#[test]
fn results_are_always_diffed_against_the_baseline() {
    let baseline = totals(5000, 25, 0.005_125);
    let report = totals(6000, 30, 0.006_15);
    let result = cumulative_result(6000, 30, 0.006_15, "");

    // Both an init-bearing stream and an init-less result diff against the baseline.
    for lines in [vec![init_at("2.1.358"), result.clone()], vec![result]] {
        let (_, cumulative) = feed(
            baseline_parser(Some(CUMULATIVE_SESSION), Some(baseline.clone())),
            &lines.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        assert_usage(cumulative.usage.as_ref(), &totals(1000, 5, 0.001_025));
        assert_usage(cumulative.reported_totals.as_ref(), &report);
    }
}

#[test]
fn a_multi_pair_stream_diffs_its_final_result_against_the_baseline() {
    let session = "9049f8b3-22b2-449f-8f34-0cd7fe29e5cf";
    let (_, outcome) = feed(
        baseline_parser(Some(session), Some(totals(10_000, 100, 0.01))),
        &[
            r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.286","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf"}"#,
            r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"working","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf","total_cost_usd":0.0346843,"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":28,"outputTokens":344,"cacheReadInputTokens":41383,"cacheCreationInputTokens":18707,"costUSD":0.0346843}}}"#,
            r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.286","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf"}"#,
            r#"{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"done","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf","total_cost_usd":0.0388044,"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":38,"outputTokens":503,"cacheReadInputTokens":65934,"cacheCreationInputTokens":19137,"costUSD":0.0388044}}}"#,
        ],
    );
    assert_usage(
        outcome.usage.as_ref(),
        &TurnUsage {
            cached_input_tokens: Some(65_934),
            ..totals(38 + 65_934 + 19_137 - 10_000, 503 - 100, 0.038_804_4 - 0.01)
        },
    );
    assert_usage(
        outcome.reported_totals.as_ref(),
        &TurnUsage {
            cached_input_tokens: Some(65_934),
            ..totals(38 + 65_934 + 19_137, 503, 0.038_804_4)
        },
    );
}

#[test]
fn resumed_and_forked_turns_use_model_usage_since_last_result_without_a_baseline() {
    let line = format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"ok","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":0.0041,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":3000,"outputTokens":20,"cacheReadInputTokens":1000,"cacheCreationInputTokens":0,"costUSD":0.0041,"contextWindow":200000}}}},"model_usage_since_last_result":{{"claude-haiku-4-5-20251001":{{"inputTokens":700,"outputTokens":5,"cacheReadInputTokens":300,"cacheCreationInputTokens":0,"costUSD":0.001025,"contextWindow":200000}}}}}}"#
    );
    // Resumed turn with no stored baseline: per-result delta wins, no
    // missing-baseline warning fires, and reported_totals stays None.
    let (events, outcome) = feed(baseline_parser(Some(CUMULATIVE_SESSION), None), &[&line]);
    assert!(warnings(&events).is_empty(), "{events:?}");
    assert_usage(
        outcome.usage.as_ref(),
        &TurnUsage {
            input_tokens: 1000,
            cached_input_tokens: Some(300),
            output_tokens: 5,
            cost_usd: Some(0.001_025),
        },
    );
    assert!(outcome.reported_totals.is_none());
}

#[test]
fn multi_result_turns_sum_model_usage_since_last_result_deltas() {
    // Two results carrying deltas followed by a follow-up result whose
    // delta object is empty: the deltas sum and the empty object adds zero.
    let r0 = format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"result_index":0,"num_turns":1,"result":"part 1","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":0.00205,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":1800,"outputTokens":10,"cacheReadInputTokens":200,"cacheCreationInputTokens":0,"costUSD":0.00205,"contextWindow":200000}}}},"model_usage_since_last_result":{{"claude-haiku-4-5-20251001":{{"inputTokens":1800,"outputTokens":10,"cacheReadInputTokens":200,"cacheCreationInputTokens":0,"costUSD":0.00205,"contextWindow":200000}}}}}}"#
    );
    let r1 = format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"result_index":1,"num_turns":1,"result":"part 2","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":0.003075,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":2400,"outputTokens":15,"cacheReadInputTokens":600,"cacheCreationInputTokens":0,"costUSD":0.003075,"contextWindow":200000}}}},"model_usage_since_last_result":{{"claude-haiku-4-5-20251001":{{"inputTokens":600,"outputTokens":5,"cacheReadInputTokens":400,"cacheCreationInputTokens":0,"costUSD":0.001025,"contextWindow":200000}}}}}}"#
    );
    let r2 = format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"result_index":2,"num_turns":1,"result":"done","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":0.003075,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":2400,"outputTokens":15,"cacheReadInputTokens":600,"cacheCreationInputTokens":0,"costUSD":0.003075,"contextWindow":200000}}}},"model_usage_since_last_result":{{}}}}"#
    );
    let (events, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(totals(900, 4, 0.001))),
        &[&r0, &r1, &r2],
    );
    assert!(warnings(&events).is_empty(), "{events:?}");
    assert_usage(
        outcome.usage.as_ref(),
        &TurnUsage {
            input_tokens: 3000,
            cached_input_tokens: Some(600),
            output_tokens: 15,
            cost_usd: Some(0.003_075),
        },
    );
    assert!(outcome.reported_totals.is_none());
}

#[test]
fn empty_model_usage_since_last_result_reports_zero_without_baseline_fallback() {
    let line = format!(
        r#"{{"type":"result","subtype":"success","is_error":true,"result_index":0,"num_turns":0,"result":"error","session_id":"{CUMULATIVE_SESSION}","total_cost_usd":0.00205,"modelUsage":{{"claude-sonnet-5-5":{{"inputTokens":1000,"outputTokens":5,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"costUSD":0.00205,"contextWindow":1000000}}}},"model_usage_since_last_result":{{}}}}"#
    );
    let (events, outcome) = feed(baseline_parser(Some(CUMULATIVE_SESSION), None), &[&line]);
    assert!(warnings(&events).is_empty(), "{events:?}");
    assert_usage(
        outcome.usage.as_ref(),
        &TurnUsage {
            input_tokens: 0,
            cached_input_tokens: None,
            output_tokens: 0,
            cost_usd: Some(0.0),
        },
    );
    assert!(outcome.reported_totals.is_none());
}

#[test]
fn missing_model_usage_since_last_result_falls_back_to_baseline() {
    let baseline = totals(3000, 15, 0.003_075);
    let line = cumulative_result(4000, 20, 0.0041, "");
    let (_, outcome) = feed(
        baseline_parser(Some(CUMULATIVE_SESSION), Some(baseline)),
        &[&line],
    );
    assert_usage(outcome.usage.as_ref(), &totals(1000, 5, 0.001_025));
    assert_usage(outcome.reported_totals.as_ref(), &totals(4000, 20, 0.0041));
}

fn denials(events: &[Event]) -> Vec<&ToolDenied> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolDenied(d) => Some(d),
            _ => None,
        })
        .collect()
}

fn finishes(events: &[Event]) -> Vec<&ToolFinished> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(f) => Some(f),
            _ => None,
        })
        .collect()
}

/// Parses a denial capture and checks the shape every one shares: the
/// `Bash` call starts, is denied, and still finishes failed, with one
/// `tool.denied` naming the call and its command. Returns the denial.
fn single_denial(name: &str, expected_command: &str) -> ToolDenied {
    let (events, outcome) = parse_fixture(name);
    let types: Vec<&str> = events.iter().map(Event::wire_type).collect();
    assert_eq!(
        types,
        ["log", "tool.started", "tool.denied", "tool.finished"]
    );
    let [denied] = denials(&events)[..] else {
        panic!("one denial: {events:?}");
    };
    assert_eq!(denied.call_id.as_deref(), Some("toolu_<1>"));
    assert_eq!(denied.tool.as_deref(), Some("bash"));
    assert_eq!(denied.command.as_deref(), Some(expected_command));
    let [finished] = finishes(&events)[..] else {
        panic!("one finish: {events:?}");
    };
    assert_eq!(Some(finished.call_id.as_str()), denied.call_id.as_deref());
    assert!(!finished.ok, "the denied call still finishes failed");
    assert!(finished.error.is_some());
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    denied.clone()
}

// The `dangerous-rm-*` fixtures are live captures from claude 2.1.358
// on claude-sonnet-5-5 (2026-12-27), and `classifier-interrupted` is a
// live capture from claude 2.1.286 on claude-sonnet-5-5 (2026-10-05),
// trimmed to the lines the parser maps; ids, session ids, and paths are
// placeholders.

#[test]
fn a_dont_ask_denial_maps_to_a_rule_denial() {
    let denied = single_denial("dangerous-rm-dontask.jsonl", "rm -rf /workspace/*");
    assert_eq!(denied.kind, DenialKind::Rule);
    assert!(
        denied
            .reason
            .starts_with("Permission to use Bash has been denied because Claude Code is running in don't ask mode."),
        "the record's message is the reason: {}",
        denied.reason
    );
}

#[test]
fn a_safety_check_denial_maps_to_safety_with_the_decision_reason() {
    let denied = single_denial("dangerous-rm-safety-check.jsonl", r#"rm -rf "$D"/*"#);
    assert_eq!(denied.kind, DenialKind::Safety);
    assert_eq!(
        denied.reason,
        r#"Dangerous rm operation on possibly-empty variable path: "$D"/* (empty variable can remove everything) in `rm -rf "$D"/*` (rewrite it as "${D:?}"/* or use a literal path)"#,
        "decision_reason wins over message"
    );
}

#[test]
fn a_hook_denial_maps_to_approval() {
    let denied = single_denial("dangerous-rm-hook.jsonl", "rm -rf /workspace/*");
    assert_eq!(denied.kind, DenialKind::Approval);
    assert_eq!(
        denied.reason,
        "[ctx] the operator denied this command: keep the dummies"
    );
}

#[test]
fn a_classifier_interruption_is_no_denial() {
    let (events, _) = parse_fixture("classifier-interrupted.jsonl");
    assert!(denials(&events).is_empty(), "{events:?}");
    let [finished] = finishes(&events)[..] else {
        panic!("one finish: {events:?}");
    };
    assert_eq!(finished.call_id, "toolu_<1>");
    assert!(!finished.ok);
}

#[test]
fn a_denial_of_an_unannounced_or_non_shell_call_carries_no_command() {
    let (events, _) = feed(
        Box::new(ClaudeParser::default()),
        &[
            r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","tool_use_id":"toolu_01","decision_reason_type":"mode","message":"denied"}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_02","name":"WebFetch","input":{"command":"rm -rf /tmp/x","url":"https://example.com"}}]}}"#,
            r#"{"type":"system","subtype":"permission_denied","tool_name":"WebFetch","tool_use_id":"toolu_02","decision_reason_type":"mode","message":"denied"}"#,
        ],
    );
    let commands: Vec<_> = denials(&events)
        .iter()
        .map(|d| (d.tool.as_deref(), d.command.as_deref()))
        .collect();
    assert_eq!(commands, [(Some("bash"), None), (Some("web_fetch"), None)]);
}

#[test]
fn a_denial_record_without_a_call_or_a_reason_degrades() {
    for line in [
        r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","message":"denied"}"#,
        r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","tool_use_id":"toolu_01","message":""}"#,
    ] {
        let (events, _) = feed(Box::new(ClaudeParser::default()), &[line]);
        assert!(denials(&events).is_empty(), "{line}");
        assert_eq!(warnings(&events).len(), 1, "{line}");
    }
}

// The tagged records below are synthetic: no capture shows a native
// subagent's denial on the parent stream.

#[test]
fn a_tagged_denial_attributes_to_the_node_owning_the_spawning_call() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"a1b2c3","tool_use_id":"toolu_agent","description":"cleanup","task_type":"local_agent"}"#,
    );
    parser.take_native_ops();
    let tagged_call = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"toolu_child","name":"Bash","input":{"command":"rm -rf /"}}]},"parent_tool_use_id":"toolu_agent"}"#;
    let tagged_denial = r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","tool_use_id":"toolu_child","decision_reason_type":"mode","message":"denied","parent_tool_use_id":"toolu_agent"}"#;
    let mut events = parser.feed_line(tagged_call);
    events.extend(parser.feed_line(tagged_denial));
    assert!(denials(&events).is_empty(), "{events:?}");
    let ops = parser.take_native_ops();
    let [NativeOp::Events { key, events }] = ops.as_slice() else {
        panic!("one node-keyed events op: {ops:?}");
    };
    assert_eq!(key, "a1b2c3");
    let [denied] = denials(events)[..] else {
        panic!("one denial: {events:?}");
    };
    assert_eq!(denied.call_id.as_deref(), Some("toolu_child"));
    assert_eq!(denied.command.as_deref(), Some("rm -rf /"));

    // A tag no node owns leaves the denial with the carrying agent.
    let orphan = tagged_denial.replace("toolu_agent", "toolu_other");
    let events = parser.feed_line(&orphan);
    assert_eq!(denials(&events).len(), 1, "{events:?}");
    assert!(parser.take_native_ops().is_empty());

    // So does a tag whose node has closed.
    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"a1b2c3","tool_use_id":"toolu_agent","status":"completed","summary":"ok"}"#,
    );
    parser.take_native_ops();
    let events = parser.feed_line(tagged_denial);
    assert_eq!(denials(&events).len(), 1, "{events:?}");
    assert!(parser.take_native_ops().is_empty());
}

#[test]
fn an_untagged_denial_with_agent_id_attributes_to_the_open_child_node() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"akid01","tool_use_id":"toolu_agent_1","description":"kid","task_type":"local_agent"}"#,
    );
    parser.take_native_ops();
    // The child's Bash call streams inline tagged with the parent tool use,
    // while the denial arrives untagged carrying `agent_id` equal to the
    // child's task id.
    parser.feed_line(
        r#"{"type":"assistant","parent_tool_use_id":"toolu_agent_1","agent_id":"akid01","message":{"content":[{"type":"tool_use","id":"toolu_kid_hook","name":"Bash","input":{"command":"echo kid > /workspace/kid"}}]}}"#,
    );
    let hook_denial = r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","tool_use_id":"toolu_kid_hook","agent_id":"akid01","decision_reason_type":"hook","decision_reason":"[ctx] operator said no","message":"[ctx] operator said no"}"#;
    let events = parser.feed_line(hook_denial);
    assert!(denials(&events).is_empty(), "{events:?}");
    let ops = parser.take_native_ops();
    let [NativeOp::Events { key, events }] = ops.as_slice() else {
        panic!("one child events op: {ops:?}");
    };
    assert_eq!(key, "akid01");
    let [denied] = denials(events)[..] else {
        panic!("one hook denial: {events:?}");
    };
    assert_eq!(denied.call_id.as_deref(), Some("toolu_kid_hook"));
    assert_eq!(denied.tool.as_deref(), Some("bash"));
    assert_eq!(denied.command.as_deref(), Some("echo kid > /workspace/kid"));
    assert_eq!(denied.kind, DenialKind::Approval);
    assert_eq!(denied.reason, "[ctx] operator said no");

    // Mode denial on the same open child node.
    parser.feed_line(
        r#"{"type":"assistant","parent_tool_use_id":"toolu_agent_1","agent_id":"akid01","message":{"content":[{"type":"tool_use","id":"toolu_kid_mode","name":"Bash","input":{"command":"echo denied"}}]}}"#,
    );
    let mode_denial = r#"{"type":"system","subtype":"permission_denied","tool_name":"Bash","tool_use_id":"toolu_kid_mode","agent_id":"akid01","decision_reason_type":"mode","message":"Permission to use Bash has been denied"}"#;
    let events = parser.feed_line(mode_denial);
    assert!(denials(&events).is_empty(), "{events:?}");
    let ops = parser.take_native_ops();
    let [NativeOp::Events { key, events }] = ops.as_slice() else {
        panic!("one child events op: {ops:?}");
    };
    assert_eq!(key, "akid01");
    let [denied] = denials(events)[..] else {
        panic!("one mode denial: {events:?}");
    };
    assert_eq!(denied.call_id.as_deref(), Some("toolu_kid_mode"));
    assert_eq!(denied.command.as_deref(), Some("echo denied"));
    assert_eq!(denied.kind, DenialKind::Rule);

    // Workflow child nodes tracked via `task_progress` also match `agent_id`.
    parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"wf_run_1","tool_use_id":"toolu_wf_1","workflow_name":"flow","task_type":"local_workflow"}"#,
    );
    parser.feed_line(
        r#"{"type":"system","subtype":"task_progress","task_id":"wf_run_1","workflow_progress":[{"type":"workflow_agent","agentId":"awfchild1","label":"step","state":"running"}]}"#,
    );
    parser.take_native_ops();
    let wf_denial = r#"{"type":"system","subtype":"permission_denied","tool_name":"Write","tool_use_id":"toolu_wf_write","agent_id":"awfchild1","decision_reason_type":"mode","message":"denied"}"#;
    let events = parser.feed_line(wf_denial);
    assert!(denials(&events).is_empty(), "{events:?}");
    let ops = parser.take_native_ops();
    let [NativeOp::Events { key, events }] = ops.as_slice() else {
        panic!("one workflow child events op: {ops:?}");
    };
    assert_eq!(key, "awfchild1");
    assert_eq!(denials(events).len(), 1);

    // An unknown agent_id or one whose child already closed falls back to the
    // carrying agent instead of dropping.
    let orphan = hook_denial.replace("akid01", "aunknown");
    let events = parser.feed_line(&orphan);
    assert_eq!(denials(&events).len(), 1, "{events:?}");
    assert!(parser.take_native_ops().is_empty());

    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"akid01","tool_use_id":"toolu_agent_1","status":"completed","summary":"ok"}"#,
    );
    parser.take_native_ops();
    let events = parser.feed_line(hook_denial);
    assert_eq!(denials(&events).len(), 1, "{events:?}");
    assert!(parser.take_native_ops().is_empty());
}

#[test]
fn a_declined_turn_emits_one_divergence_and_harvests_the_served_window() {
    let (events, window, outcome) = parse_fixture_windowed("fallback-refusal.jsonl");
    // The provider re-served the requested Fable turn on Opus; the swap
    // surfaces exactly once, on the first assistant event, as the served
    // id differing from the requested one.
    assert_eq!(
        diverged(&events),
        vec![("claude-fable-5", "claude-opus-4-8")]
    );
    // The window is the served model's real one, harvested from
    // `result.modelUsage["claude-opus-4-8"].contextWindow`.
    assert_eq!(window, Some(1_000_000));
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    // The refusal record and its category never reach the normalized
    // stream: no event carries the claude-shaped refusal vocabulary.
    for event in &events {
        if let Event::Log(log) = event {
            assert!(
                !log.message.contains("refusal") && !log.message.contains("reasoning_extraction"),
                "the refusal record stays raw-log-only: {log:?}"
            );
        }
    }
}

#[test]
fn a_baseline_fable_turn_reports_no_divergence_and_harvests_its_window() {
    let (events, window, _) = parse_fixture_windowed("fallback-baseline.jsonl");
    // A benign Fable turn is served on Fable; served equals requested, so
    // no divergence fires.
    assert!(diverged(&events).is_empty(), "no swap, no divergence");
    // The runtime window still corrects the name rule, which mis-derives
    // an unmapped Fable pin to 200,000 against the real 1,000,000.
    assert_eq!(window, Some(1_000_000));
}

#[test]
fn a_sticky_pair_re_emits_divergence_on_both_turns() {
    // Per-turn parsers, because routing is server-side sticky and each
    // turn independently re-declares the served model; the adapter keeps
    // no cross-turn state.
    let (first, w1, _) = parse_fixture_windowed("fallback-sticky-1.jsonl");
    let (second, w2, _) = parse_fixture_windowed("fallback-sticky-2.jsonl");
    assert_eq!(
        diverged(&first),
        vec![("claude-fable-5", "claude-opus-4-8")]
    );
    assert_eq!(
        diverged(&second),
        vec![("claude-fable-5", "claude-opus-4-8")]
    );
    assert_eq!(w1, Some(1_000_000));
    assert_eq!(w2, Some(1_000_000));
}

#[test]
fn an_auto_compaction_marker_yields_one_record_mid_turn() {
    let (events, compactions, outcome) = parse_fixture_with_compactions("compact-auto.jsonl");

    assert_eq!(
        compactions,
        vec![Compaction {
            tokens_before: 24_823,
            tokens_after: 1_823,
            trigger: Some("auto".to_owned()),
        }]
    );
    // The post-compaction synthetic summary user line is suppressed
    // from the typed stream entirely, and every compaction line -
    // marker, status lines, null-status compact_result line - is
    // recognized.
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::AgentInput(_) | Event::ToolStarted(_) | Event::ToolFinished(_)
        )),
        "the summary line yields no typed events: {events:?}"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::Log(log)
            if log.message.contains("unrecognized engine output"))),
        "no compaction line degrades: {events:?}"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("10"));
}

#[test]
fn a_manual_compaction_before_init_completes_with_no_assistant_output() {
    let (events, compactions, outcome) = parse_fixture_with_compactions("compact-manual.jsonl");

    assert_eq!(
        compactions,
        vec![Compaction {
            tokens_before: 25_699,
            tokens_after: 1_485,
            trigger: Some("manual".to_owned()),
        }]
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentText(_) | Event::AgentInput(_))),
        "the compaction turn carries no assistant output or input: {events:?}"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::Log(log)
            if log.message.contains("unrecognized engine output"))),
        "no compaction line degrades: {events:?}"
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some(""));
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("ca924755-e947-4cb9-8a72-1d56012f9f0d"),
        "the session id harvests even though init is not the first line"
    );
}

#[test]
fn a_marker_missing_token_fields_degrades_without_a_record() {
    let (events, compactions, outcome) = parse_fixture_with_compactions("compact-drift.jsonl");

    assert!(compactions.is_empty(), "no token pair, no record");
    assert!(
        events.iter().any(|e| matches!(e, Event::Log(log)
            if log.level == "warn" && log.message.contains("compact_boundary"))),
        "the marker degrades to log: {events:?}"
    );
    assert_eq!(
        outcome.end,
        Some(TurnEnd::Completed),
        "the turn never fails on a degraded marker"
    );
}

#[test]
fn every_fixture_line_is_recognized() {
    for name in [
        "basic-turn.jsonl",
        "tool-use.jsonl",
        "resume-turn-1.jsonl",
        "resume-turn-2.jsonl",
        "resume-cumulative-turn-1.jsonl",
        "resume-cumulative-turn-2.jsonl",
        "fallback-refusal.jsonl",
        "fallback-baseline.jsonl",
        "fallback-sticky-1.jsonl",
        "fallback-sticky-2.jsonl",
    ] {
        let (events, _) = parse_fixture(name);
        for event in &events {
            if let Event::Log(log) = event {
                assert_eq!(log.level, "info", "no line in {name} degrades: {log:?}");
            }
        }
    }
}

#[test]
fn unknown_stream_shapes_degrade_to_log_without_failing_the_turn() {
    let mut parser = ClaudeParser::default();
    for line in [
        "not json at all",
        r#"{"type":"brand_new_thing","data":1}"#,
        r#"{"type":"system","subtype":"novel_subtype"}"#,
        r#"{"type":"stream_event","event":{"type":"novel_event"}}"#,
        r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"novel_delta"}}}"#,
    ] {
        let events = parser.feed_line(line);
        let [Event::Log(log)] = events.as_slice() else {
            panic!("expected one log event for {line:?}, got {events:?}");
        };
        assert_eq!(log.level, "warn");
        assert!(log.message.contains(line));
    }

    assert!(
        parser
            .feed_line(r#"{"type":"result","subtype":"success","is_error":false,"result":"ok"}"#)
            .is_empty()
    );
    assert_eq!(Box::new(parser).finish().end, Some(TurnEnd::Completed));
}

#[test]
fn background_task_lifecycle_lines_map_to_task_updates() {
    let mut parser = ClaudeParser::default();

    let events = parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"b1g5pzdvg","tool_use_id":"toolu_01VcFiXezvoJT2RXj8aatbd9","description":"ctx wait q1","task_type":"local_bash","uuid":"9df25921-def8-4d7c-b085-ffedce0cb58e","session_id":"06861d95-a1db-4336-ad58-5fa4cdec80d3"}"#,
    );
    let [Event::TaskUpdate(started)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.phase, TaskPhase::Started);
    assert_eq!(started.task_id, "b1g5pzdvg");
    assert_eq!(
        started.call_id.as_deref(),
        Some("toolu_01VcFiXezvoJT2RXj8aatbd9")
    );
    assert_eq!(started.description.as_deref(), Some("ctx wait q1"));
    assert_eq!(started.status, None);
    assert_eq!(started.summary, None);
    assert_eq!(started.usage, None);
    assert!(
        started.agent_id.is_empty(),
        "the runner stamps the agent id"
    );

    // The updated status rides `patch.status` or the top level.
    let events = parser.feed_line(
        r#"{"type":"system","subtype":"task_updated","task_id":"b1g5pzdvg","patch":{"status":"running","start_time":1783897430394},"uuid":"232563a0-2663-47f3-abea-aaf9f951a2f7","session_id":"06861d95-a1db-4336-ad58-5fa4cdec80d3"}"#,
    );
    let [Event::TaskUpdate(updated)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(updated.phase, TaskPhase::Updated);
    assert_eq!(updated.task_id, "b1g5pzdvg");
    assert_eq!(updated.status.as_deref(), Some("running"));
    assert_eq!(updated.call_id, None);

    let events = parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"b1g5pzdvg","tool_use_id":"toolu_01VcFiXezvoJT2RXj8aatbd9","status":"completed","output_file":"/tmp/claude-1000/-workspace/06861d95-a1db-4336-ad58-5fa4cdec80d3/tasks/b1g5pzdvg.output","summary":"ctx wait q1","usage":{"total_tokens":11506,"tool_uses":0,"duration_ms":1409},"uuid":"e8ac2512-b7f1-4cd6-b470-80fe17a0e08e","session_id":"06861d95-a1db-4336-ad58-5fa4cdec80d3"}"#,
    );
    let [Event::TaskUpdate(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(finished.phase, TaskPhase::Finished);
    assert_eq!(finished.task_id, "b1g5pzdvg");
    assert_eq!(
        finished.call_id.as_deref(),
        Some("toolu_01VcFiXezvoJT2RXj8aatbd9")
    );
    assert_eq!(finished.status.as_deref(), Some("completed"));
    assert_eq!(finished.summary.as_deref(), Some("ctx wait q1"));
    assert_eq!(
        finished.usage,
        Some(TaskUsage {
            tokens: 11506,
            tool_uses: 0,
            duration_ms: 1409,
        })
    );

    // task_progress and background_tasks_changed are consumed for node
    // derivation and task bookkeeping; nothing typed rides them.
    let events =
        parser.feed_line(r#"{"type":"system","subtype":"task_progress","task_id":"b1g5pzdvg"}"#);
    assert!(events.is_empty(), "expected no events, got {events:?}");
    let events =
        parser.feed_line(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#);
    assert!(events.is_empty(), "expected no events, got {events:?}");

    // A local_bash task backs no native node.
    assert!(
        parser.take_native_ops().is_empty(),
        "an unrecognized task_type stays plain task traffic"
    );
}

#[test]
fn a_task_line_without_a_task_id_degrades_to_log() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(r#"{"type":"system","subtype":"task_started","status":"x"}"#);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
}

#[test]
fn a_foreground_subagent_derives_a_native_node() {
    let (events, ops, outcome) = parse_fixture_with_ops("native-foreground.jsonl");

    assert!(
        !events.iter().any(|e| matches!(e, Event::TaskUpdate(_))),
        "a node-backed task puts no task.update on the carrying stream"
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
            ..
        },
        NativeOp::Update {
            key: k1,
            update: started,
        },
        NativeOp::Update {
            key: k2,
            update: updated,
        },
        NativeOp::Update {
            key: k3,
            update: finished,
        },
        NativeOp::Close { key: k4, end },
    ] = ops.as_slice()
    else {
        panic!("unexpected ops: {ops:#?}");
    };
    assert_eq!(key, "a8f5c421f926daf89");
    assert_eq!(parent, &None);
    assert!(
        !turn_live,
        "a task-start open announces the node; the stream carries no engine turn for it"
    );
    assert_eq!(name.as_deref(), Some("Simple test agent"));
    assert_eq!(model, &None);
    assert_eq!((*phase_index, phase_title.as_deref()), (None, None));
    assert_eq!(
        transcript.as_deref(),
        Some(
            "projects/-workspace/9614ae75-655b-42fe-8a18-4702398c6932/subagents/agent-a8f5c421f926daf89.jsonl"
        ),
        "the sidechain path derives from the fixed cwd slug, the harvested session, and the task id"
    );
    for k in [k1, k2, k3, k4] {
        assert_eq!(k, key);
    }
    assert_eq!(started.phase, TaskPhase::Started);
    assert_eq!(started.task_id, "a8f5c421f926daf89");
    assert_eq!(
        started.call_id.as_deref(),
        Some("toolu_016T7dgJpZyi1toy8CbKFmxn")
    );
    assert!(
        started.agent_id.is_empty(),
        "the session layer stamps the node's id"
    );
    assert_eq!(updated.phase, TaskPhase::Updated);
    assert_eq!(updated.status.as_deref(), Some("completed"));
    assert_eq!(finished.phase, TaskPhase::Finished);
    assert_eq!(finished.status.as_deref(), Some("completed"));
    assert_eq!(finished.summary.as_deref(), Some("ok"));
    assert_eq!(
        finished.usage,
        Some(TaskUsage {
            tokens: 10890,
            tool_uses: 0,
            duration_ms: 1392,
        })
    );
    assert_eq!(
        end,
        &NativeEnd::Completed {
            message: Some("ok".to_owned())
        }
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_background_subagent_derives_a_native_node_with_ptid_suppressed() {
    let (events, ops, outcome) = parse_fixture_with_ops("native-background.jsonl");

    assert!(
        !events.iter().any(|e| matches!(e, Event::TaskUpdate(_))),
        "a node-backed task puts no task.update on the carrying stream"
    );
    // The child's inline PTID traffic stays off the typed stream: its
    // "ok" snapshot never surfaces as the parent's text.
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.r#final == Some(true) && t.text == "ok")),
        "interior child text leaked into the typed stream"
    );
    let [
        NativeOp::Open {
            key, parent, name, ..
        },
        NativeOp::Update {
            update: started, ..
        },
        NativeOp::Update {
            update: updated, ..
        },
        NativeOp::Update {
            update: finished, ..
        },
        NativeOp::Close { key: closed, end },
    ] = ops.as_slice()
    else {
        panic!("unexpected ops: {ops:#?}");
    };
    assert_eq!(key, "a827a20bcc07a0067");
    assert_eq!(parent, &None);
    assert_eq!(name.as_deref(), Some("Test background agent response"));
    assert_eq!(started.phase, TaskPhase::Started);
    assert_eq!(updated.status.as_deref(), Some("completed"));
    assert_eq!(finished.phase, TaskPhase::Finished);
    assert_eq!(
        finished.usage,
        Some(TaskUsage {
            tokens: 10304,
            tool_uses: 0,
            duration_ms: 1408,
        })
    );
    assert_eq!(closed, key);
    assert_eq!(
        end,
        &NativeEnd::Completed {
            message: Some("ok".to_owned())
        }
    );
    assert_eq!(
        outcome.final_text.as_deref(),
        Some("The background agent has completed successfully. Its result is: **ok**"),
        "the parent's own final text survives the suppression"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one captured stream drives the whole derivation sequence"
)]
fn a_workflow_derives_a_run_node_and_phase_tagged_children() {
    let (events, ops, outcome) = parse_fixture_with_ops("native-workflow.jsonl");

    assert!(
        !events.iter().any(|e| matches!(e, Event::TaskUpdate(_))),
        "workflow task traffic rides node-attributed ops only"
    );
    let [
        NativeOp::Open {
            key: run,
            parent: None,
            name: run_name,
            model: None,
            transcript: run_transcript,
            ..
        },
        NativeOp::Update {
            update: run_started,
            ..
        },
        NativeOp::Open {
            key: child1,
            parent: p1,
            name: label1,
            model: m1,
            phase_index: pi1,
            phase_title: pt1,
            transcript: t1,
            turn_live: live1,
            ..
        },
        NativeOp::Update {
            key: u1,
            update: child1_start,
        },
        NativeOp::Update {
            update: child1_done,
            ..
        },
        NativeOp::Close {
            key: c1,
            end: child1_end,
        },
        NativeOp::Open {
            key: child2,
            parent: p2,
            phase_index: pi2,
            phase_title: pt2,
            transcript: t2,
            ..
        },
        NativeOp::Update {
            update: child2_start,
            ..
        },
        NativeOp::Update {
            update: child2_done,
            ..
        },
        NativeOp::Close {
            key: c2,
            end: child2_end,
        },
        NativeOp::Update {
            update: run_updated,
            ..
        },
        NativeOp::Update {
            update: run_finished,
            ..
        },
        NativeOp::Close {
            key: run_closed,
            end: run_end,
        },
    ] = ops.as_slice()
    else {
        panic!("unexpected ops: {ops:#?}");
    };

    assert_eq!(run, "wfgujqdrm");
    assert_eq!(run_name.as_deref(), Some("test-workflow"));
    assert_eq!(run_started.phase, TaskPhase::Started);
    assert_eq!(
        run_transcript, &None,
        "the run node has no per-node transcript file"
    );

    // Children open from their first workflow_progress appearance,
    // phase-tagged and modeled from the entry, parented under the run.
    assert_eq!(child1, "a70face798cea205f");
    assert_eq!(p1.as_deref(), Some("wfgujqdrm"));
    assert!(
        !live1,
        "a progress-entry open announces the node; the stream carries no engine turn for it"
    );
    assert_eq!(label1.as_deref(), Some("Reply with only the word ok"));
    assert_eq!(m1.as_deref(), Some("claude-haiku-4-5-20251001"));
    assert_eq!((*pi1, pt1.as_deref()), (Some(1), Some("Agent 1")));
    // The run id comes from the launch tool_result; the child paths
    // nest under its wf_<run> dir.
    assert_eq!(
        t1.as_deref(),
        Some(
            "projects/-workspace/a8d24a94-3c85-4778-aa48-0403af43c33a/subagents/workflows/wf_1517b156-499/agent-a70face798cea205f.jsonl"
        )
    );
    assert_eq!(child2, "aac1442b1d80f0544");
    assert_eq!(p2.as_deref(), Some("wfgujqdrm"));
    assert_eq!((*pi2, pt2.as_deref()), (Some(2), Some("Agent 2")));
    assert_eq!(
        t2.as_deref(),
        Some(
            "projects/-workspace/a8d24a94-3c85-4778-aa48-0403af43c33a/subagents/workflows/wf_1517b156-499/agent-aac1442b1d80f0544.jsonl"
        )
    );

    // Child updates carry the run's task id and phase updated; the
    // terminal state rides the close, never a finished phase.
    for update in [child1_start, child2_start] {
        assert_eq!(update.task_id, "wfgujqdrm");
        assert_eq!(update.phase, TaskPhase::Updated);
        assert_eq!(update.status.as_deref(), Some("start"));
        assert_eq!(
            update.description.as_deref(),
            Some("Reply with only the word ok")
        );
        assert_eq!(update.usage, None);
    }
    assert_eq!(u1, child1);
    assert_eq!(child1_done.status.as_deref(), Some("done"));
    assert_eq!(child1_done.summary.as_deref(), Some("ok"));
    assert_eq!(
        child1_done.usage,
        Some(TaskUsage {
            tokens: 8950,
            tool_uses: 0,
            duration_ms: 1308,
        })
    );
    assert_eq!(c1, child1);
    assert_eq!(
        child1_end,
        &NativeEnd::Completed {
            message: Some("ok".to_owned())
        }
    );
    assert_eq!(child2_done.status.as_deref(), Some("done"));
    assert_eq!(c2, child2);
    assert_eq!(
        child2_end,
        &NativeEnd::Completed {
            message: Some("ok".to_owned())
        }
    );

    // The run closes at its notification, the summary riding both the
    // finished update and the close message.
    assert_eq!(run_updated.status.as_deref(), Some("completed"));
    assert_eq!(run_finished.phase, TaskPhase::Finished);
    let summary = "Dynamic workflow \"Run two agents sequentially with haiku model\" completed";
    assert_eq!(run_finished.summary.as_deref(), Some(summary));
    assert_eq!(
        run_finished.usage,
        Some(TaskUsage {
            tokens: 17901,
            tool_uses: 0,
            duration_ms: 2545,
        })
    );
    assert_eq!(run_closed, run);
    assert_eq!(
        run_end,
        &NativeEnd::Completed {
            message: Some(summary.to_owned())
        }
    );
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
}

#[test]
fn a_failed_task_notification_closes_the_node_failed() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"t9","task_type":"local_agent","description":"doomed"}"#,
    );
    parser.take_native_ops();

    let events = parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"t9","status":"failed","summary":"it broke"}"#,
    );
    assert!(events.is_empty(), "expected no events, got {events:?}");
    let ops = parser.take_native_ops();
    let [
        NativeOp::Update { update, .. },
        NativeOp::Close { key, end },
    ] = ops.as_slice()
    else {
        panic!("unexpected ops: {ops:#?}");
    };
    assert_eq!(update.phase, TaskPhase::Finished);
    assert_eq!(update.summary.as_deref(), Some("it broke"));
    assert_eq!(key, "t9");
    assert_eq!(
        end,
        &NativeEnd::Failed {
            cause: StopCause::Error,
            message: "failed: it broke".to_owned()
        }
    );
}

#[test]
fn a_sidechain_transcript_normalizes_under_the_locked_mapping() {
    let mut parser = ClaudeParser::default();
    let per_line: Vec<Vec<Event>> = sidechain_lines("native-sidechain-subagent.jsonl")
        .iter()
        .map(|line| parser.feed_transcript_line("a887be1d8efe890e3", line))
        .collect();

    // The first user text line is the node's prompt, its opening
    // agent.input; the session layer stamps the node's id.
    let [Event::AgentInput(prompt)] = per_line[0].as_slice() else {
        panic!("unexpected events for the prompt line: {:?}", per_line[0]);
    };
    assert_eq!(
        prompt.text,
        "Count from 1 to 10, one number per line, thinking briefly between each number. \
         Then tell me you are done."
    );
    assert!(prompt.agent_id.is_empty());

    // Attachment lines are raw-log-only: no typed event, no log noise.
    assert!(per_line[1].is_empty(), "got {:?}", per_line[1]);
    assert!(per_line[2].is_empty(), "got {:?}", per_line[2]);

    // Assistant snapshots normalize as whole final text frames; this
    // capture's thinking blocks are signature-only, so they yield
    // nothing, like the parent stream's.
    let texts: Vec<&str> = per_line
        .iter()
        .flatten()
        .filter_map(|e| match e {
            Event::AgentText(t) => {
                assert_eq!(t.r#final, Some(true));
                Some(t.text.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(texts.len(), 11, "one text frame per assistant message");
    assert_eq!(texts[0], "1");
    assert_eq!(texts[10], "I am done.");
    assert!(
        !per_line
            .iter()
            .flatten()
            .any(|e| matches!(e, Event::AgentReasoning(_) | Event::Log(_))),
        "empty thinking and attachments yield nothing"
    );

    // The child's conversation never bleeds into the parent's outcome.
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.final_text, None);
}

#[test]
fn a_workflow_agents_sidechain_normalizes_the_same_way() {
    let mut parser = ClaudeParser::default();
    let events: Vec<Event> = sidechain_lines("native-sidechain-workflow-agent.jsonl")
        .iter()
        .flat_map(|line| parser.feed_transcript_line("a70face798cea205f", line))
        .collect();

    let [Event::AgentInput(prompt), Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(prompt.text, "Reply with only the word ok");
    assert_eq!(text.text, "ok");
}

#[test]
fn sidechain_thinking_and_tool_pairs_normalize_like_the_parent_streams() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_transcript_line(
        "k1",
        r#"{"isSidechain":true,"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"count carefully"},{"type":"tool_use","id":"toolu_s1","name":"Edit","input":{"file_path":"/workspace/a.rs"}}]}}"#,
    );
    let [Event::AgentReasoning(reasoning), Event::ToolStarted(tool)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(reasoning.summary, "count carefully");
    assert_eq!(tool.call_id, "toolu_s1");
    assert_eq!(tool.tool, "edit", "tool names normalize");
    assert_eq!(tool.args["file_path"], "/workspace/a.rs");

    // The tool_result-bearing user line closes the pair exactly as the
    // parent stream's would.
    let events = parser.feed_transcript_line(
        "k1",
        r#"{"isSidechain":true,"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_s1","content":"ok","is_error":false}]}}"#,
    );
    let [Event::ToolFinished(finish)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(finish.call_id, "toolu_s1");
    assert!(finish.ok);

    // A compacted sidechain's transcript-twin summary stays raw-log-only.
    let events = parser.feed_transcript_line(
        "k1",
        r#"{"isSidechain":true,"type":"user","isCompactSummary":true,"message":{"role":"user","content":"This session is being continued from a previous conversation."}}"#,
    );
    assert!(
        events.is_empty(),
        "the compact summary yields no events: {events:?}"
    );
}

#[test]
fn child_mcp_tool_starts_carry_the_display_name_from_tagged_tool_use_meta() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"task_started","task_id":"akidmcp","tool_use_id":"toolu_spawn","description":"kid","task_type":"local_agent"}"#,
    );
    parser.take_native_ops();
    // The parent stream carries `tool_use_meta` on the tagged child frame.
    parser.feed_line(
        r#"{"type":"assistant","parent_tool_use_id":"toolu_spawn","agent_id":"akidmcp","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_kid_mcp","name":"mcp__kit__ping","input":{}}]},"tool_use_meta":[{"id":"toolu_kid_mcp","display_name":"Ping Title","server_display_name":"kit","tool_name":"ping"},{"id":"toolu_kid_override","display_name":"Parent Title"},{"id":"toolu_kid_empty","display_name":""}]}"#,
    );
    // The child's sidechain transcript line lacks `tool_use_meta` and picks up
    // the label harvested from the parent stream; a label on the sidechain line
    // itself wins, and empty labels are ignored.
    let events = parser.feed_transcript_line(
        "akidmcp",
        r#"{"isSidechain":true,"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_kid_mcp","name":"mcp__kit__ping","input":{}},{"type":"tool_use","id":"toolu_kid_override","name":"mcp__kit__other","input":{}},{"type":"tool_use","id":"toolu_kid_empty","name":"mcp__kit__blank","input":{}}]},"tool_use_meta":[{"id":"toolu_kid_override","display_name":"Sidechain Title"}]}"#,
    );
    assert_eq!(
        display_names(&events),
        vec![
            ("mcp__kit__ping", Some("Ping Title")),
            ("mcp__kit__other", Some("Sidechain Title")),
            ("mcp__kit__blank", None),
        ]
    );
}

#[test]
fn sidechain_format_drift_degrades_that_node_only() {
    let mut parser = ClaudeParser::default();
    let text_line = r#"{"isSidechain":true,"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"ok"}]}}"#;

    assert!(parser.feed_transcript_line("k1", "not json").is_empty());
    assert!(
        parser.feed_transcript_line("k1", text_line).is_empty(),
        "the drifted node's feed stays dead"
    );
    let events = parser.feed_transcript_line("k2", text_line);
    assert!(
        matches!(events.as_slice(), [Event::AgentText(t)] if t.text == "ok"),
        "another node's feed is untouched: {events:?}"
    );
}

#[test]
fn parent_tagged_interior_traffic_degrades_to_log() {
    let mut parser = ClaudeParser::default();
    // A background task's interior traffic streams inline in the
    // parent's stdout tagged with the spawning tool use; it is not the
    // parent's conversation.
    let events = parser.feed_line(
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"interior"}],"usage":{"input_tokens":5,"cache_read_input_tokens":11000,"output_tokens":2}},"parent_tool_use_id":"toolu_01R7PzLSZ5UK2R4u92w6iX4f","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf"}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one log event, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(
        parser.occupancy(),
        None,
        "interior traffic does not feed the occupancy gauge"
    );
    assert_eq!(
        Box::new(parser).finish().final_text,
        None,
        "interior text is not the parent's"
    );
}

#[test]
fn the_final_result_of_a_multi_pair_stream_classifies_the_turn() {
    // A background task's completion notification can drive the process
    // through a second init + result pair on the same stdout; the final
    // result settles the turn from its cumulative modelUsage.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.201","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf"}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"The agent is now working in the background.","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf","total_cost_usd":0.0346843,"usage":{"input_tokens":18,"cache_creation_input_tokens":7219,"cache_read_input_tokens":41383,"output_tokens":302},"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":28,"outputTokens":344,"cacheReadInputTokens":41383,"cacheCreationInputTokens":18707,"costUSD":0.0346843}}}"#,
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.201","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf"}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"The background agent has completed successfully.","session_id":"9049f8b3-22b2-449f-8f34-0cd7fe29e5cf","total_cost_usd":0.0388044,"usage":{"input_tokens":10,"cache_creation_input_tokens":430,"cache_read_input_tokens":24551,"output_tokens":159},"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":38,"outputTokens":503,"cacheReadInputTokens":65934,"cacheCreationInputTokens":19137,"costUSD":0.0388044}}}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();

    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        outcome.final_text.as_deref(),
        Some("The background agent has completed successfully.")
    );
    let usage = outcome.usage.unwrap();
    // The final result's modelUsage is cumulative across the pairs:
    // inputTokens + cacheReadInputTokens + cacheCreationInputTokens.
    assert_eq!(usage.input_tokens, 38 + 65_934 + 19_137);
    assert_eq!(
        usage.output_tokens, 503,
        "the per-pair result usage (159) is never the turn total"
    );
    assert!((usage.cost_usd.unwrap() - 0.038_804_4).abs() < 1e-9);
}

#[test]
fn streaming_keepalive_pings_are_dropped() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(
        r#"{"type":"stream_event","event":{"type":"ping"},"session_id":"06861d95-a1db-4336-ad58-5fa4cdec80d3","parent_tool_use_id":null,"uuid":"9df25921-def8-4d7c-b085-ffedce0cb58e"}"#,
    );
    assert!(events.is_empty(), "expected no events, got {events:?}");
}

#[test]
fn a_snapshot_backfills_text_the_delta_stream_dropped() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"dropped by deltas"}]}}"#,
    );
    let [Event::AgentText(text)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(text.text, "dropped by deltas");
    assert_eq!(text.r#final, Some(true));
}

#[test]
fn session_ids_are_harvested_only_when_valid_and_latest_wins() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(r#"{"type":"system","subtype":"init","session_id":"nope"}"#);
    parser.feed_line(
        r#"{"type":"system","subtype":"status","status":"requesting","session_id":"a77f10c8-797c-489d-81b8-e1a16d4eedf4"}"#,
    );
    parser.feed_line(
        r#"{"type":"result","subtype":"success","is_error":false,"session_id":"5dee42c4-1ea8-4927-b3f2-13edbb2bceb9"}"#,
    );
    let outcome = Box::new(parser).finish();
    assert_eq!(
        outcome.engine_session.as_deref(),
        Some("5dee42c4-1ea8-4927-b3f2-13edbb2bceb9")
    );
}

#[test]
fn an_api_retry_surfaces_as_engine_retrying() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(
        r#"{"type":"system","subtype":"api_retry","attempt":2,"retry_delay_ms":4000,"error":"overloaded_error"}"#,
    );
    let [Event::EngineRetrying(retry)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(retry.attempt, 2);
    assert_eq!(retry.detail, "overloaded_error (retrying in 4000 ms)");
}

#[test]
fn an_allowed_rate_limit_event_is_silent_and_a_rejected_one_logs() {
    let mut parser = ClaudeParser::default();
    assert!(
        parser
            .feed_line(
                r#"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
            )
            .is_empty()
    );
    let events = parser.feed_line(
        r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
    );
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("rejected"));
    assert!(log.message.contains("2026-07-05T09:00:00Z"));
}

#[test]
fn a_rejected_rate_limit_event_flags_the_turn_with_its_reset() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
    );
    let allowed = Box::new(parser).finish();
    assert_eq!(allowed.rate_limit, None, "an allowed status is no signal");

    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
    );
    let outcome = Box::new(parser).finish();
    let signal = outcome.rate_limit.expect("a rejected status is the signal");
    assert_eq!(signal.reset_unix, Some(1_783_242_000));
    assert!(signal.detail.contains("five_hour"));
}

#[test]
fn an_allowed_warning_or_unknown_rate_limit_status_never_flags() {
    let captured = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/claude/compact-auto.jsonl"),
    )
    .unwrap();
    let warning = captured
        .lines()
        .find(|line| line.contains(r#""status":"allowed_warning""#))
        .unwrap();
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(warning);
    assert!(events.is_empty(), "unexpected events: {events:?}");
    assert_eq!(Box::new(parser).finish().rate_limit, None);

    // The captured line with only its status changed to an unknown value.
    let unknown = warning.replace(r#""status":"allowed_warning""#, r#""status":"throttled""#);
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(&unknown);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(log.message.contains("throttled (seven_day)"));
    assert_eq!(Box::new(parser).finish().rate_limit, None);
}

#[test]
fn a_rate_limit_flavored_api_retry_flags_the_turn() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error":"overloaded_error"}"#,
    );
    parser.feed_line(
        r#"{"type":"system","subtype":"api_retry","attempt":2,"error":"429 rate limit exceeded"}"#,
    );
    let outcome = Box::new(parser).finish();
    let signal = outcome
        .rate_limit
        .expect("a rate-limit retry is the signal");
    assert_eq!(signal.reset_unix, None);
    assert!(signal.detail.contains("rate limit"));

    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error":"overloaded_error"}"#,
    );
    assert_eq!(
        Box::new(parser).finish().rate_limit,
        None,
        "a transient overload retry is engine-death material, not a rate limit"
    );
}

/// Parses the exhausted-overload fixture with its `result` line's
/// `"api_error_status":529` replaced by `status`.
fn exhausted_overload_with_status(status: &str) -> TurnOutcome {
    let captured = fs::read_to_string(common_turn::fixture_path(
        "claude",
        "exhausted-overload-synthetic.jsonl",
    ))
    .unwrap();
    let mut parser = ClaudeParser::default();
    for line in captured.lines() {
        parser.feed_line(&line.replace(
            r#""api_error_status":529"#,
            &format!(r#""api_error_status":{status}"#),
        ));
    }
    Box::new(parser).finish()
}

#[test]
fn an_exhausted_overload_result_flags_the_overload_and_clears_the_rate_limit() {
    // Synthetic stream: basic-turn.jsonl's 2.1.201 prologue, a recovered
    // 429 retry, two overload retries, then the exhausted-retry synthetic
    // assistant and a zero-usage `result` carrying the exhausted-retry
    // fields claude 2.1.286 emits (`is_error`, `api_error_status` 529,
    // `terminal_reason` `api_error`).
    let (_, outcome) = parse_fixture("exhausted-overload-synthetic.jsonl");
    assert_eq!(
        outcome.rate_limit, None,
        "the overload clears the recovered 429 retry's flag"
    );
    let signal = outcome.overload.expect("the 529 result is the signal");
    assert!(
        signal.detail.starts_with("API Error: 529"),
        "{}",
        signal.detail
    );

    // With no status, the turn's latest retry decides.
    let outcome = exhausted_overload_with_status("null");
    assert_eq!(outcome.rate_limit, None);
    assert!(outcome.overload.is_some());

    // A recovered overload retry does not label an unrelated failure.
    let outcome = exhausted_overload_with_status("400");
    assert_eq!(outcome.overload, None);
}

#[test]
fn overload_result_with_status_529_does_not_require_api_error_terminal_reason() {
    // Missing terminal_reason still preserves the overload signal on status 529.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-opus-5-6","claude_code_version":"2.1.358","session_id":"11111111-2222-3333-4444-555555555555"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error_status":529,"error":"overloaded_error"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":529,"message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 529 overloaded"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"api_error_status":529,"result":"API Error: 529 overloaded","session_id":"11111111-2222-3333-4444-555555555555"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit, None);
    let signal = outcome
        .overload
        .expect("status 529 result without terminal_reason sets overload");
    assert!(
        signal.detail.starts_with("API Error: 529"),
        "{}",
        signal.detail
    );

    // A non-api_error terminal_reason with explicit status 529 still sets overload.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-opus-5-6","claude_code_version":"2.1.358","session_id":"11111111-2222-3333-4444-555555555555"}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"api_error_status":529,"terminal_reason":"other","result":"API Error: 529 overloaded","session_id":"11111111-2222-3333-4444-555555555555"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit, None);
    assert!(
        outcome.overload.is_some(),
        "status 529 result with non-api_error terminal_reason sets overload"
    );

    // Without a numeric status, the retry fallback still requires terminal_reason "api_error".
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-opus-5-6","claude_code_version":"2.1.358","session_id":"11111111-2222-3333-4444-555555555555"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error_status":529,"error":"overloaded_error"}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"other","result":"stopped","session_id":"11111111-2222-3333-4444-555555555555"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.overload, None);
}

#[test]
fn a_synthetic_assistant_model_never_triggers_divergence_or_overwrites_served_model() {
    let (events, _) = parse_fixture("exhausted-overload-synthetic.jsonl");
    assert!(
        diverged(&events).is_empty(),
        "synthetic error assistant frames must not emit agent.model_diverged: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Log(log) if log.message.contains("<synthetic>"))),
        "synthetic model id must not leak into runtime-window logs: {events:?}"
    );

    // After a real served model, a later synthetic error frame keeps the
    // real served model intact and emits no false divergence.
    let mut parser = ClaudeParser::default();
    let mut events = Vec::new();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-opus-5-6","claude_code_version":"2.1.358","session_id":"11111111-2222-3333-4444-555555555555"}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-opus-5-6","role":"assistant","content":[{"type":"text","text":"working"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m2","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 529"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"result":"API Error: 529","session_id":"11111111-2222-3333-4444-555555555555","total_cost_usd":0.01,"modelUsage":{"claude-opus-5-6":{"inputTokens":10,"outputTokens":5,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"contextWindow":1000000}}}"#,
    ] {
        events.extend(parser.feed_line(line));
    }
    assert!(diverged(&events).is_empty(), "{events:?}");
    assert_eq!(parser.context_window(), Some(1_000_000));
}

#[test]
fn informational_warning_logs_and_other_system_subtypes_stay_silent() {
    let mut parser = ClaudeParser::default();
    let silent_lines = [
        r#"{"type":"system","subtype":"informational","content":"Raised this conversation's auto-compact window from 400k to 431.9k tokens","level":"notice","tag":"auto_compact_window"}"#,
        r#"{"type":"system","subtype":"model_fallback","trigger":"model_not_found","original_model":"claude-opus-5-6","fallback_model":"claude-opus-5-5","content":"Switched to Opus 5.5 because Opus 5.6 is not available"}"#,
        r#"{"type":"system","subtype":"model_refusal_no_fallback","original_model":"claude-fable-5-1","content":""}"#,
    ];
    for line in silent_lines {
        let events = parser.feed_line(line);
        assert!(
            events.is_empty(),
            "expected silent for {line}, got {events:?}"
        );
    }

    let warning_line = r#"{"type":"system","subtype":"informational","content":"Context window nearly full","level":"warning"}"#;
    let events = parser.feed_line(warning_line);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one warn log, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert_eq!(log.message, "Context window nearly full");

    let empty_warning = r#"{"type":"system","subtype":"informational","level":"warning"}"#;
    let events = parser.feed_line(empty_warning);
    let [Event::Log(log)] = events.as_slice() else {
        panic!("expected one warn log for empty warning, got {events:?}");
    };
    assert_eq!(log.level, "warn");
    assert!(!log.message.contains("unrecognized engine output"));
}

#[test]
fn the_harvested_session_id_is_readable_mid_turn() {
    let mut parser = ClaudeParser::default();
    assert_eq!(parser.engine_session(), None);
    parser.feed_line(
        r#"{"type":"system","subtype":"init","session_id":"11111111-2222-3333-4444-555555555555","model":"haiku","claude_code_version":"2.1.0"}"#,
    );
    assert_eq!(
        parser.engine_session().as_deref(),
        Some("11111111-2222-3333-4444-555555555555"),
        "the id is available before the turn ends"
    );
}

#[test]
fn result_errors_classify_interrupted_versus_failed() {
    let cases = [
        (
            r#"{"type":"result","subtype":"error_during_execution","is_error":false,"errors":["Request was aborted."]}"#,
            TurnEnd::Interrupted,
        ),
        (
            r#"{"type":"result","subtype":"error_during_execution","is_error":true,"errors":["The user interrupted the turn"]}"#,
            TurnEnd::Interrupted,
        ),
        (
            r#"{"type":"result","subtype":"error_during_execution","is_error":true,"errors":["Operation canceled"]}"#,
            TurnEnd::Interrupted,
        ),
        (
            r#"{"type":"result","subtype":"error_during_execution","is_error":true,"errors":["API connection lost"]}"#,
            TurnEnd::Failed,
        ),
        (
            r#"{"type":"result","subtype":"error_max_turns","is_error":true}"#,
            TurnEnd::Failed,
        ),
    ];
    for (line, expected) in cases {
        let mut parser = ClaudeParser::default();
        parser.feed_line(line);
        assert_eq!(
            Box::new(parser).finish().end,
            Some(expected),
            "classification for {line}"
        );
    }
}

#[test]
fn a_resume_of_a_missing_conversation_flags_lost_session() {
    let (_, outcome) = parse_fixture("lost-session.jsonl");
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.lost_session);
}

#[test]
fn lost_session_needs_the_pre_init_zero_turn_error_shape() {
    let lost =
        fs::read_to_string(common_turn::fixture_path("claude", "lost-session.jsonl")).unwrap();
    let lost = lost.trim_end();
    let swap = |from: &str, to: &str| {
        assert!(lost.contains(from), "fixture carries {from}");
        lost.replace(from, to)
    };
    let init = r#"{"type":"system","subtype":"init","model":"haiku"}"#;
    let success = swap(
        r#""subtype":"error_during_execution""#,
        r#""subtype":"success""#,
    );
    let one_turn = swap(r#""num_turns":0"#, r#""num_turns":1"#);
    let other_error = swap(
        r#""errors":["No conversation found with session ID: 44444444-4444-4444-8444-444444444444"]"#,
        r#""errors":["API connection lost"]"#,
    );
    let not_error = swap(r#""is_error":true"#, r#""is_error":false"#);
    for lines in [
        vec![init, lost],
        vec![success.as_str()],
        vec![one_turn.as_str()],
        vec![other_error.as_str()],
        vec![not_error.as_str()],
    ] {
        let (_, outcome) = feed(Box::new(ClaudeParser::default()), &lines);
        assert!(!outcome.lost_session, "{lines:?}");
    }
}

#[test]
fn failed_tool_results_carry_the_error_text() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_x","is_error":true,"content":"command not found"}]}}"#,
    );
    let [Event::ToolFinished(finished)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert!(!finished.ok);
    assert_eq!(finished.error.as_deref(), Some("command not found"));
    assert_eq!(finished.result, None);
}

#[test]
fn unknown_tool_names_lowercase() {
    let mut parser = ClaudeParser::default();
    let events = parser.feed_line(
        r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_y","name":"NotebookEdit","input":{}}]}}"#,
    );
    let [Event::ToolStarted(started)] = events.as_slice() else {
        panic!("unexpected events: {events:?}");
    };
    assert_eq!(started.tool, "notebookedit");
}

fn profile_in(dir: &Path) -> ctx::engine::Profile {
    ctx::engine::Profile {
        name: "default".to_owned(),
        dir: dir.to_owned(),
    }
}

#[tokio::test]
async fn auth_status_reports_a_missing_credentials_file_as_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let status = ClaudeEngine::new()
        .auth_status(&profile_in(dir.path()))
        .await
        .unwrap();
    assert_eq!(status, ctx::engine::AuthStatus::Unauthenticated);
}

#[tokio::test]
async fn auth_status_reads_only_the_oauth_expiry() {
    let dir = tempfile::tempdir().unwrap();
    let engine = ClaudeEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join(".credentials.json");

    // A lapsed access token with a refresh token is still usable: claude
    // renews it in place on next use, so this is not a re-login.
    let refreshable = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "refreshToken": "r",
        "expiresAt": 1_000,
        "scopes": ["user:inference"],
        "subscriptionType": "max",
        "rateLimitTier": "default",
    }});
    fs::write(&path, refreshable.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Authenticated
    );

    // A lapsed access token with no refresh token needs a fresh login.
    let expired = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "expiresAt": 1_000,
    }});
    fs::write(&path, expired.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Expired
    );

    // An empty refresh token is not a usable refresh token.
    let empty_refresh = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "refreshToken": "",
        "expiresAt": 1_000,
    }});
    fs::write(&path, empty_refresh.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Expired
    );

    // Unix ms in 2100.
    let valid = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "refreshToken": "r",
        "expiresAt": 4_102_444_800_000_i64,
    }});
    fs::write(&path, valid.to_string()).unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Authenticated
    );

    // A file without the oauth blob carries no credentials.
    fs::write(&path, "{}").unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Unauthenticated
    );
}

#[tokio::test]
async fn account_reads_the_identity_from_config_and_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let engine = ClaudeEngine::new();
    let profile = profile_in(dir.path());

    // No artifacts yet: identity unknown.
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    let config = serde_json::json!({"oauthAccount": {
        "accountUuid": "0000",
        "emailAddress": "dev@example.com",
        "subscriptionCreatedAt": "2026-01-05T12:00:00.000Z",
    }});
    fs::write(dir.path().join(".claude.json"), config.to_string()).unwrap();
    let credentials = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "subscriptionType": "max",
        "rateLimitTier": "default_max_20x",
    }});
    fs::write(
        dir.path().join(".credentials.json"),
        credentials.to_string(),
    )
    .unwrap();
    assert_eq!(
        engine.account(&profile).await,
        AccountInfo {
            email: Some("dev@example.com".into()),
            plan: Some("max".into()),
            // The provider exposes billing dates only to browser
            // sessions.
            paid_until: None,
            subscribed_since: Some("2026-01-05T12:00:00.000Z".into()),
        }
    );
}

#[tokio::test]
async fn account_plan_falls_back_to_the_rate_limit_tier() {
    let dir = tempfile::tempdir().unwrap();
    let engine = ClaudeEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join(".credentials.json");

    // No subscriptionType: the tier stands in.
    let tier_only = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "rateLimitTier": "default_pro",
    }});
    fs::write(&path, tier_only.to_string()).unwrap();
    assert_eq!(
        engine.account(&profile).await.plan.as_deref(),
        Some("default_pro")
    );

    // An empty subscriptionType counts as absent.
    let empty_type = serde_json::json!({"claudeAiOauth": {
        "accessToken": "x",
        "subscriptionType": "",
        "rateLimitTier": "default_pro",
    }});
    fs::write(&path, empty_type.to_string()).unwrap();
    assert_eq!(
        engine.account(&profile).await.plan.as_deref(),
        Some("default_pro")
    );

    // Neither field names a plan.
    fs::write(&path, r#"{"claudeAiOauth": {"accessToken": "x"}}"#).unwrap();
    assert_eq!(engine.account(&profile).await.plan, None);
}

#[tokio::test]
async fn account_defaults_on_missing_keys_and_malformed_config() {
    let dir = tempfile::tempdir().unwrap();
    let engine = ClaudeEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join(".claude.json");

    // A config without the account blob names no email.
    fs::write(&path, "{}").unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // An account blob without the email key.
    fs::write(&path, r#"{"oauthAccount": {"accountUuid": "0000"}}"#).unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // Empty strings are no identity.
    fs::write(
        &path,
        r#"{"oauthAccount": {"emailAddress": "", "subscriptionCreatedAt": ""}}"#,
    )
    .unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());

    // Unparseable json degrades to unknown, never an error.
    fs::write(&path, "{not json").unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
    fs::write(dir.path().join(".credentials.json"), "{not json").unwrap();
    assert_eq!(engine.account(&profile).await, AccountInfo::default());
}

#[tokio::test]
async fn logout_removes_the_credentials_and_status_reads_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let engine = ClaudeEngine::new();
    let profile = profile_in(dir.path());
    let path = dir.path().join(".credentials.json");
    fs::write(
        &path,
        r#"{"claudeAiOauth": {"accessToken": "x", "refreshToken": "r"}}"#,
    )
    .unwrap();
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Authenticated
    );

    engine.logout(&profile).await.unwrap();
    assert!(!path.exists(), "the credentials file survived logout");
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        ctx::engine::AuthStatus::Unauthenticated
    );

    // Logging out the logged-out profile stays ok.
    engine.logout(&profile).await.unwrap();
}

#[tokio::test]
async fn logout_drops_the_cached_usage_reading() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("200 OK", r#"{"five_hour":{}}"#).await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    // Prime the cache with a good reading.
    engine.usage(&profile).await.unwrap();

    // Logout drops the cached reading with the credentials: the next
    // read reaches for the removed token and errs instead of serving
    // the logged-out profile's quota.
    engine.logout(&profile).await.unwrap();
    let err = engine.usage(&profile).await.unwrap_err().to_string();
    assert!(err.contains("log the profile in"), "{err}");
    assert_eq!(heads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn usage_sends_the_profile_token_and_passes_the_payload_through() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc", "refreshToken": "r"}}"#,
    )
    .unwrap();
    let payload = r#"{"five_hour":{"utilization":12.0},"seven_day":{"utilization":34.0}}"#;
    let (port, heads) = common_http::recording_origin("200 OK", payload).await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));

    let usage = engine.usage(&profile_in(dir.path())).await.unwrap();
    assert_eq!(
        usage.detail,
        serde_json::from_str::<serde_json::Value>(payload).unwrap()
    );
    let heads = heads.lock().unwrap();
    assert_eq!(heads.len(), 1);
    let head = heads[0].to_ascii_lowercase();
    assert!(head.contains("authorization: bearer tok-abc"), "{head}");
    assert!(head.contains("anthropic-beta: oauth-2025-04-20"), "{head}");
}

#[tokio::test]
async fn repeated_usage_within_the_window_hits_the_endpoint_once() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("200 OK", r#"{"five_hour":{}}"#).await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    // Concurrent callers collapse onto one cached request rather than
    // hitting the endpoint together.
    let (a, b) = tokio::join!(engine.usage(&profile), engine.usage(&profile));
    a.unwrap();
    b.unwrap();
    engine.usage(&profile).await.unwrap();
    assert_eq!(heads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_refused_refresh_keeps_the_last_good_reading() {
    use std::sync::atomic::Ordering;

    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let payload = r#"{"five_hour":{"utilization":5.0}}"#;
    let (port, status) = common_http::switchable_origin(payload).await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());
    let expected = serde_json::from_str::<serde_json::Value>(payload).unwrap();

    // Prime the cache with a good reading.
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);

    // The poller's forced refresh is refused; the cached reading stands.
    status.store(429, Ordering::Relaxed);
    assert!(engine.refresh_usage(&profile).await.is_err());
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);
}

#[tokio::test]
async fn a_failed_usage_within_the_window_is_served_from_cache() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-old"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("401 Unauthorized", "{}").await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    let first = engine.usage(&profile).await.unwrap_err().to_string();
    let second = engine.usage(&profile).await.unwrap_err().to_string();
    // A cached failure replays the same error, stale marker included.
    assert!(first.contains("stale"), "{first}");
    assert_eq!(second, first);
    assert_eq!(heads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn refresh_usage_does_not_retry_a_failure_within_the_window() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("429 Too Many Requests", "{}").await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    assert!(engine.refresh_usage(&profile).await.is_err());
    assert!(engine.refresh_usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_cached_failure_still_yields_the_last_good_reading() {
    use std::sync::atomic::Ordering;

    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let payload = r#"{"five_hour":{"utilization":5.0}}"#;
    let (port, status, heads) = common_http::switchable_recording_origin(payload).await;
    let engine = ClaudeEngine::new()
        .with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"))
        .with_usage_window(Duration::from_secs(2));
    let profile = profile_in(dir.path());
    let expected = serde_json::from_str::<serde_json::Value>(payload).unwrap();

    // Prime the cache with a good reading, then let it age past the
    // window so the next read refetches.
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    status.store(429, Ordering::Relaxed);

    // The refetch fails and is remembered, yet both this read and the
    // next serve the old good reading - the second without a request.
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);
    assert_eq!(engine.usage(&profile).await.unwrap().detail, expected);
    assert_eq!(heads.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn a_cached_failure_expires_after_the_window() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("429 Too Many Requests", "{}").await;
    let engine = ClaudeEngine::new()
        .with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"))
        .with_usage_window(Duration::from_secs(2));
    let profile = profile_in(dir.path());

    assert!(engine.usage(&profile).await.is_err());
    assert!(engine.usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 1);

    tokio::time::sleep(Duration::from_millis(2_500)).await;
    assert!(engine.usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn rewritten_credentials_expire_a_cached_failure() {
    let dir = tempfile::tempdir().unwrap();
    let credentials = dir.path().join(".credentials.json");
    fs::write(
        &credentials,
        r#"{"claudeAiOauth": {"accessToken": "tok-old"}}"#,
    )
    .unwrap();
    let (port, heads) = common_http::recording_origin("401 Unauthorized", "{}").await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    assert!(engine.usage(&profile).await.is_err());
    assert!(engine.usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 1);

    // A login or a logged-in turn rewrites the credentials file; the
    // moved mtime expires the remembered failure and the next read
    // fetches fresh. The sleep keeps the two writes on distinct mtimes.
    tokio::time::sleep(Duration::from_millis(50)).await;
    fs::write(
        &credentials,
        r#"{"claudeAiOauth": {"accessToken": "tok-new"}}"#,
    )
    .unwrap();
    assert!(engine.usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn credentials_appearing_expire_a_cached_local_failure() {
    let dir = tempfile::tempdir().unwrap();
    let payload = r#"{"five_hour":{"utilization":12.0}}"#;
    let (port, heads) = common_http::recording_origin("200 OK", payload).await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));
    let profile = profile_in(dir.path());

    // With no credentials file the read fails locally, and the failure
    // is cached like any other: no request goes out either time.
    assert!(engine.usage(&profile).await.is_err());
    assert!(engine.usage(&profile).await.is_err());
    assert_eq!(heads.lock().unwrap().len(), 0);

    // The file appearing expires the entry; the next read fetches.
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    engine.usage(&profile).await.unwrap();
    assert_eq!(heads.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn usage_reports_a_refused_token_as_stale() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-old"}}"#,
    )
    .unwrap();
    let (port, _) = common_http::recording_origin("401 Unauthorized", "{}").await;
    let engine =
        ClaudeEngine::new().with_usage_url(format!("http://127.0.0.1:{port}/api/oauth/usage"));

    let err = engine.usage(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("stale"), "{message}");
}

#[tokio::test]
async fn usage_without_credentials_names_the_missing_login() {
    let dir = tempfile::tempdir().unwrap();
    let err = ClaudeEngine::new()
        .usage(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("log the profile in"), "{message}");
}

#[tokio::test]
async fn models_sends_the_profile_token_and_maps_the_list() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc", "refreshToken": "r"}}"#,
    )
    .unwrap();
    let payload = r#"{"data":[
        {"id":"claude-opus-4-6","display_name":"Claude Opus 4.6","type":"model"},
        {"id":"claude-haiku-4-5","type":"model"}
    ],"first_id":"claude-opus-4-6","last_id":"claude-haiku-4-5","has_more":false}"#;
    let (port, heads) = common_http::recording_origin("200 OK", payload).await;
    let engine = ClaudeEngine::new().with_models_url(format!("http://127.0.0.1:{port}/v1/models"));

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    assert_eq!(
        models,
        vec![
            ctx::engine::ModelInfo {
                id: "claude-opus-4-6".to_owned(),
                display_name: Some("Claude Opus 4.6".to_owned()),
            },
            ctx::engine::ModelInfo {
                id: "claude-haiku-4-5".to_owned(),
                display_name: None,
            },
        ]
    );
    let heads = heads.lock().unwrap();
    assert_eq!(heads.len(), 1);
    let head = heads[0].to_ascii_lowercase();
    assert!(head.contains("authorization: bearer tok-abc"), "{head}");
    assert!(head.contains("anthropic-beta: oauth-2025-04-20"), "{head}");
    assert!(head.contains("anthropic-version: 2023-06-01"), "{head}");
}

#[tokio::test]
async fn models_follows_the_cursor_across_pages() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    // The first page reports more behind the `m1` cursor; the second is
    // terminal.
    let port = common_http::responding_origin(|head| {
        let body = if head.contains("after_id=m1") {
            r#"{"data":[{"id":"m2","display_name":"M Two"}],"last_id":"m2","has_more":false}"#
        } else {
            r#"{"data":[{"id":"m1","display_name":"M One"}],"last_id":"m1","has_more":true}"#
        };
        ("200 OK".to_owned(), body.to_owned())
    })
    .await;
    let engine = ClaudeEngine::new().with_models_url(format!("http://127.0.0.1:{port}/v1/models"));

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["m1", "m2"]);
}

#[tokio::test]
async fn a_stuck_models_cursor_ends_the_listing() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-abc"}}"#,
    )
    .unwrap();
    // Every page claims more behind the same cursor; the listing stops
    // instead of looping, and the repeated entry appears once.
    let payload = r#"{"data":[{"id":"m1"}],"last_id":"m1","has_more":true}"#;
    let (port, heads) = common_http::recording_origin("200 OK", payload).await;
    let engine = ClaudeEngine::new().with_models_url(format!("http://127.0.0.1:{port}/v1/models"));

    let models = engine.models(&profile_in(dir.path())).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["m1"]);
    assert_eq!(heads.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn models_reports_a_refused_token_as_stale() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join(".credentials.json"),
        r#"{"claudeAiOauth": {"accessToken": "tok-old"}}"#,
    )
    .unwrap();
    let (port, _) = common_http::recording_origin("401 Unauthorized", "{}").await;
    let engine = ClaudeEngine::new().with_models_url(format!("http://127.0.0.1:{port}/v1/models"));

    let err = engine.models(&profile_in(dir.path())).await.unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("stale"), "{message}");
}

#[tokio::test]
async fn models_without_credentials_names_the_missing_login() {
    let dir = tempfile::tempdir().unwrap();
    let err = ClaudeEngine::new()
        .models(&profile_in(dir.path()))
        .await
        .unwrap_err();
    let EngineError::Failed { message } = err else {
        panic!("unexpected error {err:?}");
    };
    assert!(message.contains("log the profile in"), "{message}");
}

/// A scripted `auth login`: first URL, a rejected code, a fresh URL, an
/// accepted code, clean exit.
const LOGIN_SCRIPT_RETRY: &str = "If the browser didn't open, visit: https://claude.com/oauth/1\n\
    #stdin\n\
    Invalid code. Please make sure the full code was copied.\n\
    If the browser didn't open, visit: https://claude.com/oauth/2\n\
    #stdin\n\
    #exit 0\n";

/// A scripted `auth login` that rejects the code and exits nonzero.
const LOGIN_SCRIPT_FAIL: &str = "If the browser didn't open, visit: https://claude.com/oauth/1\n\
    #stdin\n\
    Invalid code. Please make sure the full code was copied.\n\
    #exit 1\n";

/// A scripted `auth login` that blocks on the code forever.
const LOGIN_SCRIPT_HANG: &str = "If the browser didn't open, visit: https://claude.com/oauth/1\n\
    #stdin\n\
    #exit 0\n";

/// A scripted `auth login` that echoes the pasted code as its last
/// output line, then exits nonzero.
const LOGIN_SCRIPT_ECHO: &str = "If the browser didn't open, visit: https://claude.com/oauth/1\n\
    #stdin\n\
    #exit 1\n";

#[tokio::test]
async fn a_login_flow_prompts_per_url_and_succeeds_on_credentials() {
    let mut rig = login_rig(LOGIN_SCRIPT_RETRY);
    // The scripted stand-in cannot write into the profile itself; the
    // pre-created file stands for the CLI's success artifact.
    fs::write(rig.profile.join(".credentials.json"), b"{\"k\":\"x\"}").unwrap();

    let flow = run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    );
    let feeder = async {
        let first = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a first prompt in time")
            .expect("a first prompt");
        assert_eq!(first.url.as_deref(), Some("https://claude.com/oauth/1"));
        assert!(!first.instructions.is_empty());
        rig.input_tx.send("wrong-code".to_owned()).await.unwrap();
        let second = timeout(LOGIN_WAIT, rig.prompts.recv())
            .await
            .expect("a retry prompt in time")
            .expect("a retry prompt");
        assert_eq!(second.url.as_deref(), Some("https://claude.com/oauth/2"));
        rig.input_tx.send("right-code".to_owned()).await.unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    assert_eq!(result.unwrap(), None);
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_login_exit_without_credentials_fails_with_a_code_free_detail() {
    let mut rig = login_rig(LOGIN_SCRIPT_FAIL);

    let flow = run_login_flow(
        &rig.env,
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
        rig.input_tx.send("secret-code".to_owned()).await.unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(message.contains("Invalid code"), "detail: {message}");
    assert!(
        !message.contains("secret-code"),
        "the pasted code leaked into the detail: {message}"
    );
    assert_eq!(rig.driver.destroyed_ids().len(), 1, "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test]
async fn a_whitespace_padded_code_stays_out_of_the_detail() {
    let mut rig = login_rig(LOGIN_SCRIPT_ECHO);

    let flow = run_login_flow(
        &rig.env,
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
            .send("  secret-code \n".to_owned())
            .await
            .unwrap();
    };
    let (result, ()) = tokio::join!(flow, feeder);
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(message.contains("exit 1"), "detail: {message}");
    assert!(
        !message.contains("secret-code"),
        "the pasted code leaked into the detail: {message}"
    );
}

#[tokio::test]
async fn a_cancelled_login_flow_destroys_its_sandbox() {
    let mut rig = login_rig(LOGIN_SCRIPT_HANG);

    let flow = run_login_flow(
        &rig.env,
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
async fn a_dropped_login_flow_still_cleans_up() {
    let mut rig = login_rig(LOGIN_SCRIPT_HANG);

    let mut flow = Box::pin(run_login_flow(
        &rig.env,
        Path::new("/nonexistent-bin"),
        &rig.profile,
        &rig.sink,
        &mut rig.inputs,
        &rig.cancel,
    ));
    let prompt = tokio::select! {
        prompt = timeout(LOGIN_WAIT, rig.prompts.recv()) => {
            prompt.expect("a prompt in time").expect("a prompt")
        }
        result = flow.as_mut() => panic!("the flow ended early: {result:?}"),
    };
    assert!(prompt.url.is_some());

    // An aborted driver task drops the flow future mid-run; the host
    // footprint must still go away. The sandbox mounts the run dir, so
    // both go in one task.
    drop(flow);
    rig.env.tasks.close();
    let cleaned = timeout(LOGIN_WAIT, rig.env.tasks.wait()).await;
    cleaned.expect("the cleanup should end");
    assert_eq!(rig.driver.destroyed_ids(), ["sb1"], "the sandbox leaked");
    assert_run_dir_cleaned(rig.state.path());
}

#[tokio::test(start_paused = true)]
async fn background_shell_deadlines_follow_origin_and_non_shell_waits() {
    assert_model_and_moved_shell_deadlines().await;
    assert_mixed_and_agent_transition_deadlines();
}

async fn assert_model_and_moved_shell_deadlines() {
    // Model-backgrounded Bash (run_in_background: true) arms a 5s deadline.
    let bash_capture =
        fs::read_to_string(common_turn::fixture_path("claude", "bgwait-bash.jsonl")).unwrap();
    let mut parser = ClaudeParser::default();
    for line in bash_capture.lines().take(11) {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    assert!(!parser.turn_over());
    let due = parser.deadline().expect("model-bg shell arms 5s deadline");
    assert_eq!(
        due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_secs(5)
    );
    tokio::time::advance(Duration::from_secs(5)).await;
    assert!(parser.on_deadline().is_empty());
    assert!(parser.turn_over());
    assert_eq!(parser.deadline(), None);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("done"));
    assert_eq!(outcome.stopped_commands, Some(1));

    // Engine-moved Bash (no run_in_background: true) arms a 600s deadline.
    let moved_capture =
        fs::read_to_string(common_turn::fixture_path("claude", "shell-moved.jsonl")).unwrap();
    let mut parser = ClaudeParser::default();
    for line in moved_capture.lines().take(11) {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    let due = parser
        .deadline()
        .expect("engine-moved shell arms 600s deadline");
    assert_eq!(
        due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_mins(10)
    );
    tokio::time::advance(Duration::from_secs(599)).await;
    assert!(!parser.turn_over());
    tokio::time::advance(Duration::from_secs(1)).await;
    parser.on_deadline();
    assert!(parser.turn_over());
    assert_eq!(Box::new(parser).finish().stopped_commands, Some(1));
}

fn assert_mixed_and_agent_transition_deadlines() {
    // Mixed (one model-bg + one engine-moved) arms 600s and stops both.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_bg","name":"Bash","input":{"command":"sleep 60","run_in_background":true}},{"type":"tool_use","id":"toolu_mv","name":"Bash","input":{"command":"sleep 60"}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"t_bg","task_type":"local_bash"},{"task_id":"t_mv","task_type":"local_bash"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_bg","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_bg"}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_mv","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_mv"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_bg","content":"started"},{"type":"tool_result","tool_use_id":"toolu_mv","content":"moved"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"both open"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"both open","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let due = parser.deadline().expect("mixed shells arm 600s deadline");
    assert_eq!(
        due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_mins(10)
    );
    parser.on_deadline();
    assert_eq!(Box::new(parser).finish().stopped_commands, Some(2));

    // Pre-result live local_agent paired with a model-bg shell arms no
    // deadline; once the agent finishes leaving only the shell, wait state
    // and the 5s deadline hold off until the completed result frame arrives.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}},{"type":"tool_use","id":"toolu_bg","name":"Bash","input":{"command":"sleep 60","run_in_background":true}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent"},{"task_id":"sh-1","task_type":"local_bash"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1"}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_bg"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"},{"type":"tool_result","tool_use_id":"toolu_bg","content":"started"}]}}"#,
        r#"{"type":"system","subtype":"status","status":"requesting"}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"waiting"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    assert_eq!(parser.deadline(), None);
    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"done"}"#,
    );
    parser.feed_line(
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash"}]}"#,
    );
    assert_eq!(parser.deadline(), None);
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());
    parser.feed_line(
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"waiting","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    );
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    let due = parser
        .deadline()
        .expect("remaining model-bg shell arms 5s deadline after result");
    assert_eq!(
        due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_secs(5)
    );

    // All tasks ending before the deadline clears deadline and background_wait;
    // a subsequent wake clears answer_waiting and outcome.end until the next result.
    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"sh-1","tool_use_id":"toolu_bg","status":"completed","summary":"done"}"#,
    );
    parser.feed_line(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#);
    assert_eq!(parser.deadline(), None);
    assert!(!parser.background_wait());
    parser.feed_line(
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    );
    assert!(!parser.answer_waiting());
    assert_eq!(Box::new(parser).finish().end, None);

    // Real bgwait-agent.jsonl: at line 10 (assistant "done", before result),
    // background_wait and answer_waiting are both true with no shell deadline.
    let agent_capture =
        fs::read_to_string(common_turn::fixture_path("claude", "bgwait-agent.jsonl")).unwrap();
    let mut parser = ClaudeParser::default();
    for line in agent_capture.lines().take(10) {
        parser.feed_line(line);
    }
    assert!(
        parser.background_wait(),
        "bgwait-agent line 10 must suspend stall timer before result"
    );
    assert!(
        parser.answer_waiting(),
        "bgwait-agent line 10 must mark root answer waiting before result"
    );
    assert_eq!(parser.deadline(), None);
    for line in agent_capture.lines().skip(10) {
        parser.feed_line(line);
    }
    let agent_outcome = Box::new(parser).finish();
    assert_eq!(agent_outcome.end, Some(TurnEnd::Completed));
    assert_eq!(agent_outcome.final_text.as_deref(), Some("done"));

    // Full sanitized capture bgwait-bash.jsonl replays cleanly.
    let (_, bash_outcome) = parse_fixture("bgwait-bash.jsonl");
    assert_eq!(bash_outcome.end, Some(TurnEnd::Completed));
    assert_eq!(bash_outcome.final_text.as_deref(), Some("noted"));
}

#[tokio::test(start_paused = true)]
async fn finish_counts_live_background_shells_before_deadline() {
    // Engine-moved 600 s bash finished early (for example at turn_max_s)
    // without on_deadline() still reports the live shell count.
    let moved_capture =
        fs::read_to_string(common_turn::fixture_path("claude", "shell-moved.jsonl")).unwrap();
    let mut parser = ClaudeParser::default();
    for line in moved_capture.lines().take(11) {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    assert!(parser.deadline().is_some());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(1));

    // A pre-result live local_agent paired with two local_bash tasks arms no
    // deadline, keeps the root answer, and finish() counts only the shells.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent"},{"task_id":"sh-1","task_type":"local_bash"},{"task_id":"sh-2","task_type":"local_bash"}]}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"waiting"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    assert_eq!(parser.deadline(), None);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.final_text.as_deref(), Some("waiting"));
    assert_eq!(outcome.stopped_commands, Some(2));

    // Only a pre-result live local_agent leaves stopped_commands as None.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent"}]}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"waiting"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.final_text.as_deref(), Some("waiting"));
    assert_eq!(outcome.stopped_commands, None);

    // Mid-wake EOF clears post_result and outcome.end, so stopped_commands stays None.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash"}]}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"waiting","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, None);
    assert_eq!(outcome.stopped_commands, None);
}

#[test]
fn workflow_waits_pre_result_and_foreground_agents_stay_out_of_live_tasks() {
    // local_workflow omits is_backgrounded on task_started and waits before result.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_w1","name":"Workflow","input":{"script":"return 1"}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"wf-1","task_type":"local_workflow","description":"probe"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"wf-1","task_type":"local_workflow","workflow_name":"probe-flow","tool_use_id":"toolu_w1","description":"probe"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_w1","content":"launched"}]}}"#,
        r#"{"type":"system","subtype":"status","status":"requesting"}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"done"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());
    assert_eq!(parser.deadline(), None);

    // Trailing end_turn message_delta, message_stop, and ping keep root_answered.
    for line in [
        r#"{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"end_turn"}}}"#,
        r#"{"type":"stream_event","event":{"type":"message_stop"}}"#,
        r#"{"type":"stream_event","event":{"type":"ping"}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.background_wait());
    assert!(parser.answer_waiting());

    // A non-end_turn message_delta or new message_start clears the wait state.
    parser.feed_line(
        r#"{"type":"stream_event","event":{"type":"message_delta","delta":{"stop_reason":"tool_use"}}}"#,
    );
    assert!(!parser.background_wait());
    assert!(!parser.answer_waiting());

    // Foreground Agent (is_backgrounded: false) is not inserted into live_tasks,
    // so aborting it without task_notification never leaves a stuck background wait.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_fg","name":"Agent","input":{"description":"fg","run_in_background":false}}]}}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"fg-1","task_type":"local_agent","is_backgrounded":false,"tool_use_id":"toolu_fg","description":"fg"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_fg","is_error":true,"content":"aborted"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"fg failed"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"fg failed","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(!parser.background_wait());
}

#[test]
fn local_command_synthetic_assistant_emits_no_failure_log() {
    let mut parser = ClaudeParser::default();
    let mut events = Vec::new();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"<synthetic>","role":"assistant","stop_reason":"end_turn","usage":{"input_tokens":0,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0},"content":[{"type":"text","text":"Error: No messages to compact"}]},"parent_tool_use_id":null,"local_command_source":"<local-command-stderr>Error: No messages to compact</local-command-stderr>","session_id":"01a2ab20-0000-7000-8000-000000000001","local_command_run":{"command":"compact","args":""},"local_command_outcome":{"kind":"failed"}}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":0,"result":"Error: No messages to compact","local_command":"compact","session_id":"01a2ab20-0000-7000-8000-000000000001","total_cost_usd":0,"modelUsage":{}}"#,
    ] {
        events.extend(parser.feed_line(line));
    }
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Log(log) if log.level == "error")),
        "local_command_run synthetic frame must not emit an error log: {events:?}"
    );
    assert!(diverged(&events).is_empty(), "{events:?}");
    assert_eq!(parser.occupancy(), None);
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(
        outcome.final_text.as_deref(),
        Some("Error: No messages to compact")
    );
}

#[test]
fn synthetic_and_retry_signals_stay_consistent_across_status_less_results() {
    // Direct 529 synthetic assistant without api_retry preserves overload
    // across a status-less api_error result.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":529,"message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 529 overloaded"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","result":"API Error: 529 overloaded","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert!(outcome.overload.is_some());
    assert_eq!(outcome.rate_limit, None);

    // Direct 429 synthetic assistant without api_retry preserves rate_limit
    // across a status-less api_error result.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":429,"message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 429 rate_limit"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","result":"API Error: 429 rate_limit","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert!(outcome.rate_limit.is_some());
    assert_eq!(outcome.overload, None);

    // result with api_error: "overloaded" sets overload without api_error_status.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"api_error":"overloaded","result":"overloaded","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert!(outcome.overload.is_some());
    assert_eq!(outcome.rate_limit, None);

    // Explicit non-429/529 error_status on api_retry ignores substring hits in error text.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error_status":500,"error":"server error req_42900_52900"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);

    // A rejected rate_limit_event followed by a 529 api_retry never leaves both
    // rate_limit and overload set at the same time.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error_status":529,"error":"overloaded"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert!(outcome.rate_limit.is_some());
    assert_eq!(outcome.overload, None);

    // A synthetic 529 after a rejected rate_limit_event clears rejected_rate_limit
    // so a subsequent non-overload result does not leave a stale rate_limit.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":1783242000,"rateLimitType":"five_hour"}}"#,
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":529,"message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 529 overloaded"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"api_error_status":500,"result":"API Error: 500 server","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);
}

#[tokio::test(start_paused = true)]
async fn downgrading_shell_deadline_clamps_to_existing_budget() {
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_bg","name":"Bash","input":{"command":"sleep 900","run_in_background":true}},{"type":"tool_use","id":"toolu_mv","name":"Bash","input":{"command":"sleep 900"}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"t_bg","task_type":"local_bash"},{"task_id":"t_mv","task_type":"local_bash"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_bg","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_bg"}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_mv","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_mv"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_bg","content":"started"},{"type":"tool_result","tool_use_id":"toolu_mv","content":"moved"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"both open"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"both open","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let initial_due = parser.deadline().expect("mixed shells arm 600s deadline");
    assert_eq!(
        initial_due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_mins(10)
    );

    // At T = 598s, the engine-moved shell exits without waking; downgrading to
    // the model-bg shell keeps the 600s cap (2s left, never 5s).
    tokio::time::advance(Duration::from_secs(598)).await;
    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"t_mv","tool_use_id":"toolu_mv","status":"stopped","summary":"killed"}"#,
    );
    parser.feed_line(
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"t_bg","task_type":"local_bash"}]}"#,
    );
    let downgraded_due = parser
        .deadline()
        .expect("remaining model-bg shell keeps deadline");
    assert_eq!(
        downgraded_due, initial_due,
        "downgrading deadline must clamp to the 600s cap"
    );

    // Early downgrade at T = 10s still shortens to 5s from now (T = 15s).
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_bg","name":"Bash","input":{"command":"sleep 900","run_in_background":true}},{"type":"tool_use","id":"toolu_mv","name":"Bash","input":{"command":"sleep 900"}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"t_bg","task_type":"local_bash"},{"task_id":"t_mv","task_type":"local_bash"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_bg","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_bg"}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"t_mv","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_mv"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_bg","content":"started"},{"type":"tool_result","tool_use_id":"toolu_mv","content":"moved"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"both open"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"both open","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    tokio::time::advance(Duration::from_secs(10)).await;
    parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"t_mv","tool_use_id":"toolu_mv","status":"stopped","summary":"killed"}"#,
    );
    parser.feed_line(
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"t_bg","task_type":"local_bash"}]}"#,
    );
    let shortened_due = parser.deadline().expect("early downgrade shortens to 5s");
    assert_eq!(
        shortened_due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_secs(5)
    );
}

#[tokio::test(start_paused = true)]
async fn pre_result_text_with_live_local_bash_does_not_arm_wait_or_deadline() {
    let lines = [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_bg","name":"Bash","input":{"command":"sleep 60","run_in_background":true}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash"}]}"#,
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_bg"}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_bg","content":"started"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"Checking logs next."}]}}"#,
    ];
    let mut parser = ClaudeParser::default();
    for line in lines {
        parser.feed_line(line);
    }
    assert!(!parser.answer_waiting());
    assert!(!parser.background_wait());
    assert_eq!(parser.deadline(), None);

    tokio::time::advance(Duration::from_secs(10)).await;
    assert!(parser.on_deadline().is_empty());
    assert!(!parser.turn_over());

    // Once the completed result arrives, the 5s model-bg shell deadline arms.
    parser.feed_line(
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"Checking logs next.","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    );
    assert!(parser.answer_waiting());
    assert!(parser.background_wait());
    let due = parser
        .deadline()
        .expect("model-bg shell arms 5s deadline after result");
    assert_eq!(
        due.saturating_duration_since(tokio::time::Instant::now()),
        Duration::from_secs(5)
    );

    // Finishing before result never reports stopped_commands.
    let mut unfinished = ClaudeParser::default();
    for line in lines {
        unfinished.feed_line(line);
    }
    assert_eq!(Box::new(unfinished).finish().stopped_commands, None);
}

#[test]
fn non_rate_limit_synthetic_and_connection_failed_result_clear_pending_retry() {
    // api_retry(429) followed by proxy403 synthetic error and connection_failed
    // result clears rate_limit and overload.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-sonnet-5-5","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"max_retries":2,"retry_delay_ms":500,"error_status":429,"error":"rate_limit"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"error":"server_error","api_error":"connection_failed","message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","api_error_status":null,"api_error":"connection_failed","result":"API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);

    // Same sequence starting from api_retry(529).
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-sonnet-5-5","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"max_retries":2,"retry_delay_ms":500,"error_status":529,"error":"overloaded"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"error":"server_error","api_error":"connection_failed","message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)"}]}}"#,
        r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","api_error_status":null,"api_error":"connection_failed","result":"API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);

    // Without an intervening synthetic assistant, a status-less result carrying
    // an unrelated api_error still refuses the retry fallback.
    for (status, retry_err) in [(429, "rate_limit"), (529, "overloaded")] {
        let mut parser = ClaudeParser::default();
        for line in [
            r#"{"type":"system","subtype":"init","model":"claude-sonnet-5-5","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#.to_owned(),
            format!(
                r#"{{"type":"system","subtype":"api_retry","attempt":1,"error_status":{status},"error":"{retry_err}"}}"#
            ),
            r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","api_error_status":null,"api_error":"connection_failed","result":"API Error: connection failed","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#.to_owned(),
        ] {
            parser.feed_line(&line);
        }
        let outcome = Box::new(parser).finish();
        assert_eq!(outcome.rate_limit, None, "status {status}");
        assert_eq!(outcome.overload, None, "status {status}");
    }

    // EOF after a non-429/529 synthetic error clears transient retry state.
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-sonnet-5-5","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"system","subtype":"api_retry","attempt":1,"error_status":429,"error":"rate_limit"}"#,
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":500,"api_error_type":"api_error","error":"server_error","message":{"id":"m1","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 500 server error"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    let outcome = Box::new(parser).finish();
    assert_eq!(outcome.rate_limit, None);
    assert_eq!(outcome.overload, None);
}

#[test]
fn failed_non_native_task_update_scrubs_summary() {
    let mut parser = ClaudeParser::default();
    parser.feed_line(
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
    );
    let events = parser.feed_line(
        r#"{"type":"system","subtype":"task_notification","task_id":"sh-9","status":"failed","summary":"API Error: 500 <html><body>raw-body-sentinel sk-ant-api03-secret0123456789abcdef</body></html>"}"#,
    );
    let [Event::TaskUpdate(update)] = events.as_slice() else {
        panic!("expected TaskUpdate event, got {events:?}");
    };
    assert_eq!(update.phase, TaskPhase::Finished);
    let summary = update.summary.as_deref().unwrap_or("");
    assert!(
        !summary.contains("raw-body-sentinel"),
        "leaked body: {summary}"
    );
    assert!(
        !summary.contains("sk-ant-api03-secret0123456789abcdef"),
        "leaked token: {summary}"
    );
    assert_eq!(summary, "API Error: 500");
}

#[test]
fn synthetic_error_clears_root_answered_while_background_agent_live() {
    let mut parser = ClaudeParser::default();
    for line in [
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
        r#"{"type":"assistant","message":{"id":"m0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#,
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent"}]}"#,
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#,
        r#"{"type":"assistant","message":{"id":"m1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"waiting"}]}}"#,
    ] {
        parser.feed_line(line);
    }
    assert!(parser.answer_waiting());
    assert!(parser.background_wait());
    parser.feed_line(
        r#"{"type":"assistant","is_api_error_message":true,"api_error_status":500,"error":"server_error","message":{"id":"m2","model":"<synthetic>","role":"assistant","content":[{"type":"text","text":"API Error: 500 server error"}]}}"#,
    );
    assert!(!parser.answer_waiting());
    assert!(!parser.background_wait());
}

#[test]
fn stop_sequence_preserves_text_and_api_errors() {
    for stop in ["stop_sequence", "bogus", "pause_turn"] {
        let result = serde_json::json!({"type":"result","subtype":"success","num_turns":1,
            "stop_reason":stop,"result":"done"})
        .to_string();
        let (_, out) = feed(Box::new(ClaudeParser::default()), &[&result]);
        if stop == "stop_sequence" {
            assert_eq!(out.stop_cause, Some(StopCause::Completed));
            assert_eq!(out.final_text.as_deref(), Some("done"));
        } else {
            assert_eq!(
                (out.end, out.stop_cause),
                (Some(TurnEnd::Failed), Some(StopCause::Unknown))
            );
        }
    }
    for status in [429, 529, 500, 401] {
        let result = serde_json::json!({"type":"result","subtype":"success","num_turns":1,
            "stop_reason":"stop_sequence","is_error":true,"terminal_reason":"api_error",
            "api_error_status":status})
        .to_string();
        let (_, out) = feed(Box::new(ClaudeParser::default()), &[&result]);
        assert_eq!(out.stop_cause, Some(StopCause::Error));
        assert_eq!(out.rate_limit.is_some(), status == 429);
        assert_eq!(out.overload.is_some(), status == 529);
    }
}
