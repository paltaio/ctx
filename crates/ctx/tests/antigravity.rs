//! The antigravity adapter: what it declares to the session layer, the
//! files it writes per profile kind, the login file it reads, and its
//! turns: the handshake, what counts as an answer or a failure, and what
//! an answered turn waits for.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::assert_matches;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::engine::antigravity::{AntigravityAcpParser, AntigravityEngine, AntigravitySettings};
use ctx::engine::{
    AuthStatus, Engine, ExecSpec, InputCap, OWN_TRANSCRIPT_KEY, Profile, ProfileAuth, TurnEnd,
    TurnOutcome, TurnParser, TurnSpec,
};
use ctx::image::cache::ANTIGRAVITY_PIN;
use ctx::image::config::EngineSettingsConfig;
use ctx::profiles::ProfileKind;
use ctx::wire::Event;
use serde_json::{Value, json};
use tokio::time::{Instant, advance};

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary plays no scripts")]
mod common_antigravity;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;

use common_antigravity::{
    PROMPT_ID, SID, answer, command, command_ended, configured, count, ended, ended_unmetered,
    error, failure, initialized, never_saved, opened, resumed, subagent, text, thought, tool,
    update,
};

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
    assert!(engine.runtime_window());
    assert_eq!(engine.required_auth_keys(), ["GEMINI_API_KEY"]);
    assert_eq!(engine.base_url_keys(), ["GOOGLE_GEMINI_BASE_URL"]);
}

#[test]
fn the_exec_env_is_reserved_and_the_auth_keys_are_not() {
    let engine = AntigravityEngine::new();
    let reserved: BTreeSet<String> = engine.reserved_env_keys().into_iter().collect();
    let ExecSpec::Sandbox {
        argv, env, stdin, ..
    } = engine.turn_command(&spec(None))
    else {
        panic!("turns exec in the sandbox");
    };
    assert_eq!(
        argv,
        [
            "/ctx/engine-bin/antigravity/antigravity",
            "acp",
            "--dangerously-skip-permissions",
            "--disable-telemetry",
            "--log-file",
            "/dev/stderr",
        ]
    );
    let first: Value = serde_json::from_str(&stdin.unwrap()).unwrap();
    assert_eq!(first["method"], "initialize");
    assert!(env.contains(&("AGY_CLI_MODEL_API_MAX_RETRIES".to_owned(), "2".to_owned())));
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
        assert_eq!(files.len(), 2);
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
    assert_eq!(matcher(&engine), "^(schedule|swarm|search_web|browser)$");
    assert_eq!(matcher(&AntigravityEngine::new()), "^(schedule|swarm)$");
}

/// The names the engine's hook denies.
fn matcher(engine: &AntigravityEngine) -> String {
    let files = engine.session_files(None, None, &ProfileAuth::default());
    let file = &files[1];
    assert_eq!(file.name, ".gemini/config/hooks.json");
    let hooks: Value = serde_json::from_str(&file.content).unwrap();
    let rule = &hooks["ctx"]["PreToolUse"][0];
    let command = rule["hooks"][0]["command"].as_str().unwrap();
    let output = std::process::Command::new("sh")
        .args(["-c", command])
        .env_clear()
        .output()
        .unwrap();
    let decision: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(output.status.success());
    assert_eq!(decision["decision"], "deny");
    rule["matcher"].as_str().unwrap().to_owned()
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

fn spec(session: Option<&str>) -> TurnSpec {
    common_turn::spec("gemini-3.6-flash", session)
}

fn feed(parser: &mut AntigravityAcpParser, lines: impl IntoIterator<Item = String>) -> Vec<Event> {
    let lines = lines.into_iter();
    lines.flat_map(|line| parser.feed_line(&line)).collect()
}

/// The frames the parser wants written, as JSON.
fn written(parser: &mut AntigravityAcpParser) -> Vec<Value> {
    let frames = parser.take_stdin();
    frames
        .iter()
        .map(|frame| serde_json::from_str(frame).unwrap())
        .collect()
}

/// A parser whose prompt the CLI has.
fn prompted() -> AntigravityAcpParser {
    let mut parser = AntigravityAcpParser::new(&spec(None));
    feed(&mut parser, [initialized(), opened(), configured()]);
    assert_eq!(written(&mut parser).last().unwrap()["id"], PROMPT_ID);
    parser
}

fn finish(parser: AntigravityAcpParser) -> TurnOutcome {
    Box::new(parser).finish()
}

fn errors(events: &[Event]) -> Vec<&str> {
    let errors = events.iter().filter_map(|event| match event {
        Event::Log(log) if log.level == "error" => Some(log.message.as_str()),
        _ => None,
    });
    errors.collect()
}

fn final_texts(events: &[Event]) -> Vec<&str> {
    let texts = events.iter().filter_map(|event| match event {
        Event::AgentText(text) if text.r#final == Some(true) => Some(text.text.as_str()),
        _ => None,
    });
    texts.collect()
}

fn step(kind: &str, content: &str) -> String {
    json!({"source": "SYSTEM", "type": kind, "status": "DONE", "content": content}).to_string()
}

/// The transcript line of a message the CLI wakes the model with.
fn notice(message: &str) -> String {
    step(
        "SYSTEM_MESSAGE",
        &format!(
            "<SYSTEM_MESSAGE>\n[Message] sender=system priority=MESSAGE_PRIORITY_HIGH \
             content={message}\n</SYSTEM_MESSAGE>"
        ),
    )
}

fn child_created(id: &str) -> String {
    let created =
        format!("Created the following subagent:\n{{\n  \"conversationId\":  \"{id}\"\n}}");
    step("GENERIC", &created)
}

const CHILD: &str = "01a2ab20-0000-7000-8000-00000000000c";

#[test]
fn antigravity_prologue_is_whole() {
    let prologue = |mark: &str| format!("{mark}{}{mark}", "rule \u{e9}\n".repeat(50_000));
    let (first, second) = (prologue("one"), prologue("two"));
    assert!(first.len() > 400_000);
    let append = |frame: &Value| {
        let text = &frame["params"]["_meta"]["antigravity"]["systemPrompt"]["append"];
        text.as_str().unwrap().to_owned()
    };

    // The CLI keeps the text a conversation is opened with for good, so a
    // new one is opened without any.
    let mut parser = AntigravityAcpParser::new(&TurnSpec {
        prologue: Some(first.clone()),
        system_prompt_extra: Some("be brief".to_owned()),
        ..spec(None)
    });
    feed(&mut parser, [initialized()]);
    let frames = written(&mut parser);
    assert_eq!(frames[0]["method"], "session/new");
    assert_eq!(
        frames[0]["params"],
        json!({"cwd": "/workspace", "mcpServers": []})
    );
    feed(&mut parser, [opened()]);
    let frames = written(&mut parser);
    assert_eq!(frames[0]["method"], "session/resume");
    assert_eq!(frames[0]["params"]["sessionId"], SID);
    assert!(append(&frames[0]) == format!("{first}\n\nbe brief"));

    // A later turn carries the prologue of its own time, also when it has
    // to load the conversation.
    let mut parser = AntigravityAcpParser::new(&TurnSpec {
        prologue: Some(second.clone()),
        ..spec(Some(SID))
    });
    feed(&mut parser, [initialized()]);
    let frames = written(&mut parser);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0]["method"], "session/resume");
    assert!(append(&frames[0]) == second);
    feed(&mut parser, [error(3, -32603, "Failed to read session")]);
    let frames = written(&mut parser);
    assert_eq!(frames[0]["method"], "session/load");
    assert!(append(&frames[0]) == second);

    let files = AntigravityEngine::new().session_files(Some(&first), None, &ProfileAuth::default());
    assert!(files.iter().all(|file| !file.content.contains("rule")));
}

#[test]
fn the_handshake_sets_model_and_effort_and_escapes_the_prompt() {
    let mut parser = AntigravityAcpParser::new(&TurnSpec {
        effort: Some("low".to_owned()),
        prompt: " /usage then /goal".to_owned(),
        ..spec(None)
    });
    let effort = r#"{"jsonrpc":"2.0","id":6,"result":{}}"#.to_owned();
    feed(&mut parser, [initialized(), opened(), configured(), effort]);
    let frames = written(&mut parser);
    let options: Vec<_> = frames[1..3]
        .iter()
        .map(|frame| (&frame["params"]["configId"], &frame["params"]["value"]))
        .collect();
    assert_eq!(
        options,
        [
            (&json!("model"), &json!("gemini-3.6-flash")),
            (&json!("thought_level"), &json!("low")),
        ]
    );
    assert_eq!(
        frames[3]["params"]["prompt"],
        json!([{"type": "text", "text": " \u{200b}/usage then \u{200b}/goal"}])
    );
}

#[test]
fn a_turn_that_fails_before_its_prompt_keeps_its_input() {
    let stored = Some(SID);
    let gone = "Session not found: 01a2ab20-0000-7000-8000-000000000001";
    let unread = || error(3, -32603, "Failed to read session; retry, or load it");
    let odd = r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"../../etc"}}"#.to_owned();
    let cases = [
        (
            "no login",
            None,
            vec![initialized(), error(2, -32000, "Authentication required")],
            false,
        ),
        ("odd session id", None, vec![initialized(), odd], false),
        ("init refused", None, vec![error(1, -32603, "boom")], false),
        (
            "unknown model",
            None,
            vec![
                initialized(),
                opened(),
                error(5, -32602, "Unknown model ID: x"),
            ],
            false,
        ),
        (
            "gone",
            stored,
            vec![initialized(), unread(), error(4, -32002, gone)],
            true,
        ),
        (
            "never saved",
            stored,
            vec![initialized(), unread(), error(4, -32603, &never_saved())],
            true,
        ),
        (
            "damaged",
            stored,
            vec![
                initialized(),
                unread(),
                error(4, -32603, "database disk image is malformed"),
            ],
            false,
        ),
    ];
    for (name, session, lines, lost) in cases {
        let mut parser = AntigravityAcpParser::new(&spec(session));
        let events = feed(&mut parser, lines);
        assert!(!errors(&events).is_empty(), "{name}: {events:?}");
        assert_eq!(
            errors(&events).len(),
            if name == "no login" { 2 } else { 1 }
        );
        assert!(parser.turn_over(), "{name}");
        let outcome = finish(parser);
        assert_eq!(outcome.end, Some(TurnEnd::Failed), "{name}");
        assert!(outcome.input_undelivered, "{name}");
        assert_eq!(outcome.lost_session, lost, "{name}");
    }

    // The stream ends in each step, the last time with the prompt still
    // in the parser's hands.
    let steps = [initialized(), opened(), resumed(), configured()];
    for count in 0..=steps.len() {
        let mut parser = AntigravityAcpParser::new(&TurnSpec {
            prologue: Some("rules".to_owned()),
            ..spec(None)
        });
        for line in &steps[..count] {
            parser.take_stdin();
            parser.feed_line(line);
        }
        let outcome = finish(parser);
        assert_eq!(outcome.end, None);
        assert!(outcome.input_undelivered, "after {count} answers");
    }
    assert!(!finish(prompted()).input_undelivered);
}

/// The tail of the error marks a conversation that was never saved only
/// where the CLI puts it, and only on a load.
#[test]
fn only_a_load_tells_that_a_conversation_was_never_saved() {
    let quoted = format!("{}: retry", never_saved());
    for (name, session, lines) in [
        (
            "quoted",
            Some(SID),
            vec![error(3, -32603, "no"), error(4, -32603, &quoted)],
        ),
        (
            "another code",
            Some(SID),
            vec![error(3, -32603, "no"), error(4, -32000, &never_saved())],
        ),
        (
            "a new conversation",
            None,
            vec![opened(), error(3, -32603, &never_saved())],
        ),
    ] {
        let mut parser = AntigravityAcpParser::new(&TurnSpec {
            prologue: Some("rules".to_owned()),
            ..spec(session)
        });
        feed(&mut parser, [initialized()].into_iter().chain(lines));
        assert!(parser.turn_over(), "{name}");
        assert!(!finish(parser).lost_session, "{name}");
    }
}

/// Loading replays the conversation, none of which is this turn's.
#[test]
fn a_conversation_that_only_loads_goes_on_without_its_replay() {
    let mut parser = AntigravityAcpParser::new(&spec(Some(SID)));
    let loaded = r#"{"jsonrpc":"2.0","id":4,"result":{}}"#.to_owned();
    let events = feed(
        &mut parser,
        [
            initialized(),
            error(3, -32603, "Failed to read session"),
            text(1, "an old answer"),
            tool("old", "run_command", &json!({"CommandLine": "ls"})),
            count(10, 0, 5),
            loaded,
            configured(),
        ],
    );
    assert_eq!(events, []);
    assert_eq!(parser.occupancy(), Some(15));
    let events = feed(
        &mut parser,
        answer(3, "new").into_iter().chain([ended("end_turn")]),
    );
    assert_eq!(final_texts(&events), ["new"]);
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.usage.unwrap().input_tokens, 1000);
}

/// What a captured turn comes to: its end, how its last text starts, its
/// usage as input, cached and output tokens, and how its error starts.
type Captured = (
    &'static str,
    TurnEnd,
    Option<&'static str>,
    Option<(u64, u64, u64)>,
    Option<&'static str>,
);

const DONE: TurnEnd = TurnEnd::Completed;
const FAILED: TurnEnd = TurnEnd::Failed;
const STOPPED: TurnEnd = TurnEnd::Interrupted;

const CAPTURED: &[Captured] = &[
    (
        "basic-turn",
        DONE,
        Some("Hello from mock."),
        Some((1200, 800, 41)),
        None,
    ),
    (
        "command-exit3",
        DONE,
        Some("Mock reply sh"),
        Some((2800, 0, 34)),
        None,
    ),
    (
        "background-command-wakes",
        DONE,
        Some("AFTER-WAKE"),
        Some((3060, 0, 36)),
        None,
    ),
    (
        "background-command-killed",
        DONE,
        Some("WAITING"),
        Some((2030, 0, 23)),
        None,
    ),
    (
        "daemon-command-outlives-the-prompt",
        DONE,
        Some("WAITING"),
        Some((2030, 0, 23)),
        None,
    ),
    (
        "subagent-wakes",
        DONE,
        Some("AFTER-WAKE"),
        Some((3060, 0, 36)),
        None,
    ),
    (
        "subagent-fails",
        DONE,
        Some("AFTER-WAKE"),
        Some((3060, 0, 36)),
        None,
    ),
    (
        "notification-timeout",
        DONE,
        Some("AFTER-WAKE"),
        Some((4100, 0, 50)),
        None,
    ),
    (
        "denied-tools",
        DONE,
        Some("DONE"),
        Some((6210, 0, 81)),
        None,
    ),
    (
        "file-writes",
        DONE,
        Some("DONE"),
        Some((9450, 0, 135)),
        None,
    ),
    ("kit-tools", DONE, Some("DONE"), Some((8360, 0, 116)), None),
    (
        "answer-shaped-like-an-error",
        DONE,
        Some("\n\u{26a0} agent executor error: "),
        Some((1010, 0, 11)),
        None,
    ),
    (
        "unmetered-answer",
        FAILED,
        Some("plain"),
        None,
        Some("ended without a metered answer"),
    ),
    (
        "error-401",
        FAILED,
        None,
        None,
        Some("Error 401 UNAUTHENTICATED: mock failure"),
    ),
    (
        "error-quota",
        FAILED,
        None,
        None,
        Some("You have exhausted your quota on this model."),
    ),
    (
        "error-safety",
        FAILED,
        None,
        Some((5150, 0, 65)),
        Some("A response attempt was blocked by content safety"),
    ),
    (
        "error-after-tool",
        FAILED,
        Some("Before. "),
        Some((1010, 0, 11)),
        Some("Error 401 UNAUTHENTICATED: mock failure"),
    ),
    ("cancelled-tool", STOPPED, None, Some((1010, 0, 11)), None),
    (
        "count-before-text",
        STOPPED,
        Some("WAITING"),
        Some((3060, 0, 36)),
        None,
    ),
];

#[test]
fn captured_turns_end_as_they_should() {
    let mut seen = BTreeSet::new();
    for &(name, end, last, usage, error) in CAPTURED {
        seen.insert(format!("{name}.jsonl"));
        let parser = AntigravityEngine::new().turn_parser(&spec(None));
        let file = format!("{name}.jsonl");
        let (events, outcome) = common_turn::parse_fixture(parser, "antigravity-acp", &file);
        assert_eq!(outcome.end, Some(end), "{name}: {events:#?}");
        let text = outcome.final_text.as_deref();
        assert_eq!(text.is_some(), last.is_some(), "{name}: {text:?}");
        assert!(
            text.unwrap_or_default()
                .starts_with(last.unwrap_or_default()),
            "{name}: {text:?}"
        );
        let used = outcome.usage.map(|usage| {
            let cached = usage.cached_input_tokens.unwrap();
            (usage.input_tokens, cached, usage.output_tokens)
        });
        assert_eq!(used, usage, "{name}");
        assert_eq!(outcome.engine_session.as_deref(), Some(SID));
        let errors = errors(&events);
        assert_eq!(errors.is_empty(), error.is_none(), "{name}: {errors:?}");
        if let Some(error) = error {
            let shown = format!("antigravity turn failed: {error}");
            assert!(errors[0].starts_with(&shown), "{name}: {errors:?}");
        }
        for event in &events {
            assert!(
                !matches!(event, Event::Log(log) if log.level == "warn"),
                "{name}: {event:?}"
            );
        }
    }
    let files: BTreeSet<String> = fs::read_dir(common_turn::fixture_path("antigravity-acp", ""))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(seen, files);
}

/// How a turn with these frames ends once the prompt is answered. Up to
/// then the parser told the same.
fn end_of(lines: Vec<String>) -> (TurnEnd, Vec<Event>) {
    let mut parser = prompted();
    let mut events = feed(&mut parser, lines);
    let answered = parser.answer_waiting();
    events.extend(feed(&mut parser, [ended("end_turn")]));
    assert!(parser.turn_over());
    let outcome = finish(parser);
    assert_eq!(answered, outcome.end == Some(TurnEnd::Completed));
    (outcome.end.unwrap(), events)
}

#[test]
fn antigravity_needs_a_metered_answer() {
    let hi = || text(1, "hi");
    let tally = || count(600, 0, 5);
    let ran = |id: &str| [command(id, 5000), command_ended(id, "completed", 0)];
    let join = |parts: Vec<Vec<String>>| parts.concat();

    for (name, lines) in [
        ("nothing", vec![]),
        ("only a count", vec![tally()]),
        ("only a thought", vec![thought(1, "hm"), tally()]),
        ("no count", vec![hi()]),
        (
            "a tool after the answer",
            join(vec![vec![hi(), tally()], ran("c1").to_vec()]),
        ),
        (
            "a tool still open after it",
            vec![hi(), tally(), command("c1", 5000)],
        ),
        ("a thought after it", vec![hi(), tally(), thought(2, "hm")]),
        (
            "a second text without a count",
            vec![hi(), tally(), text(2, "and")],
        ),
        (
            "a second text behind the same count again",
            vec![hi(), tally(), tally(), text(2, "and")],
        ),
        (
            "a tool between a second count and its text",
            join(vec![
                vec![hi(), tally(), count(900, 0, 9)],
                ran("c1").to_vec(),
                vec![text(2, "and")],
            ]),
        ),
        (
            "a third text behind two counts",
            vec![
                hi(),
                tally(),
                count(900, 0, 9),
                text(2, "and"),
                text(3, "so"),
            ],
        ),
        (
            "a count for an earlier text",
            vec![hi(), thought(1, "hm"), tally(), text(2, "and")],
        ),
        (
            "a tool between count and text",
            join(vec![vec![tally()], ran("c1").to_vec(), vec![hi()]]),
        ),
        (
            "a command that ended after the answer",
            vec![
                command("c1", 500),
                hi(),
                tally(),
                command_ended("c1", "completed", 0),
            ],
        ),
        (
            "a command that failed after it",
            vec![
                command("c1", 500),
                hi(),
                tally(),
                command_ended("c1", "failed", 1),
            ],
        ),
        (
            "another tool that ended with that code",
            vec![
                tool("t1", "read_file", &json!({})),
                hi(),
                tally(),
                command_ended("t1", "failed", -1),
            ],
        ),
    ] {
        let (end, events) = end_of(lines);
        assert_eq!(end, TurnEnd::Failed, "{name}");
        assert_eq!(
            errors(&events),
            ["antigravity turn failed: ended without a metered answer"],
            "{name}"
        );
    }

    // A command killed by a signal after a good answer changes nothing.
    let parser = AntigravityEngine::new().turn_parser(&spec(None));
    let file = "background-command-killed.jsonl";
    let (events, outcome) = common_turn::parse_fixture(parser, "antigravity-acp", file);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, None);
    assert_eq!(final_texts(&events), ["WAITING"]);
}

#[test]
fn an_answer_is_complete_with_its_count_and_survives_a_killed_command() {
    let hi = || text(1, "hi");
    let tally = || count(600, 0, 5);
    let killed = || command_ended("c1", "failed", -1);
    for (name, lines, answer) in [
        ("count after", vec![hi(), tally()], "hi"),
        ("count before", vec![tally(), hi()], "hi"),
        (
            "count before, in pieces",
            vec![tally(), hi(), text(1, " there")],
            "hi there",
        ),
        (
            "count after a tool",
            [
                command("c1", 5000),
                command_ended("c1", "completed", 0),
                tally(),
                hi(),
            ]
            .to_vec(),
            "hi",
        ),
        (
            "a command killed by a signal",
            vec![command("c1", 500), hi(), tally(), killed()],
            "hi",
        ),
        (
            "a command killed inside the answer, count after",
            vec![
                command("c1", 500),
                text(3, "The server "),
                killed(),
                text(3, "is down"),
                tally(),
            ],
            "The server is down",
        ),
        (
            "a command killed inside the answer, count before",
            vec![
                command("c1", 500),
                tally(),
                text(3, "The server "),
                killed(),
                text(3, "is down"),
            ],
            "The server is down",
        ),
    ] {
        let mut parser = prompted();
        let mut events = feed(&mut parser, lines);
        assert!(parser.answer_waiting(), "{name}");
        events.extend(feed(&mut parser, [ended("end_turn")]));
        assert_eq!(errors(&events), [""; 0], "{name}");
        assert_eq!(final_texts(&events), [answer], "{name}");
        let outcome = finish(parser);
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{name}: {events:?}");
        assert_eq!(outcome.final_text.as_deref(), Some(answer), "{name}");
        assert_eq!(outcome.stopped_commands, None, "{name}");
    }

    // Any other reason to stop is no completion either.
    let mut parser = prompted();
    feed(&mut parser, answer(1, "cut"));
    let events = feed(&mut parser, [ended("max_tokens")]);
    assert_eq!(
        errors(&events),
        ["antigravity turn failed: stopped with max_tokens"]
    );
}

/// Checks that a turn with these frames completes with these texts.
fn completes_with(lines: Vec<String>, texts: &[&str]) {
    let (end, events) = end_of(lines);
    assert_eq!(errors(&events), [""; 0]);
    assert_eq!(end, TurnEnd::Completed);
    assert_eq!(final_texts(&events), texts);
}

/// The end of a subagent wakes the model without a tool frame, and the count
/// of that call can come before its text.
#[test]
fn a_woken_answer_is_complete_with_its_count_first() {
    let lines = [
        &subagent("s1")[..],
        &[text(3, "WAITING"), count(1000, 0, 10)],
        &[count(2000, 0, 21), text(5, "\n\nAFTER-WAKE")],
    ]
    .concat();
    completes_with(lines, &["WAITING", "AFTER-WAKE"]);
}

/// So can the count of a call that is made again after it broke off.
#[test]
fn a_retried_answer_is_complete_with_its_count_first() {
    let retry = [count(2000, 0, 21), text(5, "\n\nwhole "), text(5, "answer")];
    for partial in [
        [text(3, "partial "), count(1000, 0, 10)],
        [count(1000, 0, 10), text(3, "partial ")],
    ] {
        let lines = [&partial[..], &retry].concat();
        completes_with(lines, &["partial ", "whole answer"]);
    }
}

/// The CLI answers the prompt without waiting for a daemon command, which
/// then ends with the process.
#[test]
fn commands_still_open_when_the_prompt_is_answered_are_counted() {
    let parser = AntigravityEngine::new().turn_parser(&spec(None));
    let file = "daemon-command-outlives-the-prompt.jsonl";
    let (events, outcome) = common_turn::parse_fixture(parser, "antigravity-acp", file);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(final_texts(&events), ["WAITING"]);
    assert_eq!(outcome.stopped_commands, Some(1));

    // Only commands count, and only those that still run.
    let mut parser = prompted();
    feed(
        &mut parser,
        [
            command("c1", 500),
            command("c2", 5000),
            command("c3", 500),
            tool("t1", "generate_image", &json!({})),
            command_ended("c3", "completed", 0),
        ],
    );
    feed(&mut parser, answer(1, "up"));
    feed(&mut parser, [ended("end_turn")]);
    assert_eq!(finish(parser).stopped_commands, Some(2));
}

#[test]
fn file_tools_name_the_path_they_write() {
    let parser = AntigravityEngine::new().turn_parser(&spec(None));
    let (events, _) = common_turn::parse_fixture(parser, "antigravity-acp", "file-writes.jsonl");
    let started: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolStarted(tool) => Some((tool.tool.as_str(), tool.args["file_path"].as_str())),
            _ => None,
        })
        .collect();
    let notes = Some("/workspace/notes.txt");
    assert!(started.contains(&("write", notes)), "{started:?}");
    assert!(started.contains(&("edit", notes)), "{started:?}");
    assert!(started.contains(&("write", Some("/tmp/outside.txt"))));
    let finished = events
        .iter()
        .filter(|e| matches!(e, Event::ToolFinished(_)));
    assert_eq!(finished.count(), started.len());

    let parser = AntigravityEngine::new().turn_parser(&spec(None));
    let (events, _) = common_turn::parse_fixture(parser, "antigravity-acp", "kit-tools.jsonl");
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::ToolStarted(t) if t.tool.starts_with("mcp__"))),
        "{events:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn an_answered_turn_waits_as_long_as_its_open_work_allows() {
    let requested = Duration::from_secs(5);
    let moved = Duration::from_mins(10);
    let notified =
        json!({"CommandLine": "make", "WaitMsBeforeAsync": 500, "NotificationTimeoutSeconds": 3});
    let cases = [
        ("asked for", vec![command("c1", 500)], requested, 1),
        (
            "two asked for",
            vec![command("c1", 500), command("c2", 1000)],
            requested,
            2,
        ),
        ("moved", vec![command("c1", 5000)], moved, 1),
        (
            "both",
            vec![command("c1", 500), command("c2", 5000)],
            moved,
            2,
        ),
        (
            "to be told about",
            vec![tool("c1", "run_command", &notified)],
            moved,
            1,
        ),
        (
            "no command",
            vec![tool("t1", "generate_image", &json!({}))],
            moved,
            0,
        ),
        ("unknown", vec![], moved, 0),
    ];
    for (name, open, grace, commands) in cases {
        let mut parser = prompted();
        feed(&mut parser, open);
        assert_eq!(parser.deadline(), None, "{name}");
        advance(Duration::from_mins(1)).await;
        feed(&mut parser, answer(1, "running"));
        assert!(
            parser.answer_waiting() && parser.background_wait(),
            "{name}"
        );
        assert_eq!(parser.deadline(), Some(Instant::now() + grace), "{name}");

        // A frame that is not the model's leaves the time alone.
        let due = parser.deadline();
        advance(Duration::from_secs(1)).await;
        let title = json!({"sessionUpdate": "session_info_update", "title": "t"});
        feed(&mut parser, [update(&title)]);
        assert_eq!(parser.deadline(), due, "{name}");

        advance(grace).await;
        parser.on_deadline();
        assert!(parser.turn_over(), "{name}");
        // Nothing the CLI sends afterwards counts.
        assert_eq!(feed(&mut parser, [text(2, "late"), ended("end_turn")]), []);
        let outcome = finish(parser);
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{name}");
        assert_eq!(outcome.stopped_commands, Some(commands), "{name}");
        assert_eq!(outcome.final_text.as_deref(), Some("running"), "{name}");
        let usage = outcome.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (1000, 50));
    }

    // It counts from the end of an answer whose count came first.
    let mut parser = prompted();
    feed(
        &mut parser,
        [command("c1", 500), count(600, 0, 5), text(1, "still ")],
    );
    advance(Duration::from_secs(4)).await;
    feed(&mut parser, [text(1, "writing")]);
    assert_eq!(parser.deadline(), Some(Instant::now() + requested));

    // The end of one command starts the time anew for the other.
    let mut parser = prompted();
    feed(&mut parser, [command("c1", 5000), command("c2", 500)]);
    feed(&mut parser, answer(1, "running"));
    advance(Duration::from_secs(100)).await;
    feed(&mut parser, [command_ended("c1", "failed", -1)]);
    assert_eq!(parser.deadline(), Some(Instant::now() + requested));
}

#[tokio::test(start_paused = true)]
async fn a_workflow_holds_the_turn_until_it_ends() {
    let start = || {
        let mut parser = prompted();
        let script = json!({"Description": "d", "Script": "print(1)"});
        feed(
            &mut parser,
            [command("c1", 500), tool("w1", "run_workflow", &script)],
        );
        feed(&mut parser, answer(1, "waiting"));
        parser
    };
    let mut parser = start();
    advance(Duration::from_hours(1)).await;
    assert_eq!(parser.deadline(), None);
    assert!(parser.background_wait() && parser.answer_waiting());

    // Its end wakes the model, and the command alone gets its own time.
    let over = json!({
        "sessionUpdate": "tool_call_update",
        "toolCallId": "w1",
        "status": "completed",
    });
    feed(&mut parser, [update(&over)]);
    assert!(!parser.answer_waiting());
    feed(&mut parser, answer(3, "\n\nwoke"));
    assert_eq!(
        parser.deadline(),
        Some(Instant::now() + Duration::from_secs(5))
    );

    // The ceiling of the turn still ends the wait.
    let mut parser = start();
    assert!(parser.on_ceiling().is_some());
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("waiting"));
    assert_eq!(outcome.stopped_commands, Some(1));
}

/// A model call that breaks off leaves a partial text with its count, which
/// looks like an answer until the next attempt writes more.
#[tokio::test(start_paused = true)]
async fn a_model_call_that_is_tried_again_holds_the_turn() {
    let requested = Duration::from_secs(5);
    let broken = json!({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "ERROR",
        "content": "partial ", "error": "unexpected EOF"})
    .to_string();
    let retried = json!({"source": "SYSTEM", "type": "ERROR_MESSAGE", "status": "DONE",
        "error": "API error (attempt 1): unexpected EOF"})
    .to_string();
    let quiet = step(
        "SYSTEM_MESSAGE",
        "[Message] sender=system priority=MESSAGE_PRIORITY_LOW content=note",
    );
    for (name, failed) in [
        ("the broken call", vec![broken.clone()]),
        // A call that fails before its first text leaves only this line.
        ("the retry", vec![retried.clone()]),
        (
            "both, twice",
            vec![broken.clone(), retried.clone(), broken, retried],
        ),
        (
            "a message meanwhile",
            vec![
                json!({"type": "ERROR_MESSAGE", "status": "DONE"}).to_string(),
                quiet,
            ],
        ),
    ] {
        let mut parser = prompted();
        let tell = |parser: &mut AntigravityAcpParser, line: &str| {
            assert_eq!(parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, line), []);
        };
        feed(&mut parser, [command("c1", 500)]);
        tell(&mut parser, &step("PLANNER_RESPONSE", ""));
        feed(&mut parser, answer(3, "partial "));
        assert_eq!(parser.deadline(), Some(Instant::now() + requested));
        for line in &failed {
            tell(&mut parser, line);
        }
        advance(Duration::from_millis(7500)).await;
        assert_eq!(parser.deadline(), None, "{name}");

        // The transcript can be read before the answer it tells of.
        tell(&mut parser, &step("PLANNER_RESPONSE", "whole"));
        assert_eq!(
            parser.deadline(),
            Some(Instant::now() + requested),
            "{name}"
        );
        advance(Duration::from_secs(1)).await;
        feed(&mut parser, answer(5, "\n\nwhole"));
        assert_eq!(
            parser.deadline(),
            Some(Instant::now() + requested),
            "{name}"
        );
        advance(requested).await;
        parser.on_deadline();
        let outcome = finish(parser);
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "{name}");
        assert_eq!(outcome.final_text.as_deref(), Some("whole"), "{name}");
        assert_eq!(outcome.stopped_commands, Some(1), "{name}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_subagent_holds_the_turn_until_the_transcript_ends_it() {
    let requested = Duration::from_secs(5);
    let start = || {
        let mut parser = prompted();
        feed(
            &mut parser,
            subagent("s1").into_iter().chain([command("c1", 500)]),
        );
        feed(&mut parser, answer(1, "waiting"));
        parser
    };
    let tell = |parser: &mut AntigravityAcpParser, line: &str| {
        assert_eq!(parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, line), []);
    };
    // Without a transcript every subagent counts as running.
    let mut parser = start();
    assert_eq!(parser.deadline(), None);
    assert!(parser.background_wait() && parser.answer_waiting());
    tell(&mut parser, &child_created(CHILD));
    assert_eq!(parser.deadline(), None);

    // The end of a subagent wakes the model, whose call can take any time.
    let idle = format!("Subagent {CHILD} has gone idle. This was its last response: C");
    let died = format!(
        "The subagent Helper (self) with id \"{CHILD}\" encountered an error and has stopped"
    );
    for end in [idle, died] {
        let mut parser = start();
        tell(&mut parser, &child_created(CHILD));
        tell(&mut parser, &notice(&end));
        advance(Duration::from_mins(3)).await;
        assert_eq!(parser.deadline(), None, "{end}");
        feed(&mut parser, answer(5, "\n\nwoke"));
        tell(&mut parser, &step("PLANNER_RESPONSE", "woke"));
        assert_eq!(parser.deadline(), Some(Instant::now() + requested), "{end}");
    }

    // A message starts it again, and a kill ends it.
    let mut parser = start();
    tell(&mut parser, &child_created(CHILD));
    let call = |name: &str, args: Value| {
        json!({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": name, "args": args}]})
            .to_string()
    };
    for (line, runs) in [
        (
            call(
                "manage_subagents",
                json!({"Action": "kill", "ConversationIds": [CHILD]}),
            ),
            false,
        ),
        (
            call(
                "send_message",
                json!({"Recipient": CHILD, "Message": "go on"}),
            ),
            true,
        ),
        (
            call("manage_subagents", json!({"Action": "kill_all"})),
            false,
        ),
    ] {
        tell(&mut parser, &line);
        assert_eq!(parser.deadline().is_none(), runs, "{line}");
    }
}

/// With the count of the woken call in front of its text, an open command
/// gets the same time as behind any other answer.
#[tokio::test(start_paused = true)]
async fn a_woken_answer_with_its_count_first_gives_a_command_its_time() {
    let requested = Duration::from_secs(5);
    let mut parser = prompted();
    feed(
        &mut parser,
        subagent("s1").into_iter().chain([command("c1", 500)]),
    );
    feed(&mut parser, answer(1, "waiting"));
    for line in [
        child_created(CHILD),
        notice(&format!("Subagent {CHILD} has gone idle.")),
        step("PLANNER_RESPONSE", "woke"),
    ] {
        parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, &line);
    }
    advance(Duration::from_secs(3)).await;
    feed(&mut parser, [count(900, 400, 70), text(5, "\n\nwoke")]);
    assert_eq!(parser.deadline(), Some(Instant::now() + requested));
    advance(requested).await;
    parser.on_deadline();
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.final_text.as_deref(), Some("woke"));
    assert_eq!(outcome.stopped_commands, Some(1));
}

/// The CLI refuses a message to a subagent that was killed or that it does
/// not know, which starts nothing.
#[tokio::test(start_paused = true)]
async fn a_refused_message_starts_no_subagent() {
    const OTHER: &str = "01a2ab20-0000-7000-8000-00000000000d";
    let call = |calls: &[Value]| {
        json!({"type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": calls}).to_string()
    };
    let message =
        |to: &str| json!({"name": "send_message", "args": {"Recipient": to, "Message": "go on"}});
    let kill = json!({"name": "manage_subagents",
        "args": {"Action": "kill", "ConversationIds": [CHILD]}});
    let shell = json!({"name": "run_command", "args": {"CommandLine": "echo hi"}});
    let refused = |why: &str| {
        json!({"type": "GENERIC", "status": "ERROR", "error": why,
            "content": format!("Encountered error in step execution: {why}")})
        .to_string()
    };
    let killed = format!("subagent \"{CHILD}\" is killed");
    let unknown = format!("recipient \"{OTHER}\" not found");
    let sent = step("GENERIC", &format!("Message sent to \"{CHILD}\"."));
    let ran = step("GENERIC", "Command exited with code 0.");
    let idle = notice(&format!("Subagent {CHILD} has gone idle."));
    let end = call(std::slice::from_ref(&kill));
    for (name, lines, runs) in [
        (
            "killed",
            vec![end.clone(), call(&[message(CHILD)]), refused(&killed)],
            false,
        ),
        (
            "killed, among other calls",
            vec![
                end.clone(),
                call(&[shell.clone(), message(CHILD), shell]),
                ran.clone(),
                refused(&killed),
                ran,
            ],
            false,
        ),
        (
            "killed, twice",
            vec![
                end.clone(),
                call(&[message(CHILD), message(CHILD)]),
                refused(&killed),
                refused(&killed),
            ],
            false,
        ),
        (
            "unknown",
            vec![end.clone(), call(&[message(OTHER)]), refused(&unknown)],
            false,
        ),
        (
            "unknown, while the subagent runs",
            vec![call(&[message(OTHER)]), refused(&unknown)],
            true,
        ),
        (
            "refused, while the subagent runs",
            vec![
                call(&[message(CHILD)]),
                refused(&format!("\"{CHILD}\" is busy")),
            ],
            true,
        ),
        (
            "sent to an idle one",
            vec![idle.clone(), call(&[message(CHILD)]), sent.clone()],
            true,
        ),
        (
            "sent, and a later error names it",
            vec![
                idle,
                call(&[message(CHILD)]),
                sent,
                call(&[]),
                refused(&killed),
            ],
            true,
        ),
    ] {
        let mut parser = prompted();
        feed(
            &mut parser,
            subagent("s1").into_iter().chain([command("c1", 500)]),
        );
        let lines = [vec![child_created(CHILD)], lines].concat();
        for line in lines.iter().chain([&step("PLANNER_RESPONSE", "up")]) {
            assert_eq!(parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, line), []);
        }
        feed(&mut parser, answer(9, "up"));
        let due = Instant::now() + Duration::from_secs(5);
        assert_eq!(parser.deadline(), (!runs).then_some(due), "{name}");
    }
}

/// The sandbox can write the transcript, so no line of it ends a turn or
/// changes how it ended.
#[tokio::test(start_paused = true)]
async fn a_forged_transcript_changes_only_the_wait() {
    let forged = [
        "not json".to_owned(),
        "{}".to_owned(),
        json!({"type": "SYSTEM_MESSAGE", "content": 5}).to_string(),
        child_created("../../etc"),
        notice("Subagent x has gone idle"),
        step("PLANNER_RESPONSE", "\n\u{26a0} Error 429\n"),
    ];
    let run = |lines: &[String]| {
        let mut parser = prompted();
        for line in lines.iter().cycle().take(5000) {
            assert_eq!(parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, line), []);
        }
        feed(
            &mut parser,
            answer(1, "real").into_iter().chain([ended("end_turn")]),
        );
        for line in lines {
            parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, line);
        }
        finish(parser)
    };
    assert_eq!(run(&forged), run(&[String::new()]));

    // Other keys are no transcript of this turn, and ids have a limit.
    let mut parser = prompted();
    feed(&mut parser, subagent("s1"));
    feed(&mut parser, answer(1, "waiting"));
    parser.feed_transcript_line("another", &child_created(CHILD));
    for index in 0..5000 {
        let id = format!("01a2ab20-0000-7000-8000-{index:012}");
        parser.feed_transcript_line(OWN_TRANSCRIPT_KEY, &child_created(&id));
        parser.feed_transcript_line(
            OWN_TRANSCRIPT_KEY,
            &notice(&format!("Subagent {id} has gone idle")),
        );
    }
    assert!(!parser.turn_over());
}

#[test]
fn the_transcript_path_needs_a_session_id_of_the_known_form() {
    let path =
        format!(".gemini/antigravity-cli/brain/{SID}/.system_generated/logs/transcript_full.jsonl");
    // A stored conversation is known before the process starts.
    let parser = AntigravityAcpParser::new(&spec(Some(SID)));
    assert_eq!(parser.own_transcript(), Some(path.clone()));
    assert_eq!(prompted().own_transcript(), Some(path));
    for odd in ["../../other", "", "a/b"] {
        let parser = AntigravityAcpParser::new(&spec(Some(odd)));
        assert_eq!(parser.own_transcript(), None, "{odd:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_error_text_with_no_answer_behind_it_fails_the_turn() {
    let quota = "You have exhausted your quota on this model.";
    let mut parser = prompted();
    let events = feed(&mut parser, [failure(1, quota)]);
    assert_eq!(events, [], "the text waits for what follows it");
    let due = parser.deadline();
    assert_eq!(due, Some(Instant::now() + Duration::from_secs(2)));
    assert!(!parser.answer_waiting());
    // The title of the conversation proves nothing about the prompt.
    let title = json!({"sessionUpdate": "session_info_update", "title": "t"});
    feed(&mut parser, [update(&title)]);
    assert_eq!(parser.deadline(), due);
    parser.feed_stderr_line(
        "E1225 errorreport.go:271] generating and executing: Error 429, Message: x, retryDelay:7s]]",
    );
    advance(Duration::from_secs(2)).await;
    let events = parser.on_deadline();
    assert_eq!(
        errors(&events),
        [format!("antigravity turn failed: {quota}")]
    );
    assert_eq!(written(&mut parser)[0]["method"], "session/cancel");
    assert!(parser.turn_over());
    assert!(finish(parser).rate_limit.unwrap().reset_unix.is_some());

    // More of the turn shows that the model wrote it.
    for (name, next) in [
        ("its count", count(600, 0, 5)),
        ("the rest of it", text(1, "and more")),
        ("a tool", command("c1", 5000)),
        ("a thought", thought(2, "hm")),
    ] {
        let mut parser = prompted();
        let events = feed(&mut parser, [failure(1, "careful"), next]);
        assert_matches!(
            &events[0],
            Event::AgentText(t) if t.text == "\n\u{26a0} careful\n",
            "{name}: {events:?}"
        );
        assert_eq!(parser.answer_waiting(), name == "its count", "{name}");
        assert_eq!(parser.deadline().is_some(), name == "its count", "{name}");
    }

    // A count in front of an error does not make it an answer.
    let mut parser = prompted();
    let events = feed(
        &mut parser,
        [
            count(600, 0, 5),
            failure(1, "Error 503, Message: busy"),
            ended("end_turn"),
        ],
    );
    assert_eq!(
        errors(&events),
        ["antigravity turn failed: Error 503: busy"]
    );
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.overload.unwrap().detail, "Error 503: busy");

    // The stream can end before the prompt is answered.
    let mut parser = prompted();
    feed(&mut parser, [failure(1, quota)]);
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert!(outcome.rate_limit.is_some());
}

/// The log is another stream, so its line about a quota can arrive after
/// the answer to the prompt.
#[tokio::test(start_paused = true)]
async fn a_quota_waits_shortly_for_its_reset_time() {
    let line = "E1225 04:11:24 305 errorreport.go:271] agent executor error: Error 429, Message: \
                quota, Details: [map[metadata:map[quotaResetTimeStamp:2099-01-01T00:00:00Z]]]";
    let failed = || {
        let mut parser = prompted();
        // A line about something else holds no reset time.
        parser.feed_stderr_line("E1225 04:11:20 1 errorreport.go:271] trajectory already loaded");
        let quota = failure(1, "You have exhausted your quota on this model.");
        let events = feed(&mut parser, [quota, ended_unmetered()]);
        assert_eq!(errors(&events).len(), 1);
        assert!(!parser.turn_over());
        parser
    };
    let mut parser = failed();
    assert_eq!(parser.feed_stderr_line(line), []);
    assert!(parser.turn_over());
    let limit = finish(parser).rate_limit.unwrap();
    assert_eq!(limit.reset_unix, Some(4_070_908_800));

    let mut parser = failed();
    advance(Duration::from_millis(500)).await;
    assert!(parser.deadline().unwrap() <= Instant::now());
    parser.on_deadline();
    assert!(parser.turn_over());
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Failed));
    assert_eq!(outcome.rate_limit.unwrap().reset_unix, None);
}

/// The log line of a quota that resets at `reset`, for what `start` names.
fn quota_line(start: &str, reset: &str) -> String {
    format!(
        "E1225 04:11:24 305 errorreport.go:271] {start}Error 429, Message: You have exhausted \
         your capacity on this model., Status: RESOURCE_EXHAUSTED, Details: \
         [map[metadata:map[quotaResetTimeStamp:{reset}]]]"
    )
}

/// The CLI titles each new conversation with a model of its own, whose quota
/// resets at another time.
fn title_line() -> String {
    let start = format!("conversation title generation for {SID}: ");
    quota_line(&start, "2098-01-01T00:00:00Z")
}

/// The two lines the CLI writes about the turn itself.
fn turn_lines() -> [String; 2] {
    [
        "agent executor error: generating and executing: ",
        "generating and executing: ",
    ]
    .map(|start| quota_line(start, "2099-01-01T00:00:00Z"))
}

#[tokio::test(start_paused = true)]
async fn the_quota_of_the_title_does_not_end_the_wait_for_that_of_the_turn() {
    let quota = failure(1, "You have exhausted your quota on this model.");
    for line in turn_lines() {
        let mut parser = prompted();
        parser.feed_stderr_line(&title_line());
        feed(&mut parser, [quota.clone(), ended_unmetered()]);
        assert!(!parser.turn_over(), "{line}");
        parser.feed_stderr_line(&title_line());
        assert!(!parser.turn_over(), "{line}");
        parser.feed_stderr_line(&line);
        assert!(parser.turn_over(), "{line}");
        let limit = finish(parser).rate_limit.unwrap();
        assert_eq!(limit.reset_unix, Some(4_070_908_800), "{line}");
    }
}

#[test]
fn the_quota_of_the_title_does_not_replace_that_of_the_turn() {
    let quota = failure(1, "You have exhausted your quota on this model.");
    for line in turn_lines() {
        let mut parser = prompted();
        parser.feed_stderr_line(&line);
        parser.feed_stderr_line(&title_line());
        feed(&mut parser, [quota.clone(), ended_unmetered()]);
        assert!(parser.turn_over(), "{line}");
        let limit = finish(parser).rate_limit.unwrap();
        assert_eq!(limit.reset_unix, Some(4_070_908_800), "{line}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_interrupt_ends_the_turn_with_or_without_an_answer() {
    // Before the prompt there is nothing to cancel.
    let mut parser = AntigravityAcpParser::new(&spec(None));
    assert!(parser.interrupt() && parser.turn_over());
    assert_eq!(written(&mut parser), Vec::<Value>::new());

    for (name, lines) in [
        ("an answer", answer(1, "half").to_vec()),
        (
            "an error text",
            vec![failure(1, "Error 401, Message: no"), count(600, 400, 50)],
        ),
        (
            "a held error text",
            vec![count(600, 400, 50), failure(1, "Error 401, Message: no")],
        ),
    ] {
        for replies in [true, false] {
            let mut parser = prompted();
            feed(&mut parser, lines.clone());
            assert!(parser.interrupt());
            assert_eq!(written(&mut parser)[0]["method"], "session/cancel");
            assert!(!parser.answer_waiting() && !parser.background_wait());
            if replies {
                feed(&mut parser, [text(2, "late"), ended("cancelled")]);
            } else {
                advance(Duration::from_secs(5)).await;
                assert_eq!(parser.deadline(), Some(Instant::now()));
                parser.on_deadline();
            }
            assert!(parser.turn_over(), "{name}");
            let outcome = finish(parser);
            assert_eq!(outcome.end, Some(TurnEnd::Interrupted), "{name}");
            assert_eq!(outcome.usage.unwrap().input_tokens, 1000, "{name}");
        }
    }
}

#[test]
fn a_ceiling_keeps_an_answer_and_counts_the_commands() {
    let mut parser = prompted();
    feed(&mut parser, [command("c1", 5000), command("c2", 500)]);
    assert!(parser.on_ceiling().is_none(), "there is no answer to keep");
    // A message whose count came first can still go on, so its text is
    // complete only here.
    feed(
        &mut parser,
        [
            command_ended("c2", "completed", 0),
            count(600, 400, 50),
            text(3, "still "),
        ],
    );
    feed(&mut parser, [text(3, "building")]);
    let (grace, events) = parser.on_ceiling().unwrap();
    assert_eq!(grace, Duration::ZERO);
    assert_eq!(final_texts(&events), ["still building"]);
    let outcome = finish(parser);
    assert_eq!(outcome.end, Some(TurnEnd::Completed));
    assert_eq!(outcome.stopped_commands, Some(1));
    assert_eq!(outcome.usage.unwrap().cached_input_tokens, Some(400));

    // A turn cut in the middle of its work still reports what it spent.
    let mut parser = prompted();
    feed(&mut parser, [count(600, 400, 50), command("c1", 5000)]);
    let outcome = finish(parser);
    assert_eq!(outcome.end, None);
    assert_eq!(outcome.usage.unwrap().output_tokens, 50);
}

#[test]
fn a_request_of_the_cli_always_gets_an_answer() {
    let mut parser = prompted();
    let ask = |method: &str| {
        json!({"jsonrpc": "2.0", "id": "1", "method": method, "params": {"options": [
            {"optionId": "allow", "kind": "allow_once"}, {"optionId": "deny", "kind": "reject_once"},
        ]}})
        .to_string()
    };
    let events = feed(&mut parser, [ask("session/request_permission")]);
    assert_eq!(events, []);
    let events = feed(&mut parser, [ask("elicitation/create")]);
    assert_matches!(&events[..], [Event::Log(log)] if log.level == "warn");
    let replies = written(&mut parser);
    assert_eq!(replies[0]["result"]["outcome"]["optionId"], "allow");
    assert_eq!(replies[1]["error"]["code"], -32601);
    assert!(replies.iter().all(|reply| reply["id"] == "1"));
}

#[test]
fn frames_of_another_session_change_nothing() {
    let mut parser = prompted();
    let foreign = |line: &str| line.replace(SID, CHILD);
    let [words, tally] = answer(1, "not mine");
    let events = feed(&mut parser, [foreign(&words), foreign(&tally)]);
    assert!(
        events
            .iter()
            .all(|e| matches!(e, Event::Log(log) if log.level == "warn"))
    );
    assert!(!parser.answer_waiting());
    assert_eq!(parser.occupancy(), None);
}

/// The CLI goes on when it cannot save the conversation, so the loss is
/// told once, in ctx's own words.
#[test]
fn a_full_disk_is_reported_once() {
    let mut parser = prompted();
    let line = "E1227 20:36:34.570127 111 errorreport.go:271] write \
                /ctx/profile/antigravity/.gemini/x.tmp: no space left on device";
    let told = ["antigravity could not save its state: no space left on device"];
    assert_eq!(errors(&parser.feed_stderr_line(line)), told);
    assert_eq!(parser.feed_stderr_line(line), []);
    feed(
        &mut parser,
        answer(1, "done").into_iter().chain([ended("end_turn")]),
    );
    assert_eq!(finish(parser).end, Some(TurnEnd::Completed));
}
