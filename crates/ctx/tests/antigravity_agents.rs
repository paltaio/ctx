//! What an antigravity session gives its agents and what it sees of them:
//! the kit's servers and skills, the tools that are denied, and the
//! subagents that the transcripts of a turn tell of. Nothing here contacts
//! a provider.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::assert_matches;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use ctx::engine::antigravity::{AntigravityAcpParser, AntigravityEngine, AntigravitySettings};
use ctx::engine::{
    Engine, NativeEnd, NativeOp, OWN_TRANSCRIPT_KEY, ProfileAuth, StopCause, TurnParser, TurnSpec,
};
use ctx::harness::HarnessConfig;
use ctx::image::config::EngineSettingsConfig;
use ctx::kits::{KitManifest, McpServer, McpTransport, ResolvedKit};
use ctx::session::{ManagerConfig, SessionError};
use ctx::store::Store;
use ctx::wire::{AgentSource, AgentStatus, Event, ToolFinished};
use serde_json::{Value, json};

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;

use common_antigravity::{
    CHILD, SID, answer, asked, call_failed, calls, command, configured, idle, initialized, kill,
    killed, message, opened, returned, says, started, subagent, tool, transcript, transcript_path,
};
use common_fake::{ScriptEngine, create_spec, lines, sleep_line, wait_text, wait_until};

const GRANDCHILD: &str = "01a2ab20-0000-7000-8000-00000000000d";
const LOWEST: &str = "01a2ab20-0000-7000-8000-00000000000e";

fn server(name: &str) -> McpServer {
    McpServer {
        name: name.to_owned(),
        transport: McpTransport::Stdio,
        command: Some("serve".to_owned()),
        args: Vec::new(),
        env: BTreeMap::new(),
        url: None,
        headers: BTreeMap::new(),
        egress: Vec::new(),
    }
}

fn kit(mcp: Vec<McpServer>) -> ResolvedKit {
    ResolvedKit {
        name: "tools".to_owned(),
        manifest: KitManifest {
            mcp,
            ..KitManifest::default()
        },
    }
}

/// The parser of a turn on this conversation whose prompt the CLI has.
fn prompted(session: Option<&str>, servers: &[&str]) -> AntigravityAcpParser {
    let spec = TurnSpec {
        kit: Some(kit(servers.iter().map(|name| server(name)).collect())),
        ..common_turn::spec("gemini-3.6-flash", session)
    };
    let mut parser = AntigravityAcpParser::new(&spec);
    for line in [initialized(), opened(), configured()] {
        parser.feed_line(&line);
    }
    parser
}

/// The lines of a transcript the CLI wrote.
fn captured(name: &str) -> Vec<String> {
    let path = common_turn::fixture_path("antigravity/transcripts", &format!("{name}.jsonl"));
    let text = fs::read_to_string(path).unwrap();
    text.lines().map(str::to_owned).collect()
}

/// Feeds lines of one transcript and returns the events and the operations
/// they lead to.
fn feed(
    parser: &mut AntigravityAcpParser,
    key: &str,
    lines: &[String],
) -> (Vec<Event>, Vec<NativeOp>) {
    let lines = lines.iter();
    let events = lines.flat_map(|line| parser.feed_transcript_line(key, line));
    let events = events.collect();
    (events, parser.take_native_ops())
}

fn own(parser: &mut AntigravityAcpParser, lines: &[String]) -> Vec<NativeOp> {
    let (events, ops) = feed(parser, OWN_TRANSCRIPT_KEY, lines);
    assert_eq!(events, [], "the stream tells what the root does");
    ops
}

/// An operation in short.
fn brief(op: &NativeOp) -> String {
    match op {
        NativeOp::Open {
            key, parent, name, ..
        } => format!(
            "open {} {} under {}",
            &key[35..],
            name.as_deref().unwrap_or("-"),
            parent.as_deref().map_or("root", |parent| &parent[35..]),
        ),
        NativeOp::Close { key, end } => match end {
            NativeEnd::Completed { message } => format!(
                "completed {} {}",
                &key[35..],
                message.as_deref().unwrap_or("-")
            ),
            NativeEnd::Failed { message, cause } => {
                let expected = if message == "killed" {
                    StopCause::Interrupted
                } else {
                    StopCause::Error
                };
                assert_eq!(*cause, expected, "{key}");
                format!("failed {} {message}", &key[35..])
            }
            NativeEnd::Orphaned => format!("orphaned {}", &key[35..]),
        },
        other => panic!("{other:?}"),
    }
}

fn briefs(ops: &[NativeOp]) -> Vec<String> {
    ops.iter().map(brief).collect()
}

fn texts(events: &[Event]) -> Vec<&str> {
    let texts = events.iter().filter_map(|event| match event {
        Event::AgentText(text) => Some(text.text.as_str()),
        _ => None,
    });
    texts.collect()
}

#[test]
fn a_kit_brings_its_servers_and_skills() {
    let echo = McpServer {
        args: vec!["-v".to_owned(), "${HOME}".to_owned()],
        env: BTreeMap::from([("TOKEN".to_owned(), "a $literal \"value\"".to_owned())]),
        ..server("echo")
    };
    let web = McpServer {
        transport: McpTransport::Http,
        command: None,
        url: Some("https://mcp.example/mcp".to_owned()),
        headers: BTreeMap::from([("Authorization".to_owned(), "Bearer ${KEY}".to_owned())]),
        ..server("web")
    };
    let engine = AntigravityEngine::new();
    let files = |kit: Option<&ResolvedKit>| -> BTreeMap<String, String> {
        let files = engine.session_files(Some("prologue"), kit, &ProfileAuth::default());
        files.into_iter().map(|f| (f.name, f.content)).collect()
    };
    let with = files(Some(&kit(vec![echo, web])));
    let config: Value = serde_json::from_str(&with[".gemini/config/mcp_config.json"]).unwrap();
    // The CLI expands no variables, so the values are those of the kit.
    let expected = json!({"mcpServers": {
        "echo": {
            "command": "serve",
            "args": ["-v", "${HOME}"],
            "env": {"TOKEN": "a $literal \"value\""},
        },
        "web": {
            "serverUrl": "https://mcp.example/mcp",
            "headers": {"Authorization": "Bearer ${KEY}"},
        },
    }});
    assert_eq!(config, expected);

    // Without a server the CLI's own file is left alone.
    let without = files(None);
    assert_eq!(files(Some(&kit(Vec::new()))), without);
    let names: Vec<&str> = without.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            ".gemini/antigravity-cli/settings.json",
            ".gemini/config/hooks.json"
        ]
    );

    let skills = engine.kit_skills_dir("tools");
    assert_eq!(skills.as_deref(), Some(".gemini/config/skills"));
    // Both are the session's own.
    let shadowed: BTreeSet<&str> = engine.shadow_entries().iter().map(|e| e.name).collect();
    assert!(shadowed.contains(".gemini/config/skills"));
    assert!(shadowed.contains(".gemini/config/mcp_config.json"));
}

#[test]
fn mcp_tools_are_named_after_their_server() {
    let lazy =
        |server: &str, tool: &str| json!({"ServerName": server, "ToolName": tool, "Arguments": {}});
    for (name, input, shown) in [
        (
            "call_mcp_tool",
            lazy("kit-echo", "say"),
            "mcp__kit-echo__say",
        ),
        // A server that is not the kit's.
        ("call_mcp_tool", lazy("other", "a_b"), "mcp__other__a_b"),
        ("call_mcp_tool", json!({}), "call_mcp_tool"),
        ("mcp_kit-echo_say", json!({}), "mcp__kit-echo__say"),
        ("mcp_kit_say", json!({}), "mcp__kit__say"),
        // The longest server that fits.
        ("mcp_kit_a_say_it", json!({}), "mcp__kit_a__say_it"),
        ("mcp_kit_a_b_say", json!({}), "mcp__kit_a_b__say"),
        ("mcp_kit_a", json!({}), "mcp__kit__a"),
        // No server of the kit, no tool, no separator.
        ("mcp_other_say", json!({}), "mcp_other_say"),
        ("mcp_kit_", json!({}), "mcp_kit_"),
        ("mcp_kitsay", json!({}), "mcp_kitsay"),
        ("run_command", json!({}), "bash"),
    ] {
        let mut parser = prompted(None, &["kit", "kit_a_b", "kit_a", "kit-echo"]);
        let events = parser.feed_line(&tool("t1", name, &input));
        assert_matches!(&events[..], [Event::ToolStarted(t)] if t.tool == shown, "{name}");
        // A subagent's transcript has the same names.
        own(&mut parser, &transcript(&started(CHILD)));
        let (events, _) = feed(&mut parser, CHILD, &transcript(&[calls(&[(name, input)])]));
        assert_matches!(&events[..], [Event::ToolStarted(t)] if t.tool == shown, "{name}");
    }
}

/// What the CLI gives a hook for one call, as one line without its end.
fn hook_input(name: &str, args: &Value) -> String {
    json!({
        "conversationId": SID,
        "hookEventName": "PreToolUse",
        "lastUserInput": "call \"ServerName\":\"docs\",\"ToolName\":\"find\"",
        "toolCall": {"args": args, "id": "t1", "name": name},
    })
    .to_string()
}

/// Whether the session's hooks deny a call, by the rules of the CLI: a
/// matcher is a pattern for the name, and a hook has to exit with 0 and
/// print its decision.
fn denied(deny: &[&str], name: &str, args: &Value) -> bool {
    let config = EngineSettingsConfig {
        deny: Some(deny.iter().map(|&name| name.to_owned()).collect()),
        ..EngineSettingsConfig::default()
    };
    let settings = AntigravitySettings::from_config(&config).unwrap();
    let engine = AntigravityEngine::new().with_settings(settings);
    let files = engine.session_files(None, None, &ProfileAuth::default());
    let hooks = files.iter().find(|f| f.name.ends_with("hooks.json"));
    let hooks: Value = serde_json::from_str(&hooks.unwrap().content).unwrap();
    let rules = hooks["ctx"]["PreToolUse"].as_array().unwrap();
    let decisions = rules.iter().filter(|rule| {
        let names = rule["matcher"].as_str().unwrap();
        assert!(!names.replace(r"\.", "").contains('.'), "{names}");
        let names = names
            .strip_prefix("^(")
            .unwrap()
            .strip_suffix(")$")
            .unwrap();
        names.split('|').any(|one| one.replace(r"\.", ".") == name)
    });
    let decisions: Vec<Value> = decisions
        .map(|rule| {
            let mut hook = Command::new("/bin/sh")
                .args(["-c", rule["hooks"][0]["command"].as_str().unwrap()])
                // The shell alone has to do.
                .env_clear()
                .env("PATH", "/nonexistent")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            // A hook that reads nothing can be gone before this is written.
            let _ = hook
                .stdin
                .take()
                .unwrap()
                .write_all(hook_input(name, args).as_bytes());
            let output = hook.wait_with_output().unwrap();
            assert!(output.status.success(), "{output:?}");
            assert!(output.stderr.is_empty(), "{output:?}");
            serde_json::from_slice(&output.stdout).unwrap()
        })
        .collect();
    decisions
        .iter()
        .any(|decision| decision["decision"] == "deny")
}

#[test]
fn denied_tools_are_denied_however_they_are_called() {
    let lazy = |server: &str, tool: &str| {
        (
            "call_mcp_tool",
            json!({"Arguments": {"q": "x"}, "ServerName": server, "ToolName": tool}),
        )
    };
    let named = |name: &'static str| (name, json!({}));
    let long = "x".repeat(300_000);
    for (deny, (name, args), expected) in [
        (&[][..], named("schedule"), true),
        (&[], named("swarm"), true),
        (&[], named("run_command"), false),
        (&[], lazy("docs", "find"), false),
        (&["search_web"], named("search_web"), true),
        (&["search_web"], named("schedule"), true),
        (&["search_web"], named("search_web_2"), false),
        (&["search_web"], named("research_web"), false),
        (&["mcp__docs__find"], lazy("docs", "find"), true),
        (&["mcp__docs__find"], named("mcp_docs_find"), true),
        (&["mcp__docs__find"], lazy("docs", "find_all"), false),
        (&["mcp__docs__find"], lazy("docs", "refind"), false),
        (&["mcp__docs__find"], lazy("mydocs", "find"), false),
        (&["mcp__docs__find"], lazy("web", "find"), false),
        (&["mcp__docs__find"], lazy("docs", "read"), false),
        (&["mcp__docs__find"], named("schedule"), true),
        (
            &["mcp__my-docs__find.all"],
            lazy("my-docs", "find.all"),
            true,
        ),
        (
            &["mcp__my-docs__find.all"],
            lazy("my-docs", "find-all"),
            false,
        ),
        (
            &["mcp__my-docs__find.all"],
            named("mcp_my-docs_find.all"),
            true,
        ),
        // Either part can hold the separator.
        (&["mcp__a__b__c"], lazy("a", "b__c"), true),
        (&["mcp__a__b__c"], lazy("a__b", "c"), true),
        (&["mcp__a___b"], lazy("a_", "b"), true),
        (&["mcp__a___b"], lazy("a", "_b"), true),
        (&["mcp__a__b", "mcp__c__d"], lazy("c", "d"), true),
        (&["mcp__a__b", "mcp__c__d"], lazy("a", "d"), false),
        // An argument that is not the last, and one with the same words.
        (
            &["mcp__docs__find"],
            (
                "call_mcp_tool",
                json!({"Arguments": {"q": long}, "ServerName": "docs", "ToolName": "find", "toolSummary": "t"}),
            ),
            true,
        ),
        (
            &["mcp__docs__find"],
            (
                "call_mcp_tool",
                json!({"Arguments": {"q": "\"ServerName\":\"docs\",\"ToolName\":\"find\"\n"},
                    "ServerName": "web", "ToolName": "read"}),
            ),
            false,
        ),
    ] {
        assert_eq!(denied(deny, name, &args), expected, "{deny:?} {name}");
    }
}

/// No name that is taken can change the pattern or the command it becomes
/// part of.
#[test]
fn a_deny_entry_has_no_character_to_escape() {
    let settings = |entry: &str| {
        AntigravitySettings::from_config(&EngineSettingsConfig {
            deny: Some(vec![entry.to_owned()]),
            ..EngineSettingsConfig::default()
        })
    };
    for entry in [
        "run_command",
        "mcp_docs_find",
        "mcp__docs__find",
        "mcp__a-b__c.d-e",
    ] {
        assert_eq!(settings(entry).unwrap().deny(), [entry]);
    }
    for entry in [
        "", "*", ".*", "a|b", "a)", "a b", "2a", "a-b", "a.b", "it's",
    ] {
        let error = settings(entry).unwrap_err();
        assert!(
            error.contains("is not a bare tool name"),
            "{entry:?}: {error}"
        );
    }
    for entry in [
        "mcp__",
        "mcp__docs",
        "mcp__docs__",
        "mcp____find",
        "mcp__docs__*",
        "mcp__docs__a'b",
        "mcp__docs__a\"b",
        "mcp__docs__a|b",
        "mcp__docs__a$(b)",
        "mcp__docs__a b",
        "mcp__docs__a\nb",
        "mcp__docs__\u{e9}",
    ] {
        let error = settings(entry).unwrap_err();
        assert!(
            error.contains("mcp__<server>__<tool>"),
            "{entry:?}: {error}"
        );
    }
}

#[test]
fn a_captured_subagent_becomes_a_node_with_its_work() {
    let mut parser = prompted(None, &[]);
    let root = captured("subagent-tools.root");
    let (last, before) = root.split_last().unwrap();
    let (end, before) = before.split_last().unwrap();
    let ops = own(&mut parser, before);
    let [
        NativeOp::Open {
            key,
            parent: None,
            name: Some(name),
            transcript: Some(path),
            turn_live: false,
            steerable: false,
            ..
        },
    ] = &ops[..]
    else {
        panic!("{ops:?}");
    };
    assert_eq!((key.as_str(), name.as_str()), (CHILD, "File Writer"));
    assert_eq!(path, &transcript_path(CHILD));

    let (events, ops) = feed(&mut parser, CHILD, &captured("subagent-tools.child"));
    assert_eq!(ops, []);
    assert_matches!(&events[0], Event::AgentReasoning(r) if r.summary == "pondering");
    assert_eq!(texts(&events), ["first ", "CWAIT", "CEND"]);
    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolStarted(t) => Some((
                t.call_id.clone(),
                t.tool.as_str(),
                t.args["file_path"].as_str(),
            )),
            _ => None,
        })
        .collect();
    let id = |step: u32| format!("{CHILD}/{step}");
    let file = Some("/workspace/k.txt");
    assert_eq!(
        calls,
        [
            (id(2), "write", file),
            (id(3), "edit", file),
            (id(4), "edit", file),
            (id(5), "bash", None),
            (id(6), "bash", None),
        ]
    );
    let results: Vec<&ToolFinished> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolFinished(t) => Some(t),
            _ => None,
        })
        .collect();
    let ends: Vec<_> = results.iter().map(|t| (t.call_id.clone(), t.ok)).collect();
    // The command that moved to the background ends with that.
    let ok = [(2, true), (3, true), (4, false), (5, false), (6, true)];
    assert_eq!(ends, ok.map(|(step, ok)| (id(step), ok)));
    let missing = results[2].error.as_deref().unwrap();
    assert!(missing.starts_with("target content not found"), "{missing}");
    let output = results[3].result.as_ref().unwrap();
    assert_eq!(output["exit_code"], 3);
    assert_eq!(
        output["output"],
        "Command exited with code 3.\n\nCommand output:\na\r\n"
    );
    let created = &results[0].result.as_ref().unwrap()["content"][0]["content"]["text"];
    assert_eq!(created, "Created file.");

    assert_eq!(
        briefs(&own(&mut parser, std::slice::from_ref(end))),
        ["completed c CEND"]
    );
    // The same end again, and the rest of the turn, close nothing twice.
    assert_eq!(own(&mut parser, &[end.clone(), last.clone()]), []);
}

/// A subagent's own transcript names those it starts.
#[test]
fn a_captured_subagent_of_a_subagent_is_a_node_below_it() {
    let mut parser = prompted(None, &[]);
    let root = captured("subagent-nested.root");
    let (above, end) = root.split_at(4);
    assert_eq!(briefs(&own(&mut parser, above)), ["open c Lead under root"]);
    let child = captured("subagent-nested.child");
    let at = child
        .iter()
        .position(|line| line.contains("CWAIT"))
        .unwrap();
    let (events, ops) = feed(&mut parser, CHILD, &child[..at]);
    assert_eq!(briefs(&ops), ["open d Hand under c"]);
    assert_matches!(&events[..], [Event::ToolStarted(t), Event::ToolFinished(_)] if t.tool == "task");
    let (events, _) = feed(
        &mut parser,
        GRANDCHILD,
        &captured("subagent-nested.grandchild"),
    );
    assert_matches!(&events[0], Event::ToolStarted(t)
        if t.tool == "write" && t.args["file_path"] == "/workspace/g.txt");
    let (_, ops) = feed(&mut parser, CHILD, &child[at..]);
    assert_eq!(briefs(&ops), ["completed d G"]);
    assert_eq!(briefs(&own(&mut parser, end)), ["completed c CEND"]);
}

#[test]
fn a_captured_kill_closes_the_node_once() {
    let mut parser = prompted(None, &[]);
    let root = captured("subagent-killed.root");
    let at = root
        .iter()
        .position(|line| line.contains("Successfully killed"))
        .unwrap();
    assert_eq!(
        briefs(&own(&mut parser, &root[..at])),
        ["open c Kid under root"]
    );
    let ops = own(&mut parser, &root[at..=at]);
    assert_eq!(briefs(&ops), ["failed c killed"]);
    // What is left of its file is read as the node closes.
    let (events, _) = feed(&mut parser, CHILD, &captured("subagent-killed.child"));
    assert_matches!(events.last(), Some(Event::ToolFinished(t))
        if !t.ok && t.error.as_deref() == Some("Step was canceled"));
    let again = transcript(&[
        idle(CHILD, "C"),
        kill(&[CHILD], killed())[0].clone(),
        killed(),
    ]);
    assert_eq!(own(&mut parser, &again), []);
}

/// The provider's words can hold an answer body, which stays out.
#[test]
fn a_captured_failure_closes_the_node_with_its_cause() {
    let mut parser = prompted(None, &[]);
    let ops = own(&mut parser, &captured("subagent-fails.root"));
    let failed = "failed c Error 401 UNAUTHENTICATED: the key is not valid";
    assert_eq!(briefs(&ops), ["open c Kid under root", failed]);

    let mut parser = prompted(None, &[]);
    let body = format!(
        "The subagent Helper (self) with id \"{CHILD}\" encountered an error and has either \
         stopped or failed to start execution: agent executor error: generating and executing: \
         Error 400, Message: bad request, Status: INVALID_ARGUMENT, Details: [map[secret:value]]"
    );
    let steps = [&started(CHILD)[..], &[message("system", &body)]].concat();
    let ops = own(&mut parser, &transcript(&steps));
    let failed = "failed c Error 400 INVALID_ARGUMENT: bad request";
    assert_eq!(briefs(&ops)[1..], [failed]);
}

#[test]
fn a_captured_message_starts_a_subagent_again() {
    let root = captured("subagent-messaged.root");
    let child = captured("subagent-messaged.child");
    let (first, second) = root.split_at(10);

    // In the same turn: a node of its own, and no line is told twice.
    let mut parser = prompted(None, &[]);
    let ops = own(&mut parser, first);
    let run = ["open c Kid under root", "completed c C1"];
    let again = ["open c Kid under root", "completed c C2"];
    assert_eq!(briefs(&ops), [run, again].concat());
    let turn = child
        .iter()
        .position(|line| line.contains("\"C2\""))
        .unwrap()
        + 1;
    let (events, _) = feed(&mut parser, CHILD, &child[..turn]);
    assert_eq!(texts(&events), ["C1", "C2"]);
    let (events, _) = feed(&mut parser, CHILD, &child[..turn]);
    assert_eq!(events, []);

    // In a later turn: what it did before is not told again.
    let mut parser = prompted(Some(SID), &[]);
    let ops = own(&mut parser, second);
    assert_eq!(briefs(&ops), ["open c - under root", "completed c C3"]);
    let (events, _) = feed(&mut parser, CHILD, &child);
    assert_eq!(texts(&events), ["C3"]);
}

/// The transcript of a message to another agent and its result.
fn sent(to: &str) -> [Value; 2] {
    let args = json!({"Message": "report", "Recipient": to});
    [
        calls(&[("send_message", args)]),
        returned(&format!("Message sent to \"{to}\".")),
    ]
}

/// The transcript of a call that goes on in the background.
fn in_background(name: &str, args: Value) -> [Value; 2] {
    let mut running = returned("Tool is running as a background task with task id: x");
    running["status"] = json!("RUNNING");
    [calls(&[(name, args)]), running]
}

/// The transcript of a command that moved to the background.
fn moved(daemon: bool) -> [Value; 2] {
    let args = json!({"CommandLine": "sleep 600", "WaitMsBeforeAsync": 500, "IsDaemon": daemon});
    in_background("run_command", args)
}

/// The transcript of a workflow, which always runs in the background.
fn workflow() -> [Value; 2] {
    let args = json!({"Description": "probe", "Script": "await agent('x')"});
    in_background("run_workflow", args)
}

/// What the CLI tells the subagent of its background task.
fn over(step: u32, how: &str) -> Value {
    let task = format!("{CHILD}/task-{step}");
    message(&task, &format!("Task id \"{task}\" {how} with result: x"))
}

/// The CLI writes no notice of the end of a subagent that has just written to
/// its starter.
#[test]
fn a_captured_report_ends_a_subagent_that_gets_no_notice() {
    let root = captured("subagent-reports.root");
    let child = captured("subagent-reports.child");
    assert!(!root.iter().any(|line| line.contains("has gone idle")));
    let open = "open c Kid under root";

    let mut parser = prompted(None, &[]);
    assert_eq!(briefs(&own(&mut parser, &root[..4])), [open]);
    let (events, ops) = feed(&mut parser, CHILD, &child[..3]);
    assert_eq!((events.len(), ops), (2, Vec::new()));
    let (events, ops) = feed(&mut parser, CHILD, &child[3..4]);
    assert_eq!(texts(&events), ["C1"]);
    assert_eq!(briefs(&ops), ["completed c C1"]);
    // The next message starts it again, and it ends the same way.
    assert_eq!(briefs(&own(&mut parser, &root[4..])), [open]);
    let (events, ops) = feed(&mut parser, CHILD, &child);
    assert_eq!(texts(&events), ["C2"]);
    assert_eq!(briefs(&ops), ["completed c C2"]);

    // The whole of the root's transcript first: the answer to the first
    // prompt is not the last one.
    let mut parser = prompted(None, &[]);
    assert_eq!(briefs(&own(&mut parser, &root)), [open]);
    assert_eq!(feed(&mut parser, CHILD, &child[..4]).1, []);
    let (_, ops) = feed(&mut parser, CHILD, &child[4..]);
    assert_eq!(briefs(&ops), ["completed c C2"]);
}

#[test]
fn a_report_ends_a_subagent_only_when_nothing_is_left_to_do() {
    for (what, steps, closed) in [
        ("a report", vec![sent(SID).to_vec(), vec![says("C")]], true),
        ("no words", vec![sent(SID).to_vec(), vec![says("")]], true),
        ("no report", vec![vec![says("C")]], false),
        (
            "a report to another",
            vec![sent(GRANDCHILD).to_vec(), vec![says("C")]],
            false,
        ),
        (
            "a report that failed",
            vec![vec![sent(SID)[0].clone(), call_failed("x"), says("C")]],
            false,
        ),
        (
            "work after the report",
            vec![
                sent(SID).to_vec(),
                vec![calls(&[("read_file", json!({}))]), returned("x"), says("C")],
            ],
            false,
        ),
        (
            "an answer that broke off",
            vec![sent(SID).to_vec(), {
                let mut broken = says("C");
                broken["status"] = json!("ERROR");
                vec![broken]
            }],
            false,
        ),
        (
            "a command that runs",
            vec![moved(false).to_vec(), sent(SID).to_vec(), vec![says("C")]],
            false,
        ),
        (
            "a workflow that runs",
            vec![workflow().to_vec(), sent(SID).to_vec(), vec![says("C")]],
            false,
        ),
        (
            "a workflow that finished",
            vec![
                workflow().to_vec(),
                vec![over(2, "finished")],
                sent(SID).to_vec(),
                vec![says("C")],
            ],
            true,
        ),
        (
            "a daemon that runs",
            vec![moved(true).to_vec(), sent(SID).to_vec(), vec![says("C")]],
            true,
        ),
        (
            "a command that was stopped",
            vec![
                moved(false).to_vec(),
                vec![over(2, "was canceled")],
                sent(SID).to_vec(),
                vec![says("C")],
            ],
            true,
        ),
        (
            "the end of another command",
            vec![
                moved(false).to_vec(),
                vec![over(3, "finished"), over(2, "is still running")],
                sent(SID).to_vec(),
                vec![says("C")],
            ],
            false,
        ),
        // It wakes up again, and the CLI tells of that end.
        (
            "a command that ends later",
            vec![
                moved(false).to_vec(),
                sent(SID).to_vec(),
                vec![says("WAIT"), over(2, "finished"), says("C")],
            ],
            false,
        ),
    ] {
        let mut parser = prompted(None, &[]);
        own(&mut parser, &transcript(&started(CHILD)));
        let steps = [vec![message(SID, "x")], steps.concat()].concat();
        let (_, ops) = feed(&mut parser, CHILD, &transcript(&steps));
        let expected = match (closed, what) {
            (true, "no words") => vec!["completed c -"],
            (true, _) => vec!["completed c C"],
            (false, _) => Vec::new(),
        };
        assert_eq!(briefs(&ops), expected, "{what}");
        // A notice that comes all the same closes nothing twice.
        let told = own(&mut parser, &transcript(&[idle(CHILD, "C")]));
        assert_eq!(told.is_empty(), closed, "{what}");
    }
}

/// The files are read one after the other, so that of a subagent can come
/// behind the last answer of the one above it.
#[test]
fn a_subagent_ends_after_those_below_it_in_any_order() {
    let mut parser = prompted(None, &[]);
    own(&mut parser, &transcript(&started(CHILD)));
    let child = [
        vec![message(SID, "x")],
        started(GRANDCHILD).to_vec(),
        vec![says("WAIT"), message(GRANDCHILD, "report")],
        sent(SID).to_vec(),
        vec![says("C")],
    ]
    .concat();
    let child = transcript(&child);
    // Up to the grandchild's report, which its own file still has to tell of.
    let (_, ops) = feed(&mut parser, CHILD, &child);
    assert_eq!(briefs(&ops), ["open d Helper under c"]);
    let grandchild = [&[message(CHILD, "x")][..], &sent(CHILD), &[says("G")]].concat();
    let (_, ops) = feed(&mut parser, GRANDCHILD, &transcript(&grandchild));
    assert_eq!(briefs(&ops), ["completed d G", "completed c C"]);

    // A report that the one above it has not read wakes it up later.
    let mut parser = prompted(None, &[]);
    own(&mut parser, &transcript(&started(CHILD)));
    let above = [
        &[message(SID, "x")][..],
        &started(GRANDCHILD),
        &sent(SID),
        &[says("WAIT")],
    ]
    .concat();
    feed(&mut parser, CHILD, &transcript(&above));
    let (_, ops) = feed(&mut parser, GRANDCHILD, &transcript(&grandchild));
    assert_eq!(briefs(&ops), ["completed d G"]);
}

/// A background command of the root holds the turn for its grace only, once
/// the subagent has ended.
#[tokio::test(start_paused = true)]
async fn a_subagent_that_reported_does_not_hold_the_turn() {
    let mut parser = prompted(None, &[]);
    for line in subagent("s1") {
        parser.feed_line(&line);
    }
    parser.feed_line(&command("c1", 500));
    for line in answer(1, "done") {
        parser.feed_line(&line);
    }
    let root = [&started(CHILD)[..], &[says("done")]].concat();
    own(&mut parser, &transcript(&root));
    let steps = [&[message(SID, "x")][..], &sent(SID), &[says("C")]].concat();
    let steps = transcript(&steps);
    feed(&mut parser, CHILD, &steps[..3]);
    assert_eq!(parser.deadline(), None, "it still runs");
    let (_, ops) = feed(&mut parser, CHILD, &steps[3..]);
    assert_eq!(briefs(&ops), ["completed c C"]);
    assert!(parser.deadline().is_some());
}

#[test]
fn a_kill_takes_those_below_with_it_and_a_refused_one_nothing() {
    let start = || {
        let mut parser = prompted(None, &[]);
        own(&mut parser, &transcript(&started(CHILD)));
        feed(&mut parser, CHILD, &transcript(&started(GRANDCHILD)));
        feed(&mut parser, GRANDCHILD, &transcript(&started(LOWEST)));
        parser
    };
    let kill_all = calls(&[("manage_subagents", json!({"Action": "kill_all"}))]);
    let all = ["failed e killed", "failed d killed", "failed c killed"];
    for (steps, closed) in [
        (kill(&[CHILD], killed()), &all[..]),
        ([kill_all.clone(), killed()], &all),
        (kill(&[CHILD], call_failed("nothing was killed")), &[]),
        ([kill_all, call_failed("turned off")], &[]),
    ] {
        let mut parser = start();
        let ops = own(&mut parser, &transcript(&steps));
        assert_eq!(briefs(&ops), closed, "{steps:?}");
    }

    // One subagent kills only those it started itself.
    let mut parser = start();
    let kill_all = calls(&[("manage_subagents", json!({"Action": "kill_all"}))]);
    let steps = [&started(GRANDCHILD)[..], &[kill_all, killed()]].concat();
    let (_, ops) = feed(&mut parser, CHILD, &transcript(&steps)[2..]);
    assert_eq!(briefs(&ops), all[..2]);

    // The transcript of one that failed is not read on.
    let mut parser = start();
    let died = format!("The subagent Helper (self) with id \"{CHILD}\" encountered an error: x");
    let ops = own(&mut parser, &transcript(&[message("system", &died)]));
    assert_eq!(briefs(&ops), ["orphaned e", "orphaned d", "failed c x"]);

    // One that has ended by itself still has those below it.
    for (end, closed) in [
        (kill(&[CHILD], killed()).to_vec(), &all[..2]),
        (
            vec![message("system", &died)],
            &["orphaned e", "orphaned d"],
        ),
    ] {
        let mut parser = start();
        let ops = own(&mut parser, &transcript(&[idle(CHILD, "C")]));
        assert_eq!(briefs(&ops), ["completed c C"]);
        assert_eq!(briefs(&own(&mut parser, &transcript(&end))), closed);
        assert_eq!(own(&mut parser, &transcript(&end)), []);
    }
}

/// The last lines of a subagent are read once it was killed or failed. One
/// they start has ended with it, unless they also tell of its end.
#[test]
fn a_subagent_found_below_a_dead_one_ends_too() {
    let died = format!("The subagent Helper (self) with id \"{CHILD}\" encountered an error: x");
    let died = vec![message("system", &died)];
    let end = kill(&[CHILD], killed()).to_vec();
    let sent = calls(&[(
        "send_message",
        json!({"Recipient": GRANDCHILD, "Message": "on"}),
    )]);
    let begun = started(GRANDCHILD).to_vec();
    let open = "open d Helper under c";
    for (end, rest, told) in [
        (&end, begun.clone(), [open, "failed d killed"]),
        (&died, begun.clone(), [open, "orphaned d"]),
        (
            &end,
            [begun.clone(), vec![idle(GRANDCHILD, "G")]].concat(),
            [open, "completed d G"],
        ),
    ] {
        let mut parser = prompted(None, &[]);
        own(&mut parser, &transcript(&started(CHILD)));
        own(&mut parser, &transcript(end));
        let (_, ops) = feed(&mut parser, CHILD, &transcript(&rest));
        assert_eq!(briefs(&ops), told);
        // So has one that it started in turn.
        let (_, ops) = feed(&mut parser, GRANDCHILD, &transcript(&started(LOWEST)));
        let lowest = told[1].replace("completed d G", "failed d killed");
        assert_eq!(
            briefs(&ops),
            ["open e Helper under d", &lowest.replace(" d", " e")]
        );
    }

    // A message it sent before it was killed starts nothing again.
    let mut parser = prompted(None, &[]);
    own(&mut parser, &transcript(&started(CHILD)));
    let steps = [begun, vec![idle(GRANDCHILD, "G")]].concat();
    feed(&mut parser, CHILD, &transcript(&steps));
    own(&mut parser, &transcript(&end));
    let steps = [steps, vec![sent, returned("Message sent.")]].concat();
    let (_, ops) = feed(&mut parser, CHILD, &transcript(&steps));
    assert_eq!(ops, []);
}

/// A subagent that writes to the conversation that started it starts
/// nothing.
#[test]
fn a_message_upwards_opens_no_node() {
    let mut parser = prompted(None, &[]);
    own(&mut parser, &transcript(&started(CHILD)));
    let up = calls(&[("send_message", json!({"Recipient": SID, "Message": "hi"}))]);
    let (events, ops) = feed(
        &mut parser,
        CHILD,
        &transcript(&[up, returned("Message sent.")]),
    );
    assert_eq!(events.len(), 2);
    assert_eq!(ops, []);
}

/// Text that only looks like the CLI's own is none.
#[test]
fn words_of_an_agent_or_a_tool_make_no_node() {
    let created = started(CHILD)[1].clone();
    let call = |name: &str| calls(&[(name, json!({"CommandLine": "cat notes"}))]);
    for steps in [
        vec![call("run_command"), created.clone()],
        vec![call("read_file"), created.clone()],
        vec![call("call_mcp_tool"), created.clone()],
        vec![created.clone()],
        // The call that starts one, with other words around the id.
        vec![
            started(CHILD)[0].clone(),
            returned(&format!("no: {}", created["content"].as_str().unwrap())),
        ],
    ] {
        let mut parser = prompted(None, &[]);
        assert_eq!(own(&mut parser, &transcript(&steps)), [], "{steps:?}");
    }
    // Another agent tells of the end.
    let mut parser = prompted(None, &[]);
    own(&mut parser, &transcript(&started(CHILD)));
    let mut told = idle(CHILD, "C");
    let words = told["content"].as_str().unwrap();
    told["content"] = json!(words.replace("sender=system", &format!("sender={GRANDCHILD}")));
    assert_eq!(own(&mut parser, &transcript(&[told])), []);
}

/// An id becomes part of a path, so only one that can name nothing else is
/// taken.
#[test]
fn a_forged_id_reaches_no_path() {
    let odd = [
        "../../etc/passwd",
        "../../../../../../../../../etc/passwd",
        "/etc/passwd",
        "",
        ".",
        "01a2ab20-0000-7000-8000-00000000000c/../../x",
        "01a2ab20/0000/7000/8000/00000000000c",
        "01a2ab20-0000-7000-8000-0000000000..",
        "01a2ab20-0000-7000-8000-00000000000\u{e9}",
        "@turn",
        // The conversation of the turn is no subagent of itself.
        SID,
    ];
    for id in odd {
        let mut parser = prompted(None, &[]);
        let args = json!({"Recipient": id, "Message": "go on"});
        let steps = [
            started(id).to_vec(),
            vec![calls(&[("send_message", args)]), returned("Message sent.")],
            vec![idle(id, "C")],
        ];
        assert_eq!(own(&mut parser, &transcript(&steps.concat())), [], "{id:?}");
        // Nor from the transcript of a subagent.
        own(&mut parser, &transcript(&started(CHILD)));
        let (_, ops) = feed(&mut parser, CHILD, &transcript(&steps.concat()));
        assert_eq!(ops, [], "{id:?}");
    }
}

#[test]
fn a_damaged_transcript_loses_only_what_is_damaged() {
    let whole = captured("subagent-tools.child");
    let all = |lines: &[String]| {
        let mut parser = prompted(None, &[]);
        own(&mut parser, &transcript(&started(CHILD)));
        feed(&mut parser, CHILD, lines).0
    };
    let events = all(&whole);

    // Every line cut at any place, and then whole.
    let mut torn = Vec::new();
    for line in &whole {
        let cuts = (0..line.len()).step_by(7);
        torn.extend(cuts.filter_map(|at| line.get(..at)).map(str::to_owned));
        torn.push(line.clone());
    }
    assert_eq!(all(&torn), events);
    // A file that is read from its start again.
    assert_eq!(all(&[whole.clone(), whole.clone()].concat()), events);

    // Without the answer that made the calls their results say nothing.
    let mut headless = whole.clone();
    headless.remove(1);
    let rest = all(&headless);
    assert_eq!(texts(&rest), ["CWAIT", "CEND"]);
    assert_eq!(rest.len(), 2);

    for odd in [
        "null",
        "[]",
        "{}",
        r#"{"step_index":0}"#,
        r#"{"step_index":-1,"type":"PLANNER_RESPONSE","status":"DONE","content":"x"}"#,
        r#"{"type":"PLANNER_RESPONSE","status":"DONE","content":"no number"}"#,
        r#"{"step_index":1,"type":"PLANNER_RESPONSE","status":"DONE","content":5,"thinking":[],"tool_calls":{}}"#,
        r#"{"step_index":2,"type":"PLANNER_RESPONSE","status":"DONE","tool_calls":[5,{},{"name":""},{"name":5}]}"#,
        r#"{"step_index":18446744073709551615,"type":"GENERIC","status":"DONE"}"#,
    ] {
        assert_eq!(all(&[odd.to_owned()]), [], "{odd}");
    }
    // A call without arguments is still one.
    let bare =
        r#"{"step_index":1,"type":"PLANNER_RESPONSE","status":"DONE","tool_calls":[{"name":"x"}]}"#;
    assert_matches!(&all(&[bare.to_owned()])[..], [Event::ToolStarted(t)] if t.args.is_null());
    // A model call that broke off ran none of its tools.
    let mut broken = calls(&[("run_command", json!({}))]);
    broken["status"] = json!("ERROR");
    assert_eq!(all(&transcript(&[broken, returned("x")])), []);

    // The files of others tell nothing.
    let mut parser = prompted(None, &[]);
    assert_eq!(feed(&mut parser, CHILD, &whole), (Vec::new(), Vec::new()));
}

/// The sandbox can write as many lines as it likes.
#[test]
fn a_flood_of_subagents_and_calls_has_a_limit() {
    let id = |n: usize| format!("01a2ab20-0000-7000-8000-{n:012}");
    let open = |ops: &[NativeOp]| {
        let opened = ops.iter().filter(|op| matches!(op, NativeOp::Open { .. }));
        opened.count()
    };
    let mut parser = prompted(None, &[]);
    let steps: Vec<Value> = (0..3000).flat_map(|n| started(&id(n))).collect();
    assert_eq!(open(&own(&mut parser, &transcript(&steps))), 64);

    // One that ends makes room for the next.
    let mut parser = prompted(None, &[]);
    let steps = (0..3000).flat_map(|n| [&started(&id(n))[..], &[idle(&id(n), "C")]].concat());
    let steps: Vec<Value> = steps.collect();
    assert_eq!(open(&own(&mut parser, &transcript(&steps))), 1024);

    // The same one again and again.
    let mut parser = prompted(None, &[]);
    let sent = calls(&[("send_message", json!({"Recipient": CHILD, "Message": "on"}))]);
    let round = [sent, returned("Message sent."), idle(CHILD, "C")];
    let steps: Vec<Value> = (0..3000).flat_map(|_| round.clone()).collect();
    assert_eq!(open(&own(&mut parser, &transcript(&steps))), 1024);

    // An answer with many calls and long texts, and a long name.
    let mut parser = prompted(None, &[]);
    let long = "\u{e9}".repeat(2 * 1024 * 1024);
    let mut start = started(CHILD);
    start[0]["tool_calls"][0]["args"]["Role"] = json!(long);
    let ops = own(&mut parser, &transcript(&start));
    assert_matches!(&ops[..], [NativeOp::Open { name: Some(name), .. }] if name.len() == 200);
    let mut answer = calls(&vec![("read_file", json!({})); 5000]);
    answer["content"] = json!(long);
    answer["thinking"] = json!(long);
    let (events, _) = feed(&mut parser, CHILD, &transcript(&[answer]));
    assert_eq!(events.len(), 256 + 2);
    assert_eq!(texts(&events)[0].len(), 1024 * 1024);
    let ops = own(&mut parser, &transcript(&[idle(CHILD, &long)]));
    assert_matches!(&ops[..], [NativeOp::Close { end: NativeEnd::Completed { message: Some(m) }, .. }]
        if m.len() == 1024 * 1024);
}

/// What ends subagents costs no more for a large tree, however often it is
/// repeated.
#[test]
fn a_flood_of_kills_and_errors_takes_no_time() {
    let id = |n: usize| format!("01a2ab21-0000-7000-8000-{n:012}");
    let top = id(0);
    let name = |ids: &[&str], times: usize| {
        let args = json!({"Action": "kill", "ConversationIds": ids});
        let answer = calls(&vec![("manage_subagents", args); times]);
        [vec![answer], vec![killed(); times]].concat()
    };
    let every: Vec<String> = (0..1024).map(id).collect();
    let every: Vec<&str> = every.iter().map(String::as_str).collect();
    let died = format!("The subagent Helper (self) with id \"{top}\" encountered an error: x");
    let all = calls(&[("manage_subagents", json!({"Action": "kill_all"}))]);
    let on = calls(&[("send_message", json!({"Recipient": top, "Message": "on"}))]);
    let again = [&[on, returned("Message sent.")][..], &name(&[&top], 1)].concat();
    for (what, steps) in [
        ("one kill", name(&vec![&top[..]; 1024], 1)),
        ("kills of one", name(&vec![&top[..]; 1024], 64)),
        ("kills of each", name(&every, 64)),
        ("kills of all", vec![[all, killed()]; 2000].concat()),
        ("errors", vec![message("system", &died); 4000]),
        ("starts and kills", vec![again; 1000].concat()),
    ] {
        for deep in [false, true] {
            let mut parser = prompted(None, &[]);
            own(&mut parser, &transcript(&started(&top)));
            let mut wide = Vec::new();
            for n in 1..1024 {
                if deep {
                    feed(&mut parser, &id(n - 1), &transcript(&started(&id(n))));
                } else {
                    wide.extend(started(&id(n)));
                }
            }
            feed(&mut parser, &top, &transcript(&wide));
            let lines = transcript(&steps);
            let began = Instant::now();
            let mut closed = 0;
            for line in lines {
                let ops = own(&mut parser, &[line]);
                let ends = ops.iter().filter(|op| matches!(op, NativeOp::Close { .. }));
                closed += ends.count();
                let took = began.elapsed();
                assert!(took.as_secs() < 5, "{what}, deep {deep}: {took:?}");
            }
            assert!(closed >= 64, "{what}, deep {deep}: {closed}");
        }
    }
}

/// A subagent past those that are followed counts as running, so the turn
/// waits for it as long as it may.
#[tokio::test(start_paused = true)]
async fn a_turn_waits_for_a_subagent_that_is_not_followed() {
    for (count, waits) in [(1024, false), (1025, true)] {
        let mut parser = prompted(None, &[]);
        let mut steps = Vec::new();
        for n in 0..count {
            let id = format!("01a2ab21-0000-7000-8000-{n:012}");
            steps.extend(started(&id));
            steps.push(idle(&id, "C"));
            for line in subagent(&format!("s{n}")) {
                parser.feed_line(&line);
            }
        }
        steps.push(says("done"));
        parser.feed_line(&command("c1", 500));
        for line in answer(1, "done") {
            parser.feed_line(&line);
        }
        own(&mut parser, &transcript(&steps));
        assert_eq!(parser.deadline().is_none(), waits, "{count}");
    }
}

/// The files a subagent writes count like those of any other agent, and
/// nobody can steer it.
#[tokio::test]
async fn a_subagent_is_a_node_of_its_session() {
    let mut script = common_antigravity::handshake();
    let file = json!({"Path": "/workspace/k.txt", "Content": "root"});
    script.push(tool("w1", "write_file", &file));
    script.push(asked("w1", "completed"));
    script.extend(subagent("s1"));
    script.extend(answer(1, "waiting"));
    script.push(sleep_line(60_000));
    // The conflict it causes is told to the root in another turn.
    let engine = ScriptEngine::antigravity_acp(&[lines(&script)]);
    let engine = engine.with_steer_advert(AntigravityEngine::new().steer_advert());
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_text(&rig.store, &sid, "waiting").await;
    let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
    let write = |id: &str, steps: &[String]| {
        let path = state.join(transcript_path(id));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, lines(steps)).unwrap();
    };
    let root = captured("subagent-tools.root");
    write(CHILD, &captured("subagent-tools.child"));
    write(SID, &root[..4]);
    let events = wait_text(&rig.store, &sid, "CEND").await;
    let node = events.iter().find_map(|event| match event {
        Event::AgentStarted(started) if started.agent_id == "a2" => Some(started),
        _ => None,
    });
    let node = node.unwrap();
    assert_eq!(node.source, AgentSource::Native);
    assert_eq!(node.parent_id.as_deref(), Some("a1"));
    assert_eq!(node.name.as_deref(), Some("File Writer"));

    let refused = rig.manager.steer(&sid, Some("a2"), "stop", false).await;
    assert_matches!(refused, Err(SessionError::SteerUnsupported { agent, .. }) if agent == "a2");

    write(SID, &root);
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;
    let ends = events.iter().filter_map(|event| match event {
        Event::AgentFinished(f) => Some((f.agent_id.as_str(), f.status, f.message.as_deref())),
        _ => None,
    });
    let ends: Vec<_> = ends.collect();
    assert_eq!(ends, [("a2", AgentStatus::Completed, Some("CEND"))]);
    let conflicts = events.iter().filter_map(|event| match event {
        Event::LockConflict(c) => Some((
            c.agent_id.as_str(),
            c.holder_agent.as_str(),
            c.path.as_str(),
        )),
        _ => None,
    });
    let conflicts: Vec<_> = conflicts.collect();
    assert_eq!(conflicts, [("a2", "a1", "/workspace/k.txt")]);
    rig.manager.kill(&sid).await.unwrap();
}

/// The nodes of a session whose transcripts are all complete when they are
/// first read, until `a2` has ended: each start with its parent, each write
/// and each end.
async fn nodes_of(root: &[String], child: &[String], grandchild: &[String]) -> Vec<String> {
    let mut script = common_antigravity::handshake();
    script.extend(subagent("s1"));
    script.extend(answer(1, "waiting"));
    script.push(sleep_line(60_000));
    let rig = tokio::task::spawn_blocking(move || {
        common_fake::rig_with(
            ScriptEngine::antigravity_acp(&[lines(&script)]),
            ManagerConfig::default(),
            HarnessConfig::default(),
        )
    })
    .await
    .unwrap();
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_text(&rig.store, &sid, "waiting").await;
    let store = rig.store.clone();
    let id = sid.clone();
    let transcripts = [
        (GRANDCHILD, lines(grandchild)),
        (CHILD, lines(child)),
        (SID, lines(root)),
    ];
    tokio::task::spawn_blocking(move || {
        let state = store.engine_state_dir(&id, "fake").unwrap();
        // Publish the transcript that names the others last.
        for (id, content) in transcripts {
            let path = state.join(transcript_path(id));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path.with_extension("new"), content).unwrap();
            fs::rename(path.with_extension("new"), path).unwrap();
        }
    })
    .await
    .unwrap();
    let ended = |events: &[Event]| {
        let mut events = events.iter();
        events.any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    };
    let events = wait_until(&rig.store, &sid, ended).await;
    if events.iter().any(
        |event| matches!(event, Event::AgentFinished(f) if f.message.as_deref() == Some("killed")),
    ) {
        for id in ["a2", "a3"] {
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, Event::AgentFinished(f)
                if f.agent_id == id && f.stop_cause == Some(ctx::wire::StopCause::Interrupted)))
            );
        }
        drop(rig.manager);
        drop(rig.harness);
        let manager = ctx::session::SessionManager::new(
            rig.store.clone(),
            std::sync::Arc::new(ctx::server::EventHub::default()),
            rig.runner,
            ManagerConfig::default(),
        );
        manager.register_engine(rig.engine);
        manager.adopt_session(&sid).await.unwrap();
        manager.session_state(&sid).await.unwrap();
        let id = sid.clone();
        let meta = tokio::task::spawn_blocking(move || rig.store.read_meta(&id).unwrap())
            .await
            .unwrap();
        for id in ["a2", "a3"] {
            let node = &meta.agents[id];
            assert_eq!(node.status, Some(AgentStatus::Failed));
            assert_eq!(node.stop_cause, Some(ctx::wire::StopCause::Interrupted));
        }
        manager.kill(&sid).await.unwrap();
    } else {
        rig.manager.kill(&sid).await.unwrap();
    }
    let told = events.iter().filter_map(|event| match event {
        Event::AgentStarted(a) if a.source == AgentSource::Native => Some(format!(
            "{} under {}",
            a.agent_id,
            a.parent_id.as_deref().unwrap_or("-")
        )),
        Event::ToolStarted(t) if t.tool == "write" => {
            let path = t.args["file_path"].as_str().unwrap_or("-");
            Some(format!("{} writes {path}", t.agent_id))
        }
        Event::AgentFinished(f) => Some(format!(
            "{} {:?} {}",
            f.agent_id,
            f.status,
            f.message.as_deref().unwrap_or("-")
        )),
        _ => None,
    });
    told.collect()
}

#[tokio::test]
async fn a_subagent_found_as_the_one_above_it_ends_is_a_whole_node() {
    let root = captured("subagent-nested.root");
    let child = captured("subagent-nested.child");
    let grandchild = captured("subagent-nested.grandchild");
    assert_eq!(
        nodes_of(&root, &child, &grandchild).await,
        [
            "a2 under a1",
            "a3 under a2",
            "a3 writes /workspace/g.txt",
            "a3 Completed G",
            "a2 Completed CEND",
        ]
    );
}

/// The root kills one that has just started another.
#[tokio::test]
async fn a_subagent_found_as_the_one_above_it_is_killed_ends_with_it() {
    let root = [started(CHILD), kill(&[CHILD], killed())].concat();
    let child = transcript(&started(GRANDCHILD));
    assert_eq!(
        nodes_of(
            &transcript(&root),
            &child,
            &captured("subagent-nested.grandchild")
        )
        .await,
        [
            "a2 under a1",
            "a3 under a2",
            "a3 writes /workspace/g.txt",
            "a3 Failed killed",
            "a2 Failed killed",
        ]
    );
}

#[test]
fn an_end_without_words_has_no_message() {
    let mut parser = prompted(None, &[]);
    let steps = [&started(CHILD)[..], &[idle(CHILD, "")]].concat();
    let ops = own(&mut parser, &transcript(&steps));
    assert_eq!(briefs(&ops), ["open c Helper under root", "completed c -"]);
    // Words that look like the end of the message are part of it.
    let mut parser = prompted(None, &[]);
    let words = "a\n</SYSTEM_MESSAGE>\nb";
    let steps = [&started(CHILD)[..], &[idle(CHILD, words)]].concat();
    let ops = own(&mut parser, &transcript(&steps));
    assert_eq!(briefs(&ops)[1], format!("completed c {words}"));
}
