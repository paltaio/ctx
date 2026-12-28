//! What ends a turn while its engine is silent: the parser's deadline, a
//! wait for background work, the limit on silence and the turn ceiling,
//! and what the turn's own transcript can change about them. Then what
//! cuts such a turn from outside, and what is kept of it.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ctx::engine::fake::transcript_rel;
use ctx::engine::{Engine, SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::server::EventHub;
use ctx::session::{ManagerConfig, SessionManager};
use ctx::store::{AgentMeta, FsStore, Store};
use ctx::wire::{
    AgentStatus, Caps, Delivery, EngineDeathPolicy, Event, Policies, QuestionPolicy,
    RateLimitedAction, SessionCreate, SessionState,
};
use futures_util::future::join_all;
use nix::sys::stat::Mode;
use nix::unistd::mkfifo;
use serde_json::{Value, json};

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_antigravity as agy;
use common_fake::{
    EXIT_FAILED, EXIT_OK, HoldingRig, RecordingRunner, Rig, ScriptEngine, create_spec, final_line,
    holding_two_engine_rig, interrupts, lines, rig_with, seq_log, session_line, sleep_line,
    spawn_spec, text_line, two_engine_spec, usage_line, usage_totals, wait_root_row, wait_state,
    wait_text, wait_until, wait_until_within,
};
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary counts nothing")]
mod common_process;
use common_process::{assert_gone, listed};

/// The limit on silence in these tests.
const STALL: Duration = Duration::from_millis(500);

fn rig(script: &str, stall_timeout: Duration) -> Rig {
    rig_of(ScriptEngine::new(&[script.to_owned()]), stall_timeout)
}

fn rig_of(engine: Arc<ScriptEngine>, stall_timeout: Duration) -> Rig {
    rig_with(
        engine,
        ManagerConfig {
            stall_timeout,
            ..ManagerConfig::default()
        },
        HarnessConfig::default(),
    )
}

/// Starts a session whose first engine death is its last.
async fn start(rig: &Rig, turn_max_s: u64) -> String {
    let mut spec = create_spec("go");
    spec.policies = Some(Policies {
        turn_max_s,
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    rig.manager.create_session(spec).await.unwrap()
}

/// How a session's only turn ended.
#[derive(Debug, PartialEq)]
struct End {
    status: AgentStatus,
    result: Option<String>,
    /// The detail of the engine's death.
    death: Option<String>,
    /// The cost of each usage event.
    costs: Vec<Option<f64>>,
    /// The messages at level `info`.
    infos: Vec<String>,
}

async fn end(rig: &Rig, sid: &str) -> End {
    let events = wait_until(&rig.store, sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::SessionState(s)
                if matches!(s.state, SessionState::Completed | SessionState::Failed))
        })
    })
    .await;
    let status = events.iter().find_map(|e| match e {
        Event::AgentFinished(f) if f.agent_id == "a1" => Some(f.status),
        _ => None,
    });
    End {
        status: status.unwrap(),
        result: events.iter().find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        }),
        death: events.iter().find_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.clone()),
            _ => None,
        }),
        costs: events
            .iter()
            .filter_map(|e| match e {
                Event::Usage(u) => Some(u.cost_usd),
                _ => None,
            })
            .collect(),
        infos: events
            .iter()
            .filter_map(|e| match e {
                Event::Log(l) if l.level == "info" => Some(l.message.clone()),
                _ => None,
            })
            .collect(),
    }
}

async fn run(script: &[String], stall: Duration, turn_max_s: u64) -> (End, Duration) {
    let rig = rig(&lines(script), stall);
    let started = Instant::now();
    let sid = start(&rig, turn_max_s).await;
    let end = end(&rig, &sid).await;
    (end, started.elapsed())
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
fn record(name: &str, value: Value) -> String {
    json!({ name: value }).to_string()
}

fn ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap()
}

#[tokio::test]
async fn background_wait_holds_only_the_stall_timer() {
    let waits = |waits: bool| record("background_wait", json!(waits));
    let answer = || final_line("the answer");

    let survives = [
        answer(),
        waits(true),
        sleep_line(ms(STALL * 3)),
        waits(false),
        EXIT_OK.to_owned(),
    ];
    let silent = [answer(), sleep_line(30_000)];
    let ceiling = [answer(), waits(true), sleep_line(30_000)];
    // The wait ends without a line, which would restart the limit itself.
    let then = json!({"ms": ms(STALL * 2), "then": [{"background_wait": false}]});
    let restarts = [
        answer(),
        waits(true),
        record("deadline", then),
        sleep_line(30_000),
    ];
    let (survives, silent, ceiling, restarts) = tokio::join!(
        run(&survives, STALL, 60),
        run(&silent, STALL, 60),
        run(&ceiling, STALL, 2),
        run(&restarts, STALL, 60),
    );

    assert_eq!(survives.0.status, AgentStatus::Completed);
    assert_eq!(survives.0.death, None);
    assert!(silent.0.death.unwrap().contains("no output for"));
    assert!(ceiling.0.death.unwrap().contains("turn ran past 2s"));
    assert!(restarts.0.death.unwrap().contains("no output for"));
    assert!(restarts.1 >= STALL * 3, "took {:?}", restarts.1);

    Box::pin(codex_app_server_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(claude_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(grok_acp_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(opencode_run_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(opencode_acp_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(antigravity_background_wait_holds_only_the_stall_timer()).await;
    Box::pin(a_silent_antigravity_turn_stalls_behind_a_steer()).await;
}

fn codex_app_server_bg_wait_scripts() -> [String; 4] {
    let app_survives = lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        "#await turn/start 3".to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        "#await turn/start 2000001".to_owned(),
        r#"{"id":2000001,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"after child"},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let app_silent = lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let app_ceiling = lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial answer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let app_signal = lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        "#await turn/start 3".to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"exec-1","command":"/bin/bash -lc 'sleep 60'","cwd":"/workspace","source":"unifiedExecStartup","status":"inProgress","aggregatedOutput":null,"exitCode":null},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"commandExecution","id":"exec-1","command":"/bin/bash -lc 'sleep 60'","cwd":"/workspace","source":"unifiedExecStartup","status":"failed","aggregatedOutput":null,"exitCode":137},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        "#await turn/start 2000001".to_owned(),
        r#"{"id":2000001,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"survived signal"},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    [app_survives, app_signal, app_silent, app_ceiling]
}

async fn codex_app_server_background_wait_holds_only_the_stall_timer() {
    // Codex app-server arm: parent answer followed by child wait longer than
    // STALL survives and completes via the nudge, also when a command was
    // killed by a signal meanwhile; silence without background work stalls; turn ceiling during wait completes with parent's answer.
    let [app_survives, app_signal, app_silent, app_ceiling] = codex_app_server_bg_wait_scripts();
    let run_app = |script: String, turn_max_s: u64| async move {
        let rig = rig_of(ScriptEngine::app_server(&[script]), STALL);
        let sid = start(&rig, turn_max_s).await;
        end(&rig, &sid).await
    };
    let (app_survives, app_signal, app_silent, app_ceiling) = tokio::join!(
        run_app(app_survives, 60),
        run_app(app_signal, 60),
        run_app(app_silent, 60),
        run_app(app_ceiling, 2),
    );
    assert_eq!(app_survives.status, AgentStatus::Completed);
    assert_eq!(app_survives.result.as_deref(), Some("after child"));
    assert_eq!(app_survives.death, None);
    assert_eq!(app_signal.status, AgentStatus::Completed);
    assert_eq!(app_signal.result.as_deref(), Some("survived signal"));
    assert_eq!(app_signal.death, None);
    assert!(
        app_silent
            .death
            .as_deref()
            .is_some_and(|d| d.contains("no output for")),
        "{app_silent:?}"
    );
    assert_eq!(app_ceiling.status, AgentStatus::Completed);
    assert_eq!(app_ceiling.result.as_deref(), Some("initial answer"));
    assert_eq!(app_ceiling.death, None);
}

async fn antigravity_background_wait_holds_only_the_stall_timer() {
    let script = |parts: &[&[String]]| lines(&[&agy::handshake()[..], &parts.concat()].concat());
    let run = async |script: String, turn_max_s: u64| {
        let rig = rig_of(ScriptEngine::antigravity_acp(&[script]), STALL);
        let sid = start(&rig, turn_max_s).await;
        end(&rig, &sid).await
    };
    let quiet = [sleep_line(ms(STALL * 3))];
    let hang = [sleep_line(30_000)];
    let kid = agy::subagent("s1");
    let first = agy::answer(1, "waiting");
    let [words, tally] = agy::answer(3, "after it");
    let over = [words, tally, agy::ended("end_turn"), "#drain".to_owned()];
    let asked = [agy::command("c1", 500)];
    let killed = [agy::command_ended("c1", "failed", -1)];
    let slow = [agy::command("c1", 10_000)];
    let ran = [agy::command_ended("c1", "completed", 0)];
    let begun = [agy::text(1, "I will")];
    let (wait, signal, tool, silent, partial, unmetered, ceiling) = tokio::join!(
        run(script(&[&kid, &first, &quiet, &over]), 60),
        run(script(&[&kid, &asked, &first, &killed, &quiet, &over]), 60),
        run(script(&[&slow, &quiet, &ran, &over]), 60),
        run(script(&[&hang]), 60),
        run(script(&[&begun, &hang]), 60),
        run(script(&[&kid, &begun, &hang]), 60),
        run(script(&[&kid, &first, &hang]), 2),
    );
    for (name, end) in [("wait", wait), ("signal", signal), ("tool", tool)] {
        assert_eq!(end.status, AgentStatus::Completed, "{name}: {end:?}");
        assert_eq!(end.result.as_deref(), Some("after it"), "{name}");
        assert_eq!(end.death, None, "{name}");
    }
    for (name, end) in [
        ("silent", silent),
        ("partial", partial),
        ("unmetered", unmetered),
    ] {
        let death = end.death.unwrap_or_default();
        assert!(death.contains("no output for"), "{name}: {death}");
    }
    assert_eq!(ceiling.status, AgentStatus::Completed);
    assert_eq!(ceiling.result.as_deref(), Some("waiting"));
    assert_eq!(ceiling.death, None);
}

/// A model call that reads a steer and goes silent is a stall, both behind
/// the answer to the older prompt and behind its error.
async fn a_silent_antigravity_turn_stalls_behind_a_steer() {
    let run = async |turn: Vec<String>, over: fn(&Event) -> bool| {
        let begun = [agy::text(90, "at work"), agy::thought(91, "hm")];
        let hang = [sleep_line(30_000)];
        let script = [&agy::handshake()[..], &begun, &turn, &hang].concat();
        let engine =
            ScriptEngine::antigravity_acp(&[lines(&script)]).with_steer_advert(SteerAdvert {
                main: Some(SteerClass::Injected),
                native: None,
            });
        // The steer has to be there before the limit.
        let rig = rig_of(engine, STALL * 4);
        let sid = start(&rig, 60).await;
        wait_text(&rig.store, &sid, "at work").await;
        let steer = rig.manager.steer(&sid, None, "one more thing", false);
        assert_eq!(steer.await.unwrap().delivery, Delivery::Injected);
        wait_until(&rig.store, &sid, |events| events.iter().any(over)).await
    };
    let read = [format!("#await session/prompt {}", agy::STEER_ID)];
    let begun = [agy::text(1, "one ")];
    let ended = [agy::ended_unmetered()];
    let rest = [agy::text(1, "two"), agy::count(600, 400, 50)];
    let server = [agy::command("c1", 500)];
    let failed = [agy::failure(
        1,
        "Error 503, Message: busy, Status: UNAVAILABLE",
    )];
    let answered = [&begun[..], &read, &ended, &rest].concat();
    let failed = [&server[..], &read, &failed, &ended].concat();
    let (answered, failed) = tokio::join!(
        run(answered, |e| matches!(e, Event::EngineDied(_))),
        run(failed, |e| matches!(e, Event::EngineRetrying(_))),
    );
    let death = answered.iter().find_map(|e| match e {
        Event::EngineDied(d) => Some(d.detail.as_str()),
        _ => None,
    });
    assert!(death.unwrap().contains("no output for"), "{answered:#?}");
    let retry = failed.iter().find_map(|e| match e {
        Event::EngineRetrying(r) => Some(r.detail.as_str()),
        _ => None,
    });
    assert_eq!(retry, Some("Error 503 UNAVAILABLE: busy"));
    // The turn was cut for its silence, not for the error.
    assert!(
        !failed
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.level == "error")),
        "{failed:#?}"
    );
}

fn opencode_acp_handshake(sid: &str) -> Vec<String> {
    vec![
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        "#await session/new 2".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid}"}}}}"#),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
        ),
        "#await session/set_config_option 3".to_owned(),
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
        "#await session/prompt 5".to_owned(),
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#await session/prompt 6".to_owned(),
    ]
}

fn opencode_acp_bg_wait_scripts() -> [String; 8] {
    let sid = "ses_oc_acp_bg";
    let hs = opencode_acp_handshake(sid);
    let settle_done = [
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":120,"outputTokens":10,"cachedReadTokens":20,"totalTokens":150}}}"#.to_owned(),
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        "#await session/prompt 101".to_owned(),
        r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#drain".to_owned(),
    ];

    let mut child_survives = hs.clone();
    child_survives.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid1","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"waiting for kid"}}}}}}}}"#),
        sleep_line(ms(STALL * 3)),
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid1","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"completed"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"after kid"}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":150,"size":1047576,"cost":{{"amount":0.02,"currency":"USD"}}}}}}}}"#),
    ]);
    child_survives.extend(settle_done.clone());

    let mut signal = hs.clone();
    signal.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid0","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"c1","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"in_progress","rawInput":{{"command":"sleep 60"}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"completed","content":[{{"type":"content","content":{{"type":"text","text":"Exit code: 137 (SIGKILL)"}}}}],"rawOutput":{{"metadata":{{"status":"completed","truncated":false,"signal":"SIGKILL"}}}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"waiting for kid"}}}}}}}}"#),
        sleep_line(ms(STALL * 3)),
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid0","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"completed"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"survived signal"}}}}}}}}"#),
    ]);
    signal.extend(settle_done.clone());

    let mut shell_survives = hs.clone();
    shell_survives.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"c1","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"in_progress","rawInput":{{"command":"sleep 10"}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"completed","content":[{{"type":"content","content":{{"type":"text","text":"moved to background"}}}}],"rawOutput":{{"metadata":{{"status":"running","shellID":"sh_1","pid":99}}}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"waiting on shell"}}}}}}}}"#),
        sleep_line(ms(STALL * 3)),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"shell done"}}}}}}}}"#),
    ]);
    shell_survives.extend(settle_done);

    let mut silent = hs.clone();
    silent.push(sleep_line(30_000));

    let mut ceiling_with_usage = hs.clone();
    ceiling_with_usage.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid2","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"ceiling answer with usage"}}}}}}}}"#),
        "#await session/cancel".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":200,"size":1047576,"cost":{{"amount":0.05,"currency":"USD"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":180,"outputTokens":10,"cachedReadTokens":10,"totalTokens":200}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);

    let mut ceiling_no_result = hs.clone();
    ceiling_no_result.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid3","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"ceiling answer no result"}}}}}}}}"#),
        sleep_line(30_000),
    ]);

    let flush_prefix = [
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"initial before flush"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"totalTokens":110}}}"#.to_owned(),
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        "#await session/prompt 101".to_owned(),
        r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":1,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#await session/prompt 102".to_owned(),
    ];

    let mut flush_ceiling_with_usage = hs.clone();
    flush_ceiling_with_usage.extend(flush_prefix.clone());
    flush_ceiling_with_usage.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid4","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"flush ceiling with usage"}}}}}}}}"#),
        "#await session/cancel".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":155,"size":1047576,"cost":{{"amount":0.07,"currency":"USD"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":102,"result":{"stopReason":"cancelled","usage":{"inputTokens":50,"outputTokens":5,"totalTokens":55}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);

    let mut flush_ceiling_no_result = hs;
    flush_ceiling_no_result.extend(flush_prefix);
    flush_ceiling_no_result.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid5","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"flush ceiling no result"}}}}}}}}"#),
        sleep_line(30_000),
    ]);

    [
        lines(&child_survives),
        lines(&signal),
        lines(&shell_survives),
        lines(&silent),
        lines(&ceiling_with_usage),
        lines(&ceiling_no_result),
        lines(&flush_ceiling_with_usage),
        lines(&flush_ceiling_no_result),
    ]
}

async fn run_opencode_acp_clock_case_with_stall(
    script: String,
    stall: Duration,
    turn_max_s: u64,
) -> (
    End,
    Vec<(u64, Option<u64>, u64, Option<f64>)>,
    Vec<String>,
    Vec<String>,
) {
    let rig = rig_of(ScriptEngine::opencode_acp(&[script]), stall);
    let sid = start(&rig, turn_max_s).await;
    let outcome = end(&rig, &sid).await;
    let events = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
    let usages = events
        .iter()
        .filter_map(|event| match event {
            Event::Usage(u) => Some((
                u.input_tokens,
                u.cached_input_tokens,
                u.output_tokens,
                u.cost_usd,
            )),
            _ => None,
        })
        .collect();
    let final_texts = events
        .iter()
        .filter_map(|event| match event {
            Event::AgentText(t) if t.r#final == Some(true) => Some(t.text.clone()),
            _ => None,
        })
        .collect();
    let tools = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolStarted(t) => Some(t.call_id.clone()),
            _ => None,
        })
        .collect();
    (outcome, usages, final_texts, tools)
}

async fn run_opencode_acp_clock_case(
    script: String,
    turn_max_s: u64,
) -> (
    End,
    Vec<(u64, Option<u64>, u64, Option<f64>)>,
    Vec<String>,
    Vec<String>,
) {
    run_opencode_acp_clock_case_with_stall(script, STALL, turn_max_s).await
}

async fn opencode_acp_ceiling_races() {
    let sid = "ses_oc_acp_race";
    let hs = opencode_acp_handshake(sid);

    let mut mid_cancel = hs.clone();
    mid_cancel.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid6","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"frozen ceiling answer"}}}}}}}}"#),
        "#await session/cancel".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":"late mid-cancel garbage"}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"c_late","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":210,"size":1047576,"cost":{{"amount":0.06,"currency":"USD"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":200,"outputTokens":10,"totalTokens":210}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);

    let mut during_settling = hs.clone();
    during_settling.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"settled answer before ceiling"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":110,"outputTokens":10,"totalTokens":120}}}"#.to_owned(),
        "#await _session/steering 100".to_owned(),
        sleep_line(30_000),
    ]);

    let mut steer_ceil = hs;
    steer_ceil.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_sc","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"stale pre-steer answer"}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1b","content":{{"type":"text","text":"waiting for steer"}}}}}}}}"#),
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#.to_owned(),
        sleep_line(30_000),
    ]);

    let run_steer_ceil = async {
        let engine =
            ScriptEngine::opencode_acp(&[lines(&steer_ceil)]).with_steer_advert(SteerAdvert {
                main: Some(SteerClass::Injected),
                native: None,
            });
        let rig_sc = rig_of(engine, STALL);
        let sid_sc = start(&rig_sc, 2).await;
        wait_text(&rig_sc.store, &sid_sc, "stale pre-steer answer").await;
        let ack = rig_sc
            .manager
            .steer(&sid_sc, None, "redirect work", false)
            .await
            .unwrap();
        assert_eq!(ack.delivery, Delivery::Injected);
        end(&rig_sc, &sid_sc).await
    };

    let (
        (ceil_frozen, ceil_frozen_events, ceil_frozen_finals, ceil_frozen_tools),
        (ceil_settling, _, ceil_settling_finals, _),
        sc_end,
    ) = tokio::join!(
        run_opencode_acp_clock_case(lines(&mid_cancel), 1),
        run_opencode_acp_clock_case_with_stall(lines(&during_settling), Duration::from_secs(10), 1),
        run_steer_ceil,
    );

    assert_eq!(ceil_frozen.status, AgentStatus::Completed);
    assert_eq!(ceil_frozen.result.as_deref(), Some("frozen ceiling answer"));
    assert_eq!(ceil_frozen.death, None);
    assert_eq!(ceil_frozen_events, [(200, None, 10, Some(0.06))]);
    assert_eq!(ceil_frozen_finals, ["frozen ceiling answer"]);
    assert!(ceil_frozen_tools.is_empty(), "{ceil_frozen_tools:?}");

    assert_eq!(ceil_settling.status, AgentStatus::Completed);
    assert_eq!(
        ceil_settling.result.as_deref(),
        Some("settled answer before ceiling")
    );
    assert_eq!(ceil_settling.death, None);
    assert_eq!(ceil_settling_finals, ["settled answer before ceiling"]);

    assert_eq!(sc_end.status, AgentStatus::Failed);
    assert!(
        sc_end
            .death
            .as_deref()
            .is_some_and(|d| d.contains("turn ran past 2s")),
        "{sc_end:?}"
    );
}

/// Runs a turn that reaches its ceiling while the engine retries the model
/// call of a wake, up to the wait or the end that follows.
async fn opencode_acp_retry_at_the_ceiling(script: &[String]) -> Vec<Event> {
    let rig = rig_of(ScriptEngine::opencode_acp(&[lines(script)]), STALL);
    let sid = start(&rig, 1).await;
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|event| {
            matches!(
                event,
                Event::RateLimited(_)
                    | Event::EngineRetrying(_)
                    | Event::EngineDied(_)
                    | Event::SessionResult(_)
            )
        })
    })
    .await
}

#[tokio::test]
async fn an_opencode_acp_retry_at_the_ceiling_waits_for_the_provider() {
    let sid = "ses_oc_acp_retry";
    let retry = |kind: &str, status: u16| {
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"session_info_update","_meta":{{"opencode/retry":{{"attempt":1,"nextRetryAt":"2099-01-01T00:00:00.000Z","error":{{"type":"{kind}","message":"refused","status":{status}}}}}}}}}}}}}"#
        )
    };
    let text = format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"waiting on the build"}}}}}}}}"#
    );

    let mut moved_shell = opencode_acp_handshake(sid);
    moved_shell.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"c1","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"completed","content":[],"rawOutput":{{"metadata":{{"status":"running","shellID":"sh_1","pid":99}}}}}}}}}}"#),
        text.clone(),
        retry("provider.rate-limit", 429),
        sleep_line(30_000),
    ]);
    let mut live_child = opencode_acp_handshake(sid);
    live_child.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#),
        text,
        retry("provider.internal", 503),
        sleep_line(30_000),
    ]);
    let (limited, overloaded) = tokio::join!(
        opencode_acp_retry_at_the_ceiling(&moved_shell),
        opencode_acp_retry_at_the_ceiling(&live_child),
    );

    assert!(
        limited.iter().any(
            |event| matches!(event, Event::RateLimited(l) if l.action == RateLimitedAction::Waiting)
        ),
        "{limited:#?}"
    );
    assert!(
        overloaded
            .iter()
            .any(|event| matches!(event, Event::EngineRetrying(r) if r.retry_at.is_some())),
        "{overloaded:#?}"
    );
    for events in [&limited, &overloaded] {
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::SessionResult(_))),
            "{events:#?}"
        );
    }
}

#[tokio::test]
async fn an_opencode_acp_answer_survives_a_hold_query_that_hangs() {
    let sid = "ses_oc_acp_hung";
    let mut script = opencode_acp_handshake(sid);
    script.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"the finished answer"}}}}}}}}"#),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"totalTokens":110}}}"#.to_owned(),
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        "#await session/prompt 101".to_owned(),
        "#drain".to_owned(),
    ]);
    // Longer than the wait for the query, so a parser without one stalls.
    let stall = Duration::from_secs(15);
    let rig = rig_of(ScriptEngine::opencode_acp(&[lines(&script)]), stall);
    let session = start(&rig, 60).await;
    let events = wait_until_within(&rig.store, &session, stall * 2, |events| {
        events.iter().any(|event| {
            matches!(event, Event::SessionState(s)
                if matches!(s.state, SessionState::Completed | SessionState::Failed))
        })
    })
    .await;

    assert!(
        events.iter().any(
            |event| matches!(event, Event::SessionResult(r) if r.text == "the finished answer")
        ),
        "{events:#?}"
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::EngineDied(_))),
        "{events:#?}"
    );
    assert!(
        events.iter().any(|event| matches!(
            event,
            Event::Log(l) if l.level == "warn" && l.message.contains("did not answer the hold query")
        )),
        "{events:#?}"
    );
}

async fn opencode_acp_background_wait_holds_only_the_stall_timer() {
    let [
        child_survives,
        signal,
        shell_survives,
        silent,
        ceiling_with_usage,
        ceiling_no_result,
        flush_ceiling_with_usage,
        flush_ceiling_no_result,
    ] = opencode_acp_bg_wait_scripts();
    let (
        (child_survives, _, _, _),
        (signal, _, _, _),
        (shell_survives, _, _, _),
        (silent, _, _, _),
        (ceil_usage, ceil_usage_events, ceil_usage_finals, _),
        (ceil_empty, ceil_empty_events, ceil_empty_finals, _),
        (flush_usage, flush_usage_events, flush_usage_finals, _),
        (flush_empty, _, flush_empty_finals, _),
        (),
    ) = tokio::join!(
        run_opencode_acp_clock_case(child_survives, 60),
        run_opencode_acp_clock_case(signal, 60),
        run_opencode_acp_clock_case(shell_survives, 60),
        run_opencode_acp_clock_case(silent, 60),
        run_opencode_acp_clock_case(ceiling_with_usage, 1),
        run_opencode_acp_clock_case(ceiling_no_result, 1),
        run_opencode_acp_clock_case(flush_ceiling_with_usage, 1),
        run_opencode_acp_clock_case(flush_ceiling_no_result, 1),
        opencode_acp_ceiling_races(),
    );
    assert_eq!(child_survives.status, AgentStatus::Completed);
    assert_eq!(child_survives.result.as_deref(), Some("after kid"));
    assert_eq!(child_survives.death, None);
    assert_eq!(signal.status, AgentStatus::Completed);
    assert_eq!(signal.result.as_deref(), Some("survived signal"));
    assert_eq!(signal.death, None);
    assert_eq!(shell_survives.status, AgentStatus::Completed);
    assert_eq!(shell_survives.result.as_deref(), Some("shell done"));
    assert_eq!(shell_survives.death, None);
    assert!(
        silent
            .death
            .as_deref()
            .is_some_and(|d| d.contains("no output for")),
        "{silent:?}"
    );
    assert_eq!(ceil_usage.status, AgentStatus::Completed);
    assert_eq!(
        ceil_usage.result.as_deref(),
        Some("ceiling answer with usage")
    );
    assert_eq!(ceil_usage.death, None);
    assert_eq!(ceil_usage_events, [(190, Some(10), 10, Some(0.05))]);
    assert_eq!(ceil_usage_finals, ["ceiling answer with usage"]);
    assert_eq!(ceil_empty.status, AgentStatus::Completed);
    assert_eq!(
        ceil_empty.result.as_deref(),
        Some("ceiling answer no result")
    );
    assert_eq!(ceil_empty.death, None);
    assert!(ceil_empty_events.is_empty(), "{ceil_empty_events:?}");
    assert_eq!(ceil_empty_finals, ["ceiling answer no result"]);
    assert_eq!(flush_usage.status, AgentStatus::Completed);
    assert_eq!(
        flush_usage.result.as_deref(),
        Some("flush ceiling with usage")
    );
    assert_eq!(flush_usage.death, None);
    assert_eq!(flush_usage_events, [(150, None, 15, Some(0.07))]);
    assert!(
        flush_usage_finals
            .iter()
            .any(|t| t == "flush ceiling with usage"),
        "{flush_usage_finals:?}"
    );
    assert_eq!(flush_empty.status, AgentStatus::Completed);
    assert_eq!(
        flush_empty.result.as_deref(),
        Some("flush ceiling no result")
    );
    assert_eq!(flush_empty.death, None);
    assert!(
        flush_empty_finals
            .iter()
            .any(|t| t == "flush ceiling no result"),
        "{flush_empty_finals:?}"
    );
}

async fn opencode_run_background_wait_holds_only_the_stall_timer() {
    let survives = lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_bg","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        r#"{"type":"tool_use","timestamp":2,"sessionID":"ses_oc_bg","part":{"id":"call_1","type":"tool","tool":"subagent","state":{"status":"completed","input":{"agent":"general","description":"kid","prompt":"hi"},"output":"launched","metadata":{"metadata":{"status":"running"}}}}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_oc_bg","part":{"id":"prt_2","type":"step-finish","reason":"tool-calls","cost":0.0001,"tokens":{"input":100,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
        r#"{"type":"step_start","timestamp":4,"sessionID":"ses_oc_bg","part":{"id":"prt_3","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":5,"sessionID":"ses_oc_bg","part":{"id":"prt_4","type":"text","text":"waiting"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":6,"sessionID":"ses_oc_bg","part":{"id":"prt_5","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":120,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
        r#"{"type":"background_wait","timestamp":7,"sessionID":"ses_oc_bg","jobs":[{"id":"ses_kid","kind":"subagent","title":"kid"}]}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"type":"step_start","timestamp":8,"sessionID":"ses_oc_bg","part":{"id":"prt_6","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":9,"sessionID":"ses_oc_bg","part":{"id":"prt_7","type":"text","text":"after child"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":10,"sessionID":"ses_oc_bg","part":{"id":"prt_8","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":140,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
    ]);
    let silent = lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_bg","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let ceiling = lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_bg","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":2,"sessionID":"ses_oc_bg","part":{"id":"prt_2","type":"text","text":"initial answer"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_oc_bg","part":{"id":"prt_3","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":120,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
        r#"{"type":"background_wait","timestamp":4,"sessionID":"ses_oc_bg","jobs":[{"id":"sh_1","kind":"shell","title":"sleep 300"}]}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let signal = lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_bg","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        r#"{"type":"tool_use","timestamp":2,"sessionID":"ses_oc_bg","part":{"id":"call_1","type":"tool","tool":"subagent","state":{"status":"completed","input":{"agent":"general","description":"kid","prompt":"hi"},"output":"launched","metadata":{"metadata":{"status":"running"}}}}}"#.to_owned(),
        r#"{"type":"tool_use","timestamp":3,"sessionID":"ses_oc_bg","part":{"id":"call_2","type":"tool","tool":"shell","state":{"status":"completed","input":{"command":"sleep 60"},"output":"(no output)","metadata":{"metadata":{"status":"completed","truncated":false,"signal":"SIGKILL"}}}}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":4,"sessionID":"ses_oc_bg","part":{"id":"prt_2","type":"step-finish","reason":"tool-calls","cost":0.0001,"tokens":{"input":100,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
        r#"{"type":"step_start","timestamp":5,"sessionID":"ses_oc_bg","part":{"id":"prt_3","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":6,"sessionID":"ses_oc_bg","part":{"id":"prt_4","type":"text","text":"waiting"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":7,"sessionID":"ses_oc_bg","part":{"id":"prt_5","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":120,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
        r#"{"type":"background_wait","timestamp":8,"sessionID":"ses_oc_bg","jobs":[{"id":"ses_kid","kind":"subagent","title":"kid"}]}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"type":"step_start","timestamp":9,"sessionID":"ses_oc_bg","part":{"id":"prt_6","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":10,"sessionID":"ses_oc_bg","part":{"id":"prt_7","type":"text","text":"survived signal"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":11,"sessionID":"ses_oc_bg","part":{"id":"prt_8","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":140,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
    ]);
    let run_oc = |script: String, turn_max_s: u64| async move {
        let rig = rig_of(ScriptEngine::opencode_parsed(&[script]), STALL);
        let sid = start(&rig, turn_max_s).await;
        end(&rig, &sid).await
    };
    let (survives, signal, silent, ceiling) = tokio::join!(
        run_oc(survives, 60),
        run_oc(signal, 60),
        run_oc(silent, 60),
        run_oc(ceiling, 2)
    );
    assert_eq!(signal.status, AgentStatus::Completed);
    assert_eq!(signal.result.as_deref(), Some("survived signal"));
    assert_eq!(signal.death, None);
    assert_eq!(survives.status, AgentStatus::Completed);
    assert_eq!(survives.result.as_deref(), Some("after child"));
    assert_eq!(survives.death, None);
    assert!(
        silent
            .death
            .as_deref()
            .is_some_and(|d| d.contains("no output for")),
        "{silent:?}"
    );
    assert_eq!(ceiling.status, AgentStatus::Completed);
    assert_eq!(ceiling.result.as_deref(), Some("initial answer"));
    assert_eq!(ceiling.death, None);
}

fn grok_acp_bg_wait_scripts() -> [String; 4] {
    let sid = "01a2ab20-0000-7000-8000-000000000001";
    let hs = vec![
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        "#await session/new 2".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid}"}}}}"#),
        "#await session/prompt 4".to_owned(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{sid}","entries":[],"runningPromptId":"p-1","runningText":"go","runningKind":"prompt"}}}}"#
        ),
    ];
    let prompt_done = |text: &str| {
        vec![
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"{text}"}}}}}}}}"#
            ),
            format!(
                r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"turn_completed","prompt_id":"p-1","stop_reason":"end_turn","usage":{{"inputTokens":100,"outputTokens":20,"cachedReadTokens":10,"costUsdTicks":10000000}}}}}}}}"#
            ),
            format!(
                r#"{{"jsonrpc":"2.0","id":4,"result":{{"stopReason":"end_turn","_meta":{{"sessionId":"{sid}","promptId":"p-1","inputTokens":100,"usage":{{"inputTokens":100,"outputTokens":20,"cachedReadTokens":10,"costUsdTicks":10000000}}}}}}}}"#
            ),
        ]
    };

    let mut survives = hs.clone();
    survives.push(format!(
        r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#
    ));
    survives.extend(prompt_done("waiting"));
    survives.extend([
        sleep_line(ms(STALL * 3)),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":100,"tokens_used":50,"output":"kid done","will_wake":true}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{sid}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"after child"}}}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"turn_completed","prompt_id":"subagent-completed-kid-1","stop_reason":"end_turn","usage":{{"inputTokens":100,"outputTokens":20,"cachedReadTokens":10,"costUsdTicks":10000000}}}}}}}}"#
        ),
        "#drain".to_owned(),
    ]);

    let mut silent = hs.clone();
    silent.push(sleep_line(30_000));

    let mut killed_cmd_with_child = hs.clone();
    killed_cmd_with_child.extend([
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"task_backgrounded","tool_call_id":"call-1","task_id":"sh-1","command":"sleep 60","cwd":"/workspace","background_reason":"requested"}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"background_tasks","tasks":[{{"task_id":"sh-1","command":"sleep 60","status":"running"}}]}}}}"#
        ),
    ]);
    killed_cmd_with_child.extend(prompt_done("both running"));
    killed_cmd_with_child.extend([
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/task_completed","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"task_completed","task_snapshot":{{"task_id":"sh-1","exit_code":null,"signal":"SIGKILL","completed":true}},"will_wake":false}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"background_tasks","tasks":[{{"task_id":"sh-1","command":"sleep 60","status":"killed"}}]}}}}"#
        ),
        sleep_line(ms(STALL * 3)),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":100,"tokens_used":50,"output":"kid done","will_wake":true}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{sid}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"survived signal"}}}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"turn_completed","prompt_id":"subagent-completed-kid-1","stop_reason":"end_turn","usage":{{"inputTokens":100,"outputTokens":20,"cachedReadTokens":10,"costUsdTicks":10000000}}}}}}}}"#
        ),
        "#drain".to_owned(),
    ]);

    let mut ceiling = hs;
    ceiling.push(format!(
        r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#
    ));
    ceiling.extend(prompt_done("initial answer"));
    ceiling.push(sleep_line(30_000));

    [
        lines(&survives),
        lines(&silent),
        lines(&killed_cmd_with_child),
        lines(&ceiling),
    ]
}

async fn grok_acp_background_wait_holds_only_the_stall_timer() {
    let [survives, silent, killed_cmd_with_child, ceiling] = grok_acp_bg_wait_scripts();
    let run_grok = |script: String, turn_max_s: u64| async move {
        let rig = rig_of(ScriptEngine::grok_acp(&[script]), STALL);
        let sid = start(&rig, turn_max_s).await;
        end(&rig, &sid).await
    };
    let (survives, silent, killed_cmd, ceiling) = tokio::join!(
        run_grok(survives, 60),
        run_grok(silent, 60),
        run_grok(killed_cmd_with_child, 60),
        run_grok(ceiling, 2),
    );
    assert_eq!(survives.status, AgentStatus::Completed);
    assert_eq!(survives.result.as_deref(), Some("after child"));
    assert_eq!(survives.death, None);
    assert!(
        silent
            .death
            .as_deref()
            .is_some_and(|d| d.contains("no output for")),
        "{silent:?}"
    );
    assert_eq!(killed_cmd.status, AgentStatus::Completed);
    assert_eq!(killed_cmd.result.as_deref(), Some("survived signal"));
    assert_eq!(killed_cmd.death, None);
    assert_eq!(ceiling.status, AgentStatus::Completed);
    assert_eq!(ceiling.result.as_deref(), Some("initial answer"));
    assert_eq!(ceiling.death, None);
}

fn claude_bg_wait_scripts() -> [String; 5] {
    let claude_init = r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#;
    let claude_result = |idx: u64, text: &str| {
        format!(
            r#"{{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"{text}","result_index":{idx},"session_id":"01a2ab20-0000-7000-8000-000000000001","total_cost_usd":0.01,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":100,"outputTokens":20,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"contextWindow":200000}}}}}}"#
        )
    };
    let claude_survives = lines(&[
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"waiting"}]}}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"type":"system","subtype":"task_updated","task_id":"ag-1","patch":{"status":"completed"}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"kid done"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-2","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"after agent"}]}}"#.to_owned(),
        claude_result(0, "waiting"),
        claude_result(1, "after agent"),
    ]);
    let claude_workflow_survives = lines(&[
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_w1","name":"Workflow","input":{"script":"return 1"}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"wf-1","task_type":"local_workflow","description":"probe"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"wf-1","task_type":"local_workflow","workflow_name":"probe-flow","tool_use_id":"toolu_w1","description":"probe"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_w1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"workflow running"}]}}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"type":"system","subtype":"task_updated","task_id":"wf-1","patch":{"status":"completed"}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_notification","task_id":"wf-1","tool_use_id":"toolu_w1","status":"completed","summary":"workflow done"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-2","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"after workflow"}]}}"#.to_owned(),
        claude_result(0, "workflow running"),
        claude_result(1, "after workflow"),
    ]);
    let claude_silent = lines(&[
        claude_init.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let claude_killed_cmd_with_agent = lines(&[
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}},{"type":"tool_use","id":"toolu_b1","name":"Bash","input":{"command":"sleep 60","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"},{"task_id":"sh-1","task_type":"local_bash","description":"bg"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_b1","description":"bg"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"},{"type":"tool_result","tool_use_id":"toolu_b1","content":"started"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"both running"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_updated","task_id":"sh-1","patch":{"status":"killed"}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_notification","task_id":"sh-1","tool_use_id":"toolu_b1","status":"stopped","summary":"killed"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        sleep_line(ms(STALL * 3)),
        r#"{"type":"system","subtype":"task_updated","task_id":"ag-1","patch":{"status":"completed"}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"kid done"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-2","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"survived signal"}]}}"#.to_owned(),
        claude_result(0, "both running"),
        claude_result(1, "survived signal"),
    ]);
    let claude_ceiling = lines(&[
        claude_init.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"initial answer"}]}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    [
        claude_survives,
        claude_workflow_survives,
        claude_silent,
        claude_killed_cmd_with_agent,
        claude_ceiling,
    ]
}

async fn claude_background_wait_holds_only_the_stall_timer() {
    // Claude arm: answer followed by background subagent or workflow wait
    // (before any trailing result) longer than STALL survives; silence without
    // background work stalls; a background shell killed by a signal while a
    // subagent runs keeps waiting and completes; turn ceiling during a
    // pre-result wait completes with the initial answer.
    let [
        claude_survives,
        claude_workflow_survives,
        claude_silent,
        claude_killed_cmd_with_agent,
        claude_ceiling,
    ] = claude_bg_wait_scripts();
    let run_claude = |script: String, turn_max_s: u64| async move {
        let rig = rig_of(ScriptEngine::claude_parsed(200_000, &[script]), STALL);
        let sid = start(&rig, turn_max_s).await;
        end(&rig, &sid).await
    };
    let (claude_survives, claude_workflow, claude_silent, claude_killed_cmd, claude_ceiling) = tokio::join!(
        run_claude(claude_survives, 60),
        run_claude(claude_workflow_survives, 60),
        run_claude(claude_silent, 60),
        run_claude(claude_killed_cmd_with_agent, 60),
        run_claude(claude_ceiling, 2),
    );
    assert_eq!(claude_survives.status, AgentStatus::Completed);
    assert_eq!(claude_survives.result.as_deref(), Some("after agent"));
    assert_eq!(claude_survives.death, None);
    assert_eq!(claude_workflow.status, AgentStatus::Completed);
    assert_eq!(claude_workflow.result.as_deref(), Some("after workflow"));
    assert_eq!(claude_workflow.death, None);
    assert!(
        claude_silent
            .death
            .as_deref()
            .is_some_and(|d| d.contains("no output for")),
        "{claude_silent:?}"
    );
    assert_eq!(claude_killed_cmd.status, AgentStatus::Completed);
    assert_eq!(claude_killed_cmd.result.as_deref(), Some("survived signal"));
    assert_eq!(claude_killed_cmd.death, None);
    assert_eq!(claude_ceiling.status, AgentStatus::Completed);
    assert_eq!(claude_ceiling.result.as_deref(), Some("initial answer"));
    assert_eq!(claude_ceiling.death, None);
}

/// The process is ended by a signal at the ceiling, and by itself with a
/// failure once a time has run out.
#[tokio::test]
async fn a_turn_ended_with_its_answer_completes_whatever_the_exit_status() {
    let answered = |more: &[String]| {
        let mut script = vec![usage_line(0.01), final_line("the answer")];
        script.extend_from_slice(more);
        script
    };
    let stopped = |count: u32| record("stopped_commands", json!(count));
    let waiting = answered(&[
        stopped(2),
        record("answer_waiting", json!(true)),
        sleep_line(30_000),
    ]);
    let reported = answered(&[
        EXIT_OK.to_owned(),
        record("answer_waiting", json!(true)),
        sleep_line(30_000),
    ]);
    let time_ran_out = |then: Value| {
        let deadline = json!({"ms": 100, "then": then});
        answered(&[
            record("deadline", deadline),
            sleep_line(1000),
            "#exit 3".to_owned(),
        ])
    };
    let reported_then = time_ran_out(json!([
        {"stopped_commands": 3}, {"exit": "completed"}, {"turn_over": true}
    ]));
    let waiting_then = time_ran_out(json!([
        {"stopped_commands": 3}, {"answer_waiting": true}, {"turn_over": true}
    ]));
    let minute = Duration::from_mins(1);
    let (waiting, reported, reported_then, waiting_then) = tokio::join!(
        run(&waiting, minute, 1),
        run(&reported, minute, 1),
        run(&reported_then, minute, 60),
        run(&waiting_then, minute, 60),
    );
    for (name, (end, _), count) in [
        ("waiting at the ceiling", waiting, 2),
        ("reported at the ceiling", reported, 0),
        ("reported by a deadline", reported_then, 3),
        ("waiting by a deadline", waiting_then, 3),
    ] {
        assert_eq!(end.status, AgentStatus::Completed, "{name}: {end:?}");
        assert_eq!(end.result.as_deref(), Some("the answer"), "{name}");
        assert_eq!(end.death, None, "{name}");
        assert_eq!(end.costs, [Some(0.01)], "{name}");
        let [info] = &end.infos[..] else {
            panic!("{name}: {end:?}");
        };
        assert!(info.ends_with(&format!(": {count}")), "{name}: {info}");
    }
}

/// Two drives whose engine asks a question and waits for the answer.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Asker {
    Grok,
    Opencode,
}

/// What follows the question in the script.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Then {
    /// The answer arrives and the turn completes.
    Answered,
    /// The answer arrives and the engine goes silent.
    Silent,
    /// The engine closes the question itself, sends text and goes silent.
    Closed,
}

const QUESTION_SESSION: &str = "01a2ab20-0000-7000-8000-000000000001";

/// The frames that end a turn whose root has answered.
fn question_end(asker: Asker) -> Vec<String> {
    let sid = QUESTION_SESSION;
    let mut end = match asker {
        Asker::Grok => vec![
            json!({"jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": sid, "update": {
                    "sessionUpdate": "turn_completed", "prompt_id": "p-1",
                    "stop_reason": "end_turn",
                    "usage": {"inputTokens": 100, "outputTokens": 20}}}})
            .to_string(),
            json!({"jsonrpc": "2.0", "id": 4, "result": {"stopReason": "end_turn",
                "_meta": {"sessionId": sid, "promptId": "p-1", "inputTokens": 100}}})
            .to_string(),
        ],
        Asker::Opencode => vec![
            r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":100,"outputTokens":10,"totalTokens":110}}}"#.to_owned(),
            "#await _session/steering 100".to_owned(),
            r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
            "#await session/prompt 101".to_owned(),
            r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        ],
    };
    end.push("#drain".to_owned());
    end
}

/// The script of a turn whose root, or child, asks one question.
/// `reply` names a file for the wait on the answer.
fn question_script(asker: Asker, child: bool, then: Then, reply: &Path) -> String {
    let sid = QUESTION_SESSION;
    let from = if child { "kid-1" } else { sid };
    let request = match asker {
        Asker::Grok => 7,
        Asker::Opencode => 0,
    };
    fs::write(
        reply,
        format!("{}\n", json!({"d": ">", "m": {"id": request}})),
    )
    .unwrap();
    let update = |update: Value| {
        json!({"jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": update}})
        .to_string()
    };
    let text = |id: &str, text: &str| {
        update(
            json!({"sessionUpdate": "agent_message_chunk", "messageId": id,
            "content": {"type": "text", "text": text}}),
        )
    };
    let thought = update(json!({"sessionUpdate": "agent_thought_chunk",
        "content": {"type": "text", "text": "hm"}}));
    let kid = |status: &str| match (asker, status) {
        (Asker::Grok, "running") => update(json!({"sessionUpdate": "subagent_spawned",
            "subagent_id": "kid-1", "subagent_type": "general-purpose",
            "description": "kid", "model": "grok-4.5"})),
        (Asker::Grok, _) => update(json!({"sessionUpdate": "subagent_finished",
            "subagent_id": "kid-1", "status": "completed", "tool_calls": 0,
            "duration_ms": 50, "tokens_used": 50, "output": "kid done",
            "will_wake": false})),
        (Asker::Opencode, status) => json!({"jsonrpc": "2.0",
            "method": "opencode/session/child_update",
            "params": {"rootSessionId": sid, "childSessionId": "kid-1",
                "parentSessionId": sid, "depth": 1, "title": "kid",
                "type": "status", "status": status}})
        .to_string(),
    };

    let mut script = match asker {
        Asker::Grok => vec![
            r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
            "#await session/new 2".to_owned(),
            json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": sid}}).to_string(),
            "#await session/prompt 4".to_owned(),
            json!({"jsonrpc": "2.0", "method": "_x.ai/queue/changed",
                "params": {"sessionId": sid, "entries": [], "runningPromptId": "p-1"}})
            .to_string(),
        ],
        Asker::Opencode => opencode_acp_handshake(sid),
    };
    if child {
        script.push(kid("running"));
    }
    script.push(
        match asker {
            Asker::Grok => json!({"jsonrpc": "2.0", "id": request,
                "method": "_x.ai/ask_user_question",
                "params": {"sessionId": from, "toolCallId": "call-q",
                    "questions": [{"question": "Proceed?", "options": []}]}}),
            Asker::Opencode => json!({"jsonrpc": "2.0", "id": request,
                "method": "elicitation/create",
                "params": {"mode": "form", "sessionId": from, "toolCallId": "call-q",
                    "message": "Proceed", "requestedSchema": {"type": "object",
                        "properties": {"q0": {"type": "string", "title": "Proceed",
                            "description": "Proceed?"}}, "required": []}}}),
        }
        .to_string(),
    );
    if then == Then::Closed {
        script.push(sleep_line(100));
        script.push(
            match asker {
                Asker::Grok => json!({"jsonrpc": "2.0",
                    "method": "_x.ai/session_notification",
                    "params": {"sessionId": from, "update": {
                        "sessionUpdate": "interaction_resolved",
                        "tool_call_id": "call-q"}}}),
                Asker::Opencode => json!({"jsonrpc": "2.0", "method": "$/cancel_request",
                    "params": {"requestId": request}}),
            }
            .to_string(),
        );
    } else {
        script.push(format!("#transcript {}", reply.display()));
    }
    if child {
        script.push(kid("completed"));
    }
    if then != Then::Answered {
        // The thought ends the text run, which logs the text.
        script.extend([text("m1", "moving on"), thought, sleep_line(30_000)]);
        return lines(&script);
    }
    script.push(text("m1", "thanks"));
    script.extend(question_end(asker));
    lines(&script)
}

/// Runs a turn that asks, answers it after three stall limits unless the
/// engine closes the question, and returns the events up to its end.
async fn asked(asker: Asker, child: bool, then: Then, ttl_s: Option<u64>) -> Vec<Event> {
    let dir = tempfile::tempdir().unwrap();
    let script = question_script(asker, child, then, &dir.path().join("reply"));
    let engine = match asker {
        Asker::Grok => ScriptEngine::grok_acp(&[script]),
        Asker::Opencode => ScriptEngine::opencode_acp(&[script]),
    };
    answered(engine, then, ttl_s, json!("yes")).await
}

/// [`asked`] on an engine whose script asks one question.
async fn answered(
    engine: Arc<ScriptEngine>,
    then: Then,
    ttl_s: Option<u64>,
    answer: Value,
) -> Vec<Event> {
    let rig = rig_of(engine, STALL);
    let mut spec = create_spec("go");
    spec.policies = Some(Policies {
        turn_max_s: 60,
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        question: Some(QuestionPolicy {
            ttl_s,
            ..QuestionPolicy::default()
        }),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let ended = |events: &[Event]| {
        events.iter().any(|e| {
            matches!(e, Event::SessionState(s)
                if matches!(s.state, SessionState::Completed | SessionState::Failed))
        })
    };
    if then != Then::Closed {
        let events = wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
        })
        .await;
        let id = events.iter().find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        });
        tokio::time::sleep(STALL * 3).await;
        let answered = rig.harness.answer_question(&id.unwrap(), answer).await;
        assert!(answered.is_ok(), "{then:?} ttl={ttl_s:?}: {answered:?}");
    }
    wait_until(&rig.store, &sid, ended).await
}

/// While the engine waits for an answer its silence is not a stall. The
/// limit on silence runs again once the question is settled.
#[tokio::test]
async fn an_open_engine_question_holds_the_stall_timer() {
    let mut cases = Vec::new();
    for asker in [Asker::Grok, Asker::Opencode] {
        for child in [false, true] {
            for ttl_s in [None, Some(60)] {
                cases.push((asker, child, Then::Answered, ttl_s));
            }
            cases.push((asker, child, Then::Silent, None));
        }
    }
    let runs = cases
        .into_iter()
        .map(async |case @ (asker, child, then, ttl_s)| {
            (case, asked(asker, child, then, ttl_s).await)
        });
    for (case, events) in join_all(runs).await {
        let asked_by = events.iter().find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.agent_id.as_str()),
            _ => None,
        });
        assert_eq!(asked_by, Some(if case.1 { "a2" } else { "a1" }), "{case:?}");
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::QuestionExpired(_))),
            "{case:?}: {events:#?}"
        );
        let death = events.iter().find_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.as_str()),
            _ => None,
        });
        if case.2 == Then::Silent {
            assert!(
                death.is_some_and(|d| d.contains("no output for")),
                "{case:?}: {events:#?}"
            );
        } else {
            assert_eq!(death, None, "{case:?}");
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, Event::SessionResult(r) if r.text == "thanks")),
                "{case:?}: {events:#?}"
            );
        }
    }
}

/// A question the engine closes by itself expires while the turn goes on,
/// and no longer holds the stall timer.
#[tokio::test]
async fn a_question_the_engine_closes_expires_and_releases_the_stall_timer() {
    let cases = [
        (Asker::Grok, false),
        (Asker::Grok, true),
        (Asker::Opencode, false),
        (Asker::Opencode, true),
    ];
    let runs = cases.map(async |(asker, child)| asked(asker, child, Then::Closed, None).await);
    for (case, events) in cases.into_iter().zip(join_all(runs).await) {
        let at = |what: &str, found: Option<usize>| {
            found.unwrap_or_else(|| panic!("{case:?}: no {what} in {events:#?}"))
        };
        let expired = at(
            "expiry",
            events
                .iter()
                .position(|e| matches!(e, Event::QuestionExpired(_))),
        );
        let running = at(
            "return to running",
            events.iter().rposition(
                |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running),
            ),
        );
        let text = at(
            "text",
            events.iter().position(
                |e| matches!(e, Event::AgentText(t) if t.text == "moving on" && t.r#final == Some(true)),
            ),
        );
        let death = at(
            "stall",
            events.iter().position(
                |e| matches!(e, Event::EngineDied(d) if d.detail.contains("no output for")),
            ),
        );
        assert!(
            expired < running && running < text && text < death,
            "{case:?}: {events:#?}"
        );
        let expiries = events
            .iter()
            .filter(|e| matches!(e, Event::QuestionExpired(_)))
            .count();
        assert_eq!(expiries, 1, "{case:?}");
    }
}

/// The same holds on antigravity, whose question is a tool call of its own.
#[tokio::test]
async fn an_antigravity_question_holds_the_stall_timer_until_it_is_settled() {
    let dir = tempfile::tempdir().unwrap();
    let reply = dir.path().join("reply");
    fs::write(&reply, "{\"d\":\">\",\"m\":{\"id\":\"1\"}}\n").unwrap();
    let wait = [format!("#transcript {}", reply.display())];
    let cancel = json!({"jsonrpc": "2.0", "method": "$/cancel_request",
        "params": {"requestId": "1"}});
    let close = [sleep_line(100), cancel.to_string()];
    let ended = [agy::asked("t1", "completed")];
    let answer = agy::answer(3, "thanks");
    let over = [agy::ended("end_turn"), "#drain".to_owned()];
    // The thought ends the text run, which logs the text.
    let silent = [
        agy::text(3, "moving on"),
        agy::thought(4, "hm"),
        sleep_line(30_000),
    ];
    let run = async |then: Then, ttl_s: Option<u64>, turn: Vec<String>| {
        let script = [&agy::handshake()[..], &agy::asks("t1"), &turn].concat();
        let engine = ScriptEngine::antigravity_acp(&[lines(&script)]);
        let yes = json!({"q1": {"selected": ["Yes"]}});
        answered(engine, then, ttl_s, yes).await
    };
    let done = [&wait[..], &ended, &answer, &over].concat();
    let quiet = [&wait[..], &ended, &silent].concat();
    let gone = [&close[..], &ended, &silent].concat();
    let (answered, in_time, hung, closed) = tokio::join!(
        run(Then::Answered, None, done.clone()),
        run(Then::Answered, Some(60), done),
        run(Then::Silent, None, quiet),
        run(Then::Closed, None, gone),
    );
    let deaths = |events: &[Event]| {
        let deaths = events.iter().filter_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.clone()),
            _ => None,
        });
        deaths.collect::<Vec<_>>()
    };
    let expiries = |events: &[Event]| {
        let expired = |e: &&Event| matches!(e, Event::QuestionExpired(_));
        events.iter().filter(expired).count()
    };
    for events in [&answered, &in_time] {
        assert_eq!(deaths(events), [""; 0], "{events:#?}");
        assert_eq!(expiries(events), 0);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::SessionResult(r) if r.text == "thanks")),
            "{events:#?}"
        );
    }
    // Once it is settled, silence is a stall again.
    for (events, expired) in [(&hung, 0), (&closed, 1)] {
        let deaths = deaths(events);
        assert_eq!(deaths.len(), 1, "{events:#?}");
        assert!(deaths[0].contains("no output for"), "{deaths:?}");
        assert_eq!(expiries(events), expired, "{events:#?}");
    }
}

/// A process that lingers after its answer costs nothing but the stall
/// limit. One that never answered, or that waits out a provider limit, dies.
#[tokio::test]
async fn a_process_that_lingers_after_its_answer_completes_the_turn() {
    let answered = |more: &[String]| {
        let mut script = vec![usage_line(0.01), final_line("the answer")];
        script.extend_from_slice(more);
        script.push(sleep_line(30_000));
        script
    };
    let waiting = || record("answer_waiting", json!(true));
    let reported = answered(&[EXIT_OK.to_owned(), waiting()]);
    let unreported = answered(&[waiting()]);
    let unanswered = answered(&[EXIT_OK.to_owned()]);
    let failed = answered(&[EXIT_FAILED.to_owned(), waiting()]);
    let (reported, unreported, unanswered, failed) = tokio::join!(
        run(&reported, STALL, 60),
        run(&unreported, STALL, 60),
        run(&unanswered, STALL, 60),
        run(&failed, STALL, 60),
    );
    for (name, (end, _)) in [("reported", reported), ("unreported", unreported)] {
        assert_eq!(end.status, AgentStatus::Completed, "{name}: {end:?}");
        assert_eq!(end.result.as_deref(), Some("the answer"), "{name}");
        assert_eq!(end.death, None, "{name}");
        assert_eq!(end.costs, [Some(0.01)], "{name}");
    }
    for (name, (end, _)) in [("unanswered", unanswered), ("failed", failed)] {
        assert_eq!(end.status, AgentStatus::Failed, "{name}: {end:?}");
        assert!(end.death.unwrap().contains("no output for"), "{name}");
    }

    for limit in [
        r#"{"rate_limit":{"detail":"limit reached"}}"#,
        r#"{"overload":{"detail":"overloaded"}}"#,
    ] {
        let script = answered(&[waiting(), limit.to_owned()]);
        let rig = rig(&lines(&script), STALL);
        let sid = start(&rig, 60).await;
        let events = wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| {
                matches!(
                    e,
                    Event::RateLimited(_)
                        | Event::EngineRetrying(_)
                        | Event::EngineDied(_)
                        | Event::SessionResult(_)
                )
            })
        })
        .await;
        assert!(
            !events.iter().any(|e| matches!(e, Event::SessionResult(_))),
            "{limit}: {events:#?}"
        );
    }

    // The real shape: a successful `result`, and a process that stays.
    let lingering = lines(&[
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#.to_owned(),
        r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"all done"}]}}"#.to_owned(),
        r#"{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"all done","session_id":"01a2ab20-0000-7000-8000-000000000001","total_cost_usd":0.01,"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":100,"outputTokens":20,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"contextWindow":200000}}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let rig = rig_of(ScriptEngine::claude_parsed(200_000, &[lingering]), STALL);
    let sid = start(&rig, 60).await;
    let end = end(&rig, &sid).await;
    assert_eq!(end.status, AgentStatus::Completed, "{end:?}");
    assert_eq!(end.result.as_deref(), Some("all done"));
    assert_eq!(end.death, None);
}

#[tokio::test]
async fn a_turn_ended_without_its_answer_dies() {
    let minute = Duration::from_mins(1);
    let ceiling = [
        usage_line(0.01),
        final_line("half an answer"),
        record("stopped_commands", json!(1)),
        sleep_line(30_000),
    ];
    // The engine may still go on after an end it reported.
    let reported = [EXIT_OK.to_owned(), sleep_line(30_000)];
    // The process fails by itself, with nothing stopped.
    let over = [
        EXIT_OK.to_owned(),
        record("turn_over", json!(true)),
        sleep_line(500),
        "#exit 3".to_owned(),
    ];
    // The stream ends while the engine holds the turn open.
    let eof = [record("answer_waiting", json!(true))];
    let (ceiling, reported, over, eof) = tokio::join!(
        run(&ceiling, minute, 1),
        run(&reported, minute, 1),
        run(&over, minute, 60),
        run(&eof, minute, 60),
    );
    for ((end, _), death) in [
        (&ceiling, "turn ran past 1s"),
        (&reported, "turn ran past 1s"),
        (&over, "exited with failure"),
        (&eof, "stream ended mid-turn"),
    ] {
        assert_eq!(end.status, AgentStatus::Failed, "{end:?}");
        assert!(end.death.as_ref().unwrap().contains(death), "{end:?}");
        assert_eq!(end.infos, [""; 0]);
    }
    assert_eq!(ceiling.0.costs, [Some(0.01)]);
}

/// Engines report the end of a step or of a round as they report that of
/// the turn, and then go on.
#[tokio::test]
async fn a_turn_cut_in_a_later_step_or_round_dies() {
    let replay = |file: &str, lines: &str| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        format!("#replay {} {lines}", dir.join(file).display())
    };
    let workflow = "claude/native-workflow.jsonl";
    let step = lines(&[
        replay("opencode/bash-turn.jsonl", "1-3"),
        sleep_line(30_000),
    ]);
    // The capture has both results at its end; the first belongs to the
    // round before the second init.
    let round = lines(&[
        replay(workflow, "1-144"),
        replay(workflow, "174-174"),
        replay(workflow, "145-146"),
        sleep_line(30_000),
    ]);
    let engines = [
        ScriptEngine::opencode_parsed(&[step]),
        ScriptEngine::claude_parsed(200_000, &[round]),
    ];
    let ends = join_all(engines.map(async |engine| {
        let rig = rig_of(engine, Duration::from_mins(1));
        let sid = start(&rig, 1).await;
        let end = end(&rig, &sid).await;
        let stopped = end
            .infos
            .iter()
            .any(|info| info.contains("commands stopped"));
        (end.status, end.death, stopped)
    }))
    .await;
    let death = Some("turn ran past 1s".to_owned());
    let dead = (AgentStatus::Failed, death, false);
    assert_eq!(ends, [dead.clone(), dead]);
}

#[tokio::test]
async fn a_turn_may_have_no_reachable_ceiling() {
    let script = [final_line("the answer"), EXIT_OK.to_owned()];
    for turn_max_s in [u64::MAX, u64::MAX / 2, u64::MAX / 4] {
        let (end, _) = run(&script, Duration::from_mins(1), turn_max_s).await;
        assert_eq!(end.status, AgentStatus::Completed, "{turn_max_s}");
    }
}

#[tokio::test]
async fn a_reported_failure_outweighs_a_waiting_answer() {
    let minute = Duration::from_mins(1);
    let script = |exit: &str, last: String| {
        [
            record("exit", json!(exit)),
            record("answer_waiting", json!(true)),
            last,
        ]
    };
    for (exit, death) in [
        ("failed", "engine reported a failed turn"),
        ("interrupted", "engine reported an interrupted turn"),
    ] {
        let ceiling = script(exit, sleep_line(30_000));
        let over = script(exit, lines(&[&record("turn_over", json!(true)), "#exit 3"]));
        let (ceiling, over) = tokio::join!(run(&ceiling, minute, 1), run(&over, minute, 60));
        for ((end, _), death) in [(ceiling, "turn ran past 1s"), (over, death)] {
            assert_eq!(end.status, AgentStatus::Failed, "{exit}: {end:?}");
            assert!(
                end.death.as_ref().unwrap().contains(death),
                "{exit}: {end:?}"
            );
            assert_eq!(end.infos, [""; 0], "{exit}");
        }
    }
}

#[tokio::test]
async fn a_stuck_parser_clock_is_an_engine_death() {
    // Each deadline sets the next one, already due.
    let mut deadline = json!({"ms": 0});
    for _ in 0..34 {
        deadline = json!({"ms": 0, "then": [{"deadline": deadline}]});
    }
    let script = [
        usage_line(0.01),
        record("deadline", deadline),
        sleep_line(30_000),
    ];
    let (end, _) = run(&script, Duration::from_mins(1), 60).await;
    assert_eq!(end.status, AgentStatus::Failed);
    assert!(end.death.unwrap().contains("parser clock"));
    assert_eq!(end.costs, [Some(0.01)]);
}

/// What the sandbox does to the transcript of its turn.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Tampering {
    None,
    Missing,
    Symlink,
    Truncated,
    Replaced,
    Forged,
}

const SECRET: &str = "from a host file";

/// Runs a turn that ends by the record once its transcript was tampered
/// with, and returns its end and the engine session stored.
async fn tampered(tampering: Tampering, exit: &str) -> (End, Option<String>) {
    let outside = tempfile::tempdir().unwrap();
    // The engine waits here until the test writes its last line.
    let gate = outside.path().join("gate");
    mkfifo(&gate, Mode::S_IRWXU).unwrap();
    let mut script = vec![session_line("es1"), usage_line(0.01), final_line("answer")];
    if tampering != Tampering::None {
        script.push(record("own_transcript", json!("own/t.jsonl")));
    }
    // A transcript beside it, whose lines show when a poll went by.
    let beside = json!({"key": "beside", "transcript": "beside.jsonl"});
    script.push(record("native_open", beside));
    script.extend([text_line("started"), format!("#replay {}", gate.display())]);
    let rig = rig(&lines(&script), Duration::from_mins(1));
    let sid = start(&rig, 60).await;
    wait_text(&rig.store, &sid, "started").await;

    let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
    tamper(&rig, &sid, &state.join("own"), outside.path(), tampering).await;

    let last = format!("{exit}\n");
    tokio::task::spawn_blocking(move || fs::write(gate, last).unwrap())
        .await
        .unwrap();
    let end = end(&rig, &sid).await;
    let raw = state.ancestors().find_map(|dir| {
        let raw = dir.join("raw");
        raw.is_dir().then_some(raw)
    });
    let raw = fs::read_to_string(raw.unwrap().join("t0001-a1")).unwrap();
    assert!(!raw.contains(SECRET), "{tampering:?}: {raw}");
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    (end, row.engine_sessions.get("fake").cloned())
}

/// Waits until a poll that began after this call has read every transcript.
/// Each poll ends with the turn's own, so the one that finds the second
/// line beside it comes after a whole one that found the first.
async fn polled(rig: &Rig, sid: &str, dir: &Path) {
    let beside = dir.with_file_name("beside.jsonl");
    let mut lines = Vec::new();
    for text in ["beside 1", "beside 2"] {
        lines.push(record("text", json!(text)));
        fs::write(&beside, common_fake::lines(&lines)).unwrap();
        wait_text(&rig.store, sid, text).await;
    }
}

async fn tamper(rig: &Rig, sid: &str, dir: &Path, outside: &Path, tampering: Tampering) {
    let text = |text: &str| format!("{}\n", json!({"text": text}));
    let file = dir.join("t.jsonl");
    let create = |content: &str| {
        fs::create_dir_all(dir).unwrap();
        fs::write(&file, content).unwrap();
    };
    match tampering {
        Tampering::None => {}
        Tampering::Missing => polled(rig, sid, dir).await,
        Tampering::Symlink => {
            let secret: PathBuf = outside.join("secret");
            fs::write(&secret, text(SECRET)).unwrap();
            fs::create_dir_all(dir).unwrap();
            std::os::unix::fs::symlink(secret, &file).unwrap();
            polled(rig, sid, dir).await;
        }
        Tampering::Truncated => {
            create(&(text("one") + &text("two")));
            wait_text(&rig.store, sid, "two").await;
            create(&text("three"));
            wait_text(&rig.store, sid, "three").await;
        }
        Tampering::Replaced => {
            create(&text("one"));
            wait_text(&rig.store, sid, "one").await;
            let new = dir.join("new");
            fs::write(&new, text("a longer one")).unwrap();
            fs::rename(new, &file).unwrap();
            wait_text(&rig.store, sid, "a longer one").await;
        }
        Tampering::Forged => {
            let records = [
                EXIT_OK.to_owned(),
                EXIT_FAILED.to_owned(),
                usage_line(99.0),
                final_line("forged"),
                session_line("forged"),
                record("rate_limit", json!({"detail": "forged"})),
                record("lost_session", json!(true)),
                record("answer_waiting", json!(true)),
                record("turn_over", json!(true)),
                "no json".to_owned(),
                record("native_open", json!({"key": "n1", "name": "forged"})),
            ];
            create(&(lines(&records) + &text("read")));
            let events = wait_text(&rig.store, sid, "read").await;
            // Nodes and text are the detail a transcript may add.
            assert!(events.iter().any(
                |e| matches!(e, Event::AgentStarted(s) if s.name.as_deref() == Some("forged"))
            ));
        }
    }
}

#[tokio::test]
async fn own_transcript_is_only_a_hint() {
    use Tampering::{Forged, Missing, None, Replaced, Symlink, Truncated};
    let all = [None, Missing, Symlink, Truncated, Replaced, Forged];
    for (exit, status, result, death) in [
        (
            EXIT_OK,
            AgentStatus::Completed,
            Some("answer"),
            Option::None,
        ),
        (
            EXIT_FAILED,
            AgentStatus::Failed,
            Option::None,
            Some("engine reported a failed turn"),
        ),
    ] {
        let ends = join_all(all.map(|tampering| tampered(tampering, exit))).await;
        for (tampering, (end, session)) in all.iter().zip(ends) {
            let expected = End {
                status,
                result: result.map(str::to_owned),
                death: death.map(str::to_owned),
                costs: vec![Some(0.01)],
                infos: Vec::new(),
            };
            assert_eq!(end, expected, "{tampering:?}");
            assert_eq!(session.as_deref(), Some("es1"), "{tampering:?}");
        }
    }
    Box::pin(antigravity_transcripts_are_only_a_hint()).await;
}

/// What the sandbox does to the transcripts of an antigravity turn.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Planted {
    Nothing,
    /// As the CLI wrote them.
    Whole,
    /// The transcript of the turn is a link to a host file.
    LinkedOwn,
    /// That of its subagent is.
    LinkedChild,
    /// The directory of the subagent is a link to one of the host.
    LinkedDir,
    Damaged,
    Forged,
}

/// The lines of a transcript the CLI wrote.
fn captured(name: &str) -> Vec<String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/antigravity/transcripts");
    let text = fs::read_to_string(dir.join(format!("{name}.jsonl"))).unwrap();
    text.lines().map(str::to_owned).collect()
}

/// Writes the transcripts of a turn and its subagent. `outside` is a
/// directory of the host, whose files hold [`SECRET`].
fn plant(state: &Path, outside: &Path, planted: Planted) {
    let write = |path: &Path, lines: &[String]| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, lines.join("\n") + "\n").unwrap();
    };
    let link = |target: &Path, at: &Path| {
        fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(target, at).unwrap();
    };
    let (root, child) = (
        captured("subagent-tools.root"),
        captured("subagent-tools.child"),
    );
    let own = state.join(agy::transcript_path(agy::SID));
    let kid = state.join(agy::transcript_path(agy::CHILD));
    // Files of the same form, which would show in the log if they were read.
    let secret = |lines: &[String]| -> Vec<String> {
        let lines = lines.iter().map(|line| line.replace("CWAIT", SECRET));
        lines
            .map(|line| line.replace("File Writer", SECRET))
            .collect()
    };
    let (host_own, host_kid) = (outside.join("own.jsonl"), outside.join("child.jsonl"));
    write(&host_own, &secret(&root));
    write(&host_kid, &secret(&child));
    let tree = agy::transcript_path("child");
    write(&outside.join(&tree), &secret(&child));
    match planted {
        Planted::Nothing => {}
        Planted::Whole => {
            write(&kid, &child);
            write(&own, &root);
        }
        Planted::LinkedOwn => {
            write(&kid, &child);
            link(&host_own, &own);
        }
        Planted::LinkedChild => {
            link(&host_kid, &kid);
            write(&own, &root);
        }
        Planted::LinkedDir => {
            let dir = kid.ancestors().nth(3).unwrap();
            let host = outside.join(&tree);
            link(host.ancestors().nth(3).unwrap(), dir);
            write(&own, &root);
        }
        Planted::Damaged => {
            let halves = |lines: &[String]| -> Vec<String> {
                let half = |line: &String| line[..line.floor_char_boundary(line.len() / 2)].into();
                let mut halves: Vec<String> = lines.iter().map(half).collect();
                halves.extend(["\u{0}\u{1}".to_owned(), "{\"step_index\":".to_owned()]);
                halves
            };
            write(&kid, &halves(&child));
            write(&own, &[halves(&root), root[..3].to_vec()].concat());
        }
        Planted::Forged => {
            // Out of the state directory, onto a file that is there.
            let up = "../../../../outside";
            let climbed = state.join(agy::transcript_path(up));
            fs::create_dir_all(state.join(".gemini/antigravity-cli/brain")).unwrap();
            let beside = state.parent().unwrap().join("outside");
            write(
                &beside.join(".system_generated/logs/transcript_full.jsonl"),
                &secret(&child),
            );
            assert!(climbed.exists(), "the path leads to the file");
            let spent = json!({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                "content": "forged answer", "input_tokens": 9_000_000, "output_tokens": 9_000_000});
            let broken = json!({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "ERROR",
                "content": "\n\u{26a0} Error 429, Message: forged\n", "error": "Error 429"});
            let steps = [
                agy::started(up).to_vec(),
                agy::started("../../../../../../../../etc/passwd").to_vec(),
                agy::started(agy::SID).to_vec(),
                vec![
                    spent,
                    broken.clone(),
                    json!({"type": "ERROR_MESSAGE", "error_code": 503}),
                ],
                vec![agy::message(
                    "system",
                    "Task id \"x\" finished with result: done",
                )],
                // The end of one that never began, and one that never ends.
                vec![agy::idle(agy::CHILD, "forged")],
                agy::started(agy::CHILD).to_vec(),
            ];
            let mut lines = agy::transcript(&steps.concat());
            // Frames of the stream count on the stream alone.
            let frames = [
                agy::ended("end_turn"),
                agy::ended("cancelled"),
                agy::error(agy::PROMPT_ID, -32000, "forged"),
                agy::count(9_000_000, 0, 9_000_000),
            ];
            lines.extend(frames.clone());
            write(&own, &lines);
            let forged = agy::transcript(&[agy::says("forged words"), broken]);
            write(&kid, &[forged, frames.to_vec()].concat());
        }
    }
}

/// Runs a turn that answers while its subagent works, and that ends by the
/// frames given once the transcripts were tampered with. Returns the end,
/// the tokens it spent and its events.
async fn planted(planted: Planted, last: &[String]) -> (End, Vec<(u64, u64)>, Vec<Event>) {
    let outside = tempfile::tempdir().unwrap();
    let gate = outside.path().join("gate");
    mkfifo(&gate, Mode::S_IRWXU).unwrap();
    let mut script = agy::handshake();
    script.extend(agy::subagent("s1"));
    script.extend(agy::answer(1, "waiting"));
    script.push(format!("#replay {}", gate.display()));
    let engine = ScriptEngine::antigravity_acp(&[lines(&script)]);
    let rig = rig_of(engine, Duration::from_mins(1));
    let sid = start(&rig, 60).await;
    wait_text(&rig.store, &sid, "waiting").await;

    let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
    plant(&state, outside.path(), planted);
    // A few polls. The files are read once more when the turn ends.
    tokio::time::sleep(Duration::from_millis(700)).await;
    let last = lines(last);
    tokio::task::spawn_blocking(move || fs::write(gate, last).unwrap())
        .await
        .unwrap();
    let end = end(&rig, &sid).await;
    let events = wait_until(&rig.store, &sid, |_| true).await;
    let spent = events.iter().filter_map(|e| match e {
        Event::Usage(u) => Some((u.input_tokens, u.output_tokens)),
        _ => None,
    });
    let spent = spent.collect();
    let mut raw = state.ancestors().map(|dir| dir.join("raw"));
    let raw = raw.find(|raw| raw.is_dir()).unwrap();
    let raw = fs::read_to_string(raw.join("t0001-a1")).unwrap();
    for text in [raw, format!("{events:?}")] {
        assert!(!text.contains(SECRET), "{planted:?}: {text}");
        assert!(!text.contains("root:x:"), "{planted:?}: {text}");
    }
    (end, spent, events)
}

async fn antigravity_transcripts_are_only_a_hint() {
    use Planted::{Damaged, Forged, LinkedChild, LinkedDir, LinkedOwn, Nothing, Whole};
    let all = [
        Nothing,
        Whole,
        LinkedOwn,
        LinkedChild,
        LinkedDir,
        Damaged,
        Forged,
    ];
    let woke = agy::answer(5, "\n\nthe answer");
    let refused = agy::failure(
        5,
        "Error 401, Message: no, Status: UNAUTHENTICATED, Details: []",
    );
    let good = [&woke[..], &[agy::ended("end_turn"), "#drain".to_owned()]].concat();
    let bad = [refused, agy::ended("end_turn"), "#drain".to_owned()];
    for (last, status, result) in [
        (&good[..], AgentStatus::Completed, Some("the answer")),
        (&bad, AgentStatus::Failed, None),
    ] {
        let mut runs = join_all(all.map(|one| planted(one, last))).await;
        let (expected, spent, _) = runs.remove(0);
        assert_eq!(expected.status, status);
        assert_eq!(expected.result.as_deref(), result);
        assert_eq!(expected.death.is_some(), result.is_none());
        assert_eq!(spent, [(1000, 50)]);
        for (planted, (end, tokens, events)) in all[1..].iter().zip(runs) {
            assert_eq!(end, expected, "{planted:?}");
            assert_eq!(tokens, spent, "{planted:?}");
            let nodes = events.iter().filter_map(|e| match e {
                Event::AgentStarted(s) if s.agent_id != "a1" => s.name.as_deref(),
                _ => None,
            });
            let nodes: Vec<&str> = nodes.collect();
            let told: &[&str] = match planted {
                Nothing | LinkedOwn => &[],
                Forged => &["Helper"],
                _ => &["File Writer"],
            };
            assert_eq!(nodes, told, "{planted:?}");
            let worked = events
                .iter()
                .any(|e| matches!(e, Event::ToolStarted(t) if t.agent_id == "a2"));
            assert_eq!(worked, *planted == Whole, "{planted:?}");
        }
    }
}

/// A subagent that never ends holds the turn, and the answer it has is
/// kept, up to the turn's ceiling.
#[tokio::test]
async fn a_forged_antigravity_subagent_holds_a_turn_no_longer_than_it_may() {
    let mut script = agy::handshake();
    script.push(agy::command("c1", 500));
    script.extend(agy::answer(1, "waiting"));
    script.push("#drain".to_owned());
    let run = async |steps: &[Value]| {
        let engine = ScriptEngine::antigravity_acp(&[lines(&script)]);
        let rig = rig_of(engine, Duration::from_mins(1));
        let started = Instant::now();
        let sid = start(&rig, 8).await;
        let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
        let own = state.join(agy::transcript_path(agy::SID));
        fs::create_dir_all(own.parent().unwrap()).unwrap();
        fs::write(own, lines(&agy::transcript(steps))).unwrap();
        let over = |events: &[Event]| events.iter().any(|e| matches!(e, Event::SessionResult(_)));
        wait_until_within(&rig.store, &sid, Duration::from_secs(30), over).await;
        (end(&rig, &sid).await, started.elapsed())
    };
    let forged = agy::started(agy::CHILD);
    let ((plain, soon), (held, late)) = tokio::join!(run(&[]), run(&forged));
    assert_eq!(plain.result.as_deref(), Some("waiting"));
    assert_eq!(plain.status, AgentStatus::Completed);
    assert_eq!(held, plain);
    let second = Duration::from_secs(1);
    assert!((second * 5..second * 8).contains(&soon), "{soon:?}");
    assert!((second * 8..second * 20).contains(&late), "{late:?}");
}

#[tokio::test]
async fn a_forged_wait_lasts_no_longer_than_the_turn_may() {
    let script = [
        record("own_transcript", json!("t.jsonl")),
        text_line("started"),
        sleep_line(30_000),
    ];
    let rig = rig(&lines(&script), STALL * 2);
    let sid = start(&rig, 3).await;
    wait_text(&rig.store, &sid, "started").await;
    let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
    let wait = record("background_wait", json!(true));
    fs::write(state.join("t.jsonl"), wait + "\n").unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;
    let end = end(&rig, &sid).await;
    assert_eq!(end.death.as_deref(), Some("turn ran past 3s"));
}

/// A turn that gave its answer and waits for work in the background, after
/// the lines it is given.
fn parked(first: &[String]) -> String {
    let mut script = vec![session_line("es1")];
    script.extend_from_slice(first);
    script.extend([
        final_line("the answer"),
        record("answer_waiting", json!(true)),
        record("background_wait", json!(true)),
        text_line("parked"),
        sleep_line(30_000),
    ]);
    lines(&script)
}

fn done(text: &str) -> String {
    lines(&[session_line("es1"), final_line(text), EXIT_OK.to_owned()])
}

/// The agent and the cost of each usage event.
fn spent(events: &[Event]) -> Vec<(&str, f64)> {
    let usage = events.iter().filter_map(|e| match e {
        Event::Usage(u) => Some((u.agent_id.as_str(), u.cost_usd.unwrap())),
        _ => None,
    });
    usage.collect()
}

fn root_row(store: &FsStore, sid: &str) -> AgentMeta {
    store.read_meta(sid).unwrap().agents["a1"].clone()
}

/// What ends a parked turn from outside.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Cutter {
    Interrupt,
    Kill,
    /// The session manager is dropped, and another one adopts the session.
    Drop,
}

/// Drops the rig's session manager and starts another one over its state.
fn next_manager(rig: Rig) -> Rig {
    let manager = SessionManager::new(
        Arc::clone(&rig.store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        RecordingRunner::new(),
        ManagerConfig {
            state_dir: rig.state_dir().to_owned(),
            ..ManagerConfig::default()
        },
    );
    manager.register_engine(Arc::clone(&rig.engine) as Arc<dyn Engine>);
    rig.with_manager(Arc::new(manager))
}

async fn send(manager: &SessionManager, sid: &str, text: &str) {
    let sent = manager.send(sid, None, text, None, None, None, true, false);
    sent.await.unwrap();
}

/// A session with a budget of one dollar.
fn on_a_budget() -> SessionCreate {
    let mut spec = create_spec("go");
    spec.caps = Some(Caps {
        max_budget_usd: Some(1.0),
        ..Caps::default()
    });
    spec
}

#[tokio::test]
async fn a_parked_turn_that_is_cut_leaves_no_process_and_a_usable_session() {
    for cutter in [Cutter::Interrupt, Cutter::Kill, Cutter::Drop] {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let pid = format!("#pid {}", pids.display());
        let child = format!("#child {} ignore-term", pids.display());
        let engine = ScriptEngine::new(&[parked(&[pid, child]), done("the next answer")]);
        let mut rig = rig_of(engine, Duration::from_mins(1));
        let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
        wait_text(&rig.store, &sid, "parked").await;
        let processes = listed(&pids, 2).await;

        let state = match cutter {
            Cutter::Interrupt => {
                rig.manager.interrupt(&sid, None).await.unwrap();
                let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
                assert_eq!(interrupts(&events), ["a1"]);
                SessionState::WaitingInput
            }
            Cutter::Kill => {
                rig.manager.kill(&sid).await.unwrap();
                SessionState::Killed
            }
            Cutter::Drop => {
                rig = next_manager(rig);
                SessionState::Running
            }
        };
        assert_gone(&processes).await;
        let meta = rig.store.read_meta(&sid).unwrap();
        assert_eq!(meta.state, state, "{cutter:?}");
        let row = &meta.agents["a1"];
        let status = (cutter == Cutter::Kill).then_some(AgentStatus::Killed);
        assert_eq!(row.status, status, "{cutter:?}");
        assert_eq!(row.engine_sessions["fake"], "es1", "{cutter:?}");

        match cutter {
            Cutter::Interrupt => {}
            Cutter::Kill => {
                let sent = rig
                    .manager
                    .send(&sid, None, "on", None, None, None, true, false);
                sent.await.unwrap_err();
                assert_eq!(rig.engine.specs().len(), 1);
                continue;
            }
            Cutter::Drop => {
                rig.manager.adopt_session(&sid).await.unwrap();
            }
        }
        send(&rig.manager, &sid, "on").await;
        let end = end(&rig, &sid).await;
        assert_eq!(end.result.as_deref(), Some("the next answer"), "{cutter:?}");
        // The turn had reported nothing.
        assert_eq!(end.costs, [], "{cutter:?}");
        let specs = rig.engine.specs();
        assert_eq!(specs.len(), 2, "{cutter:?}");
        assert_eq!(specs[1].prompt, "on", "{cutter:?}");
        assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
    }
}

#[tokio::test]
async fn what_an_interrupted_turn_spent_counts_against_the_budget() {
    let engine = ScriptEngine::new(&[parked(&[usage_line(5.0)]), done("too much")]);
    let rig = rig_of(engine, Duration::from_mins(1));
    let sid = rig.manager.create_session(on_a_budget()).await.unwrap();
    wait_text(&rig.store, &sid, "parked").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    send(&rig.manager, &sid, "on").await;
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::AgentFinished(_)))
    })
    .await;
    assert_eq!(spent(&events), [("a1", 5.0)]);
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f)
            if f.status == AgentStatus::CapExceeded)));
    assert_eq!(rig.engine.specs().len(), 1);
}

/// The engine reports the totals of its session, so the next turn needs
/// those of the one that was cut to tell its own part.
#[tokio::test]
async fn the_turn_after_an_interrupted_one_counts_on_from_its_totals() {
    let engine =
        ScriptEngine::new(&[parked(&[usage_line(5.0)]), done("on")]).with_reported_totals();
    let rig = rig_of(engine, Duration::from_mins(1));
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_text(&rig.store, &sid, "parked").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    send(&rig.manager, &sid, "on").await;
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(spent(&events), [("a1", 5.0)]);
    let specs = rig.engine.specs();
    assert_eq!(specs[1].usage_baseline, Some(usage_totals(5.0)));
}

/// The ceiling of a turn that is to reach it, with time for the engine to
/// start and write its lines on a busy host.
const CEILING_S: u64 = 3;

/// A rig whose next process is stopped only once the test allows it, and
/// its session on a turn of at most `turn_max_s`.
async fn held(
    engine: &Arc<ScriptEngine>,
    turn_max_s: u64,
    result_schema: Option<Value>,
) -> (HoldingRig, String) {
    let beta = ScriptEngine::configured("beta", &[], &[]);
    held_beside(engine, &beta, turn_max_s, result_schema).await
}

/// [`held`] with a script for the other engine.
async fn held_beside(
    engine: &Arc<ScriptEngine>,
    beta: &Arc<ScriptEngine>,
    turn_max_s: u64,
    result_schema: Option<Value>,
) -> (HoldingRig, String) {
    let rig = holding_two_engine_rig(engine, beta);
    rig.runner.hold_next_spawn();
    let mut spec = two_engine_spec("go", "beta");
    spec.result_schema = result_schema;
    spec.caps = Some(Caps {
        max_result_retries: 1,
        ..Caps::default()
    });
    spec.policies = Some(Policies {
        turn_max_s,
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    (rig, sid)
}

/// A rejected result fails the root while the process of its turn is being
/// stopped, and a send opens it again before that turn reports.
#[tokio::test]
async fn a_turn_that_reports_after_the_next_one_started_counts_once() {
    let next = || {
        lines(&[
            session_line("es1"),
            usage_line(7.0),
            text_line("on it"),
            sleep_line(2000),
            EXIT_OK.to_owned(),
        ])
    };
    join_all([true, false].map(async |totals| {
        let mut engine =
            ScriptEngine::configured("alpha", &[], &[parked(&[usage_line(5.0)]), next()]);
        if totals {
            engine = engine.with_reported_totals();
        }
        let (rig, sid) = held(&engine, CEILING_S, Some(json!({"type": "object"}))).await;
        rig.runner.terminating().await;
        let rejected = rig.manager.submit_result(&sid, "a1", json!("no")).await;
        rejected.unwrap_err();
        send(&rig.manager, &sid, "on").await;
        wait_text(&rig.store, &sid, "on it").await;
        rig.runner.release();
        let result = rig.manager.submit_result(&sid, "a1", json!({})).await;
        result.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;

        // Totals of 7 include the 5 of the turn before.
        let expected = if totals { 7.0 } else { 12.0 };
        let costs = |events: &[Event]| spent(events).iter().map(|(_, cost)| cost).sum::<f64>();
        wait_until(&rig.store, &sid, |events| costs(events) >= expected).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let events = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
        assert!((costs(&events) - expected).abs() < 1e-9, "{events:#?}");
        let baseline = root_row(&rig.store, &sid).usage_baselines;
        let cost = baseline.get("alpha").map(|b| b.totals.cost_usd.unwrap());
        assert_eq!(cost, totals.then_some(7.0));
    }))
    .await;
}

/// The turn that is being stopped ran on the engine the session has left by
/// the time it reports.
#[tokio::test]
async fn a_turn_that_reports_after_an_engine_switch_counts_for_its_own_engine() {
    let first = parked(&[usage_line(5.0)]);
    let next = lines(&[
        session_line("es2"),
        usage_line(7.0),
        text_line("on beta"),
        sleep_line(2000),
        EXIT_OK.to_owned(),
    ]);
    let alpha = ScriptEngine::configured("alpha", &[], &[first]).with_reported_totals();
    let beta = ScriptEngine::configured("beta", &[], &[next]).with_reported_totals();
    let schema = Some(json!({"type": "object"}));
    let (rig, sid) = held_beside(&alpha, &beta, CEILING_S, schema).await;
    rig.runner.terminating().await;
    let rejected = rig.manager.submit_result(&sid, "a1", json!("no")).await;
    rejected.unwrap_err();
    let model = Some("fake-2");
    let sent = rig
        .manager
        .send(&sid, None, "on", model, None, Some("beta"), true, false);
    sent.await.unwrap();
    wait_text(&rig.store, &sid, "on beta").await;
    rig.runner.release();
    let result = rig.manager.submit_result(&sid, "a1", json!({})).await;
    result.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let both = |events: &[Event]| spent(events).len() >= 2;
    let events = wait_until(&rig.store, &sid, both).await;
    let mut costs = spent(&events);
    costs.sort_by(|a, b| a.1.total_cmp(&b.1));
    assert_eq!(costs, [("a1", 5.0), ("a1", 7.0)]);
    let row = wait_root_row(&rig.store, &sid, |row| row.spent_usd > 11.0).await;
    assert!((row.spent_usd - 12.0).abs() < 1e-9);
    let stored = ["alpha", "beta"].map(|engine| {
        let baseline = &row.usage_baselines[engine];
        (baseline.session.as_str(), baseline.totals.clone())
    });
    assert_eq!(
        stored,
        [("es1", usage_totals(5.0)), ("es2", usage_totals(7.0))]
    );
}

/// The turn is killed while it is parked, and while it is already being
/// stopped at its ceiling.
#[tokio::test]
async fn a_killed_session_logs_what_its_turn_spent_before_its_end() {
    for turn_max_s in [60, CEILING_S] {
        let engine = ScriptEngine::configured("alpha", &[], &[parked(&[usage_line(5.0)])]);
        let (rig, sid) = held(&engine, turn_max_s, None).await;
        wait_text(&rig.store, &sid, "parked").await;
        if turn_max_s == CEILING_S {
            rig.runner.terminating().await;
            tokio::join!(async { rig.manager.kill(&sid).await.unwrap() }, async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                rig.runner.release();
            });
        } else {
            // The process still runs when the kill answers.
            let kill = tokio::time::timeout(Duration::from_secs(4), rig.manager.kill(&sid));
            kill.await.unwrap().unwrap();
            rig.runner.release();
        }
        // Whatever the turn still reports has come in by then.
        tokio::time::sleep(Duration::from_millis(200)).await;
        rig.manager.session_state(&sid).await.unwrap();

        let log = seq_log(&rig.store, &sid);
        let usage: Vec<u64> = log
            .iter()
            .filter(|(_, e)| matches!(e, Event::Usage(u) if u.cost_usd == Some(5.0)))
            .map(|(seq, _)| *seq)
            .collect();
        let killed = log
            .iter()
            .find(|(_, e)| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1"));
        assert_eq!(usage.len(), 1, "{log:#?}");
        assert!(usage[0] < killed.unwrap().0);
        std::assert_matches!(&log.last().unwrap().1, Event::SessionState(s)
            if s.state == SessionState::Killed);
        let row = root_row(&rig.store, &sid);
        assert!((row.spent_usd - 5.0).abs() < 1e-9);
        // The turn is no place to fork the session at.
        assert_eq!((row.anchors.len(), row.unanchored), (0, usage));
        assert_eq!(engine.specs().len(), 1);
    }
}

#[tokio::test]
async fn a_stopped_agent_keeps_what_its_turn_spent() {
    let engine = ScriptEngine::new(&[parked(&[]), parked(&[usage_line(5.0)])]);
    let rig = rig_of(engine, Duration::from_mins(1));
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_text(&rig.store, &sid, "parked").await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("help"))
        .await
        .unwrap();
    let parked = |e: &Event| matches!(e, Event::AgentText(t) if t.agent_id == "a2");
    wait_until(&rig.store, &sid, |events| events.iter().any(parked)).await;
    rig.manager.stop_agent(&sid, "a1", "a2").await.unwrap();
    let events = wait_until(&rig.store, &sid, |events| !spent(events).is_empty()).await;
    assert_eq!(spent(&events), [("a2", 5.0)]);
    let state = rig.manager.session_state(&sid).await.unwrap();
    assert_eq!(state, SessionState::Running);
    let row = rig.store.read_meta(&sid).unwrap().agents["a2"].clone();
    assert!((row.spent_usd - 5.0).abs() < 1e-9);
}

/// Why the process of an answered turn is being stopped.
#[derive(Debug, Clone, Copy)]
enum Stopped {
    Ceiling,
    /// It outlives the turn its parser declared over.
    Over,
    /// It outlives its stream.
    Eof,
}

/// The first turn gives its answer and is then stopped as the case says.
/// Returns once that is under way, with a transcript of the engine session
/// on disk.
async fn stopping(case: Stopped, schema: Option<Value>) -> (HoldingRig, Arc<ScriptEngine>, String) {
    let answer = |last: &[&str]| {
        let mut script = vec![
            "#ignore-term".to_owned(),
            session_line("es1"),
            usage_line(0.5),
            final_line("the answer"),
        ];
        script.extend(last.iter().map(|line| (*line).to_owned()));
        lines(&script)
    };
    let (first, turn_max_s) = match case {
        Stopped::Ceiling => (parked(&[usage_line(0.5)]), CEILING_S),
        Stopped::Over => {
            let over = record("turn_over", json!(true));
            (answer(&[EXIT_OK, &over, "#sleep 60000"]), 60)
        }
        Stopped::Eof => (answer(&[EXIT_OK, "#hang"]), 60),
    };
    let next = lines(&[session_line("es1"), EXIT_OK.to_owned()]);
    let engine = ScriptEngine::configured("alpha", &[], &[first, next]);
    let (rig, sid) = held(&engine, turn_max_s, schema).await;
    let transcript = rig.store.engine_state_dir(&sid, "alpha").unwrap();
    let transcript = transcript.join(transcript_rel("es1"));
    fs::create_dir_all(transcript.parent().unwrap()).unwrap();
    fs::write(transcript, "{}\n").unwrap();
    rig.runner.terminating().await;
    (rig, engine, sid)
}

/// The transcript of a stopped process can be torn, so a fork cannot start
/// from it.
fn assert_no_native_anchor(rig: &HoldingRig, sid: &str, case: Stopped) {
    let anchors = root_row(&rig.store, sid).anchors;
    let [anchor] = &anchors[..] else {
        panic!("{case:?}: {anchors:?}");
    };
    assert_eq!(anchor.native_session, None, "{case:?}");
    assert_eq!(anchor.path, None, "{case:?}");
}

#[tokio::test]
async fn an_answered_turn_that_is_stopped_leaves_no_native_anchor() {
    let cases = [Stopped::Ceiling, Stopped::Over, Stopped::Eof];
    join_all(cases.map(async |case| {
        let (rig, _, sid) = stopping(case, None).await;
        rig.runner.release();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        assert_no_native_anchor(&rig, &sid, case);
    }))
    .await;
}

/// The interrupt is answered while the process is being stopped. The answer
/// and its cost still count, and neither the end of the session nor the
/// demand of a result follows.
#[tokio::test]
async fn an_interrupt_while_an_answered_turn_is_stopped_wins() {
    let cases = [Stopped::Ceiling, Stopped::Over, Stopped::Eof];
    let schemas = [None, Some(json!({"type": "object"}))];
    let runs = cases.iter().flat_map(|case| {
        let runs = schemas.iter().map(move |schema| (*case, schema.clone()));
        runs.map(async |(case, schema)| interrupted_while_stopped(case, schema).await)
    });
    join_all(runs).await;
}

async fn interrupted_while_stopped(case: Stopped, schema: Option<Value>) {
    let (rig, engine, sid) = stopping(case, schema.clone()).await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    rig.runner.release();

    let events = wait_until(&rig.store, &sid, |events| {
        let resting = |e: &Event| {
            matches!(e, Event::SessionState(s) if s.state != SessionState::Created
                && s.state != SessionState::Running)
        };
        events.iter().any(resting) || engine.specs().len() > 1
    })
    .await;
    assert_eq!(interrupts(&events), ["a1"], "{case:?}, {schema:?}");
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(spent(&events), [("a1", 0.5)]);
    // Nor does the log tell of a turn that ended with its answer.
    assert!(!events.iter().any(|e| matches!(e, Event::Log(_))));
    assert_eq!(engine.specs().len(), 1);
    assert_eq!(root_row(&rig.store, &sid).status, None);
    assert_no_native_anchor(&rig, &sid, case);

    if schema.is_none() {
        // The next turn says nothing, so the answer is still the last.
        send(&rig.manager, &sid, "on").await;
        let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
        let result = events.iter().find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.as_str()),
            _ => None,
        });
        assert_eq!(result, Some("the answer"));
    }
}

fn position(events: &[Event], what: impl Fn(&Event) -> bool) -> usize {
    let at = events.iter().position(what);
    at.unwrap_or_else(|| panic!("not in {events:#?}"))
}

/// A client reads the log up to the terminal state.
#[tokio::test]
async fn what_the_end_of_a_session_cuts_is_logged_before_that_end() {
    for rejected in [false, true] {
        let root = lines(&[
            usage_line(1.0),
            text_line("root"),
            sleep_line(4000),
            EXIT_OK.to_owned(),
        ]);
        let engine = ScriptEngine::new(&[root, parked(&[usage_line(5.0)])]);
        let rig = rig_of(engine, Duration::from_mins(1));
        let mut spec = create_spec("go");
        spec.result_schema = Some(json!({"type": "object"}));
        spec.caps = Some(Caps {
            max_result_retries: 1,
            ..Caps::default()
        });
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_text(&rig.store, &sid, "root").await;
        let (cut, state) = if rejected {
            let result = rig.manager.submit_result(&sid, "a1", json!("no")).await;
            result.unwrap_err();
            (("a1", 1.0), SessionState::Failed)
        } else {
            let spawned = rig.manager.spawn_agent(&sid, "a1", spawn_spec("help"));
            spawned.await.unwrap();
            wait_text(&rig.store, &sid, "parked").await;
            let result = rig.manager.submit_result(&sid, "a1", json!({})).await;
            result.unwrap();
            (("a2", 5.0), SessionState::Completed)
        };
        wait_state(&rig.store, &sid, state).await;
        // Whatever comes late has come by then.
        wait_until(&rig.store, &sid, |events| spent(events).contains(&cut)).await;
        let events = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
        let usage = position(
            &events,
            |e| matches!(e, Event::Usage(u) if u.agent_id == cut.0),
        );
        let finished = position(
            &events,
            |e| matches!(e, Event::AgentFinished(f) if f.agent_id == cut.0),
        );
        let end = position(
            &events,
            |e| matches!(e, Event::SessionState(s) if s.state == state),
        );
        assert!(usage < finished && finished < end, "{events:#?}");
        assert_eq!(spent(&events).iter().filter(|s| **s == cut).count(), 1);
    }
}

/// The end of the session waits for a root turn whose process is being
/// stopped. A question of the root expires meanwhile, and a child goes on.
#[tokio::test]
async fn nothing_else_is_lost_while_the_end_of_a_session_waits() {
    let ask = json!({"id": "q", "prompt": "which?", "async": true});
    let root = parked(&[usage_line(5.0), record("ask", ask)]);
    let child = lines(&[
        text_line("child started"),
        sleep_line(500),
        text_line("child went on"),
        final_line("child done"),
        EXIT_OK.to_owned(),
    ]);
    let engine = ScriptEngine::configured("alpha", &[], &[root, child]);
    let rig = holding_two_engine_rig(&engine, &ScriptEngine::configured("beta", &[], &[]));
    rig.runner.hold_next_spawn();
    let mut spec = two_engine_spec("go", "beta");
    spec.result_schema = Some(json!({"type": "object"}));
    spec.caps = Some(Caps {
        max_result_retries: 1,
        ..Caps::default()
    });
    spec.policies = Some(Policies {
        turn_max_s: CEILING_S,
        question: Some(QuestionPolicy {
            ttl_s: Some(CEILING_S + 1),
            ..QuestionPolicy::default()
        }),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    rig.runner.terminating().await;
    let mut help = spawn_spec("help");
    help.engine = Some("alpha".to_owned());
    rig.manager.spawn_agent(&sid, "a1", help).await.unwrap();
    wait_text(&rig.store, &sid, "child started").await;
    let (rejected, ()) = tokio::join!(rig.manager.submit_result(&sid, "a1", json!("no")), async {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        rig.runner.release();
    });
    rejected.unwrap_err();

    let child_done = |e: &Event| {
        matches!(e, Event::AgentFinished(f)
            if f.agent_id == "a2" && f.status == AgentStatus::Completed)
    };
    let expired = |e: &Event| matches!(e, Event::QuestionExpired(_));
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(child_done) && events.iter().any(expired)
    })
    .await;
    let failed = position(
        &events,
        |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed),
    );
    let went_on = |e: &Event| matches!(e, Event::AgentText(t) if t.text == "child went on");
    position(&events, went_on);
    let usage = position(&events, |e| matches!(e, Event::Usage(_)));
    assert!(usage < failed, "{events:#?}");
    assert_eq!(spent(&events), [("a1", 5.0)]);
}

/// A turn that is stopped at once, for a line over the cap.
fn overlong(cost: f64) -> String {
    lines(&[
        session_line("es1"),
        usage_line(cost),
        "#endless stdout 17000000".to_owned(),
        sleep_line(60_000),
    ])
}

/// A child writes more than the wait for the root's turn sets aside, which
/// ends the wait early.
#[tokio::test]
async fn a_flood_ends_the_wait_for_a_stopped_turn_and_loses_nothing() {
    const LINES: usize = 400;
    let mut child = vec![text_line("child started"), sleep_line(500)];
    child.extend((0..LINES).map(|n| text_line(&format!("line {n}"))));
    child.extend([final_line("child done"), EXIT_OK.to_owned()]);
    let engine = ScriptEngine::configured("alpha", &[], &[overlong(5.0), lines(&child)]);
    let (rig, sid) = held(&engine, 60, Some(json!({"type": "object"}))).await;
    rig.runner.terminating().await;
    let mut help = spawn_spec("help");
    help.engine = Some("alpha".to_owned());
    rig.manager.spawn_agent(&sid, "a1", help).await.unwrap();
    wait_text(&rig.store, &sid, "child started").await;
    let asked = Instant::now();
    let rejected = rig.manager.submit_result(&sid, "a1", json!("no")).await;
    rejected.unwrap_err();
    assert!(asked.elapsed() < Duration::from_secs(5));
    let child_done = |e: &Event| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2");
    let events = wait_until(&rig.store, &sid, |events| events.iter().any(child_done)).await;
    assert_eq!(spent(&events), []);
    rig.runner.release();
    wait_until(&rig.store, &sid, |events| !spent(events).is_empty()).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    let events = common_fake::decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(spent(&events), [("a1", 5.0)]);
    let written: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentText(t) if t.text.starts_with("line ") => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    let expected: Vec<String> = (0..LINES).map(|n| format!("line {n}")).collect();
    assert_eq!(written, expected);
}

/// The child's process was already being stopped when the child was, so it
/// reports only once that is done. What the root's own turn left is stored
/// by then, so a daemon that dies in the wait does not lose it.
#[tokio::test]
async fn a_session_that_completes_waits_for_the_report_of_a_stopped_child() {
    let root = lines(&[
        text_line("root started"),
        sleep_line(4000),
        text_line("root ends"),
        usage_line(1.0),
        final_line("the answer"),
        EXIT_OK.to_owned(),
    ]);
    let engine = ScriptEngine::configured("alpha", &[], &[root, overlong(5.0)]);
    let rig = holding_two_engine_rig(&engine, &ScriptEngine::configured("beta", &[], &[]));
    let spec = two_engine_spec("go", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "root started").await;
    rig.runner.hold_next_spawn();
    let mut help = spawn_spec("help");
    help.engine = Some("alpha".to_owned());
    rig.manager.spawn_agent(&sid, "a1", help).await.unwrap();
    rig.runner.terminating().await;
    rig.manager.stop_agent(&sid, "a1", "a2").await.unwrap();
    wait_text(&rig.store, &sid, "root ends").await;
    let row = wait_root_row(&rig.store, &sid, |row| row.spent_usd > 0.0).await;
    assert_eq!(row.status, None, "stored only after the wait");
    assert!((row.spent_usd - 1.0).abs() < 1e-9);
    assert_eq!(row.anchors.len(), 1);
    assert!(row.input_turn.unwrap().completed);
    rig.runner.release();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(spent(&events), [("a1", 1.0), ("a2", 5.0)]);
    let usage = position(
        &events,
        |e| matches!(e, Event::Usage(u) if u.agent_id == "a2"),
    );
    let completed = position(
        &events,
        |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed),
    );
    assert!(usage < completed);
}

/// Both arrive while the process is being stopped, whether the turn then
/// completes or dies.
#[tokio::test]
async fn a_steer_and_a_send_at_the_ceiling_go_out_once_and_in_order() {
    for answered in [true, false] {
        let first = if answered {
            parked(&[])
        } else {
            lines(&[session_line("es1"), sleep_line(30_000)])
        };
        let engine = ScriptEngine::configured("alpha", &[], &[first, done("one"), done("two")])
            .with_steer_advert(SteerAdvert {
                main: Some(SteerClass::Injected),
                native: None,
            });
        let (rig, sid) = held(&engine, CEILING_S, None).await;
        rig.runner.terminating().await;
        let steered = rig.manager.steer(&sid, None, "the steer", false).await;
        assert_eq!(steered.unwrap().delivery, Delivery::Injected);
        send(&rig.manager, &sid, "the send").await;
        rig.runner.release();
        wait_state(&rig.store, &sid, SessionState::Completed).await;

        let prompts: Vec<String> = engine.specs().iter().map(|s| s.prompt.clone()).collect();
        // A turn that died is continued first.
        assert_eq!(prompts.len(), if answered { 2 } else { 3 }, "{prompts:?}");
        assert_eq!(prompts.last().unwrap(), "the steer\n\nthe send");
        let texts = prompts.concat();
        assert_eq!(texts.matches("the steer").count(), 1, "{prompts:?}");
        assert_eq!(texts.matches("the send").count(), 1, "{prompts:?}");
    }
}
