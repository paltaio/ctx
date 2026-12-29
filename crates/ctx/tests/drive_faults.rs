//! End-to-end fault coverage per engine drive: mid-prompt EOF, work left at
//! turn end, single-settle interrupts, and late-steer delivery races.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::{SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, PendingResolution};
use ctx::store::Store;
use ctx::wire::{
    AgentStatus, ContextBudget, ContextBudgetPolicy, Delivery, EngineDeathPolicy, Event, Policies,
    QuestionPolicy, SessionState, TaskPhase,
};
use serde_json::{Value, json};

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_process;

use common_antigravity as agy;
use common_fake::{
    Rig, ScriptEngine, create_spec, gate_line, interrupts, lines, rig_with, sleep_line, wait_state,
    wait_text, wait_until,
};
use common_process::{assert_gone, listed};

async fn wait_completed_within(rig: &Rig, sid: &str, timeout: Duration) -> Vec<Event> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let events: Vec<Event> = rig
            .store
            .events_after(sid, 0)
            .unwrap()
            .into_iter()
            .map(|frame| Event::decode(&frame.r#type, &frame.data).unwrap())
            .collect();
        let mut states = events.iter().filter_map(|e| match e {
            Event::SessionState(s) => Some(s.state),
            _ => None,
        });
        if states.clone().any(|s| s == SessionState::Completed)
            && states.next_back() == Some(rig.store.read_meta(sid).unwrap().state)
        {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for completed state; got: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn no_retry_policies(turn_max_s: u64) -> Policies {
    Policies {
        turn_max_s,
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    }
}

fn app_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::app_server(scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: Some(SteerClass::Injected),
    })
}

fn claude_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::claude_parsed(200_000, scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Queued),
        native: None,
    })
}

fn grok_acp_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::grok_acp(scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
}

fn opencode_acp_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::opencode_acp(scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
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

fn opencode_acp_resume_handshake(sid: &str) -> Vec<String> {
    vec![
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        "#await session/resume 2".to_owned(),
        r#"{"jsonrpc":"2.0","id":2,"result":{"configOptions":[]}}"#.to_owned(),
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

fn opencode_acp_text(sid: &str, text: &str) -> String {
    opencode_acp_msg(sid, "m1", text)
}

fn opencode_acp_msg(sid: &str, msg_id: &str, text: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"{msg_id}","content":{{"type":"text","text":"{text}"}}}}}}}}"#
    )
}

/// Emits one message chunk and starts the next message id so the first
/// message flushes as a persisted final `AgentText` for `wait_text`.
fn opencode_acp_visible(sid: &str, text: &str) -> [String; 2] {
    [
        opencode_acp_msg(sid, "m1", text),
        opencode_acp_msg(sid, "m2", ""),
    ]
}

fn opencode_acp_usage(sid: &str, used: u64, cost: f64) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":{used},"size":1047576,"cost":{{"amount":{cost},"currency":"USD"}}}}}}}}"#
    )
}

fn opencode_acp_settle_tail(probe_id: u64, query_id: u64, dropped: u64) -> Vec<String> {
    vec![
        format!("#await _session/steering {probe_id}"),
        format!(
            r#"{{"jsonrpc":"2.0","id":{probe_id},"result":{{"outcome":"promptRequired","reason":"noRunningTurn"}}}}"#
        ),
        format!("#await session/prompt {query_id}"),
        format!(
            r#"{{"jsonrpc":"2.0","id":{query_id},"error":{{"code":-32603,"message":"Internal error: {{\"queued\":0,\"owed\":0,\"dropped\":{dropped}}}","data":{{"service":"command","errorName":"CommandExecutionError"}}}}}}"#
        ),
        "#drain".to_owned(),
    ]
}

const GROK_SID: &str = "01a2ab20-0000-7000-8000-000000000001";

fn grok_handshake() -> Vec<String> {
    vec![
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        "#await session/new 2".to_owned(),
        format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{GROK_SID}"}}}}"#),
        "#await session/prompt 4".to_owned(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"p-1","runningText":"work","runningKind":"prompt"}}}}"#
        ),
    ]
}

fn grok_text(text: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"{text}"}}}}}}}}"#
    )
}

fn grok_turn_completed(prompt_id: &str, input: u64, cached: u64, output: u64) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"turn_completed","prompt_id":"{prompt_id}","stop_reason":"end_turn","usage":{{"inputTokens":{input},"outputTokens":{output},"cachedReadTokens":{cached},"costUsdTicks":10000000}}}}}}}}"#
    )
}

fn grok_prompt_result(input: u64, cached: u64, output: u64) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":4,"result":{{"stopReason":"end_turn","_meta":{{"sessionId":"{GROK_SID}","promptId":"p-1","inputTokens":{input},"usage":{{"inputTokens":{input},"outputTokens":{output},"cachedReadTokens":{cached},"costUsdTicks":10000000}}}}}}}}"#
    )
}

const CLAUDE_SESSION: &str = "01a2ab20-0000-7000-8000-000000000001";

fn claude_init() -> String {
    format!(
        r#"{{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"{CLAUDE_SESSION}"}}"#
    )
}

fn claude_text(id: &str, text: &str) -> String {
    format!(
        r#"{{"type":"assistant","message":{{"id":"{id}","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{{"type":"text","text":"{text}"}}]}}}}"#
    )
}

fn claude_message_start(id: &str, input: u64, created: u64, read: u64) -> String {
    format!(
        r#"{{"type":"stream_event","parent_tool_use_id":null,"event":{{"type":"message_start","message":{{"id":"{id}","model":"claude-haiku-4-5-20251001","role":"assistant","content":[],"usage":{{"input_tokens":{input},"cache_creation_input_tokens":{created},"cache_read_input_tokens":{read},"output_tokens":1}}}}}}}}"#
    )
}

fn claude_message_delta(stop_reason: &str, output: u64) -> String {
    format!(
        r#"{{"type":"stream_event","parent_tool_use_id":null,"event":{{"type":"message_delta","delta":{{"stop_reason":"{stop_reason}"}},"usage":{{"output_tokens":{output}}}}}}}"#
    )
}

fn claude_result(text: &str, input: u64, cached: u64, output: u64) -> String {
    let uncached = input.saturating_sub(cached);
    format!(
        r#"{{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"{text}","session_id":"{CLAUDE_SESSION}","total_cost_usd":0.01,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":{uncached},"outputTokens":{output},"cacheReadInputTokens":{cached},"cacheCreationInputTokens":0,"contextWindow":200000}}}}}}"#
    )
}

fn rig_for(engine: Arc<ScriptEngine>) -> Rig {
    rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
}

fn handshake() -> Vec<String> {
    vec![
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        "#await turn/start 3".to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
    ]
}

fn infos(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) if l.level == "info" => Some(l.message.as_str()),
            _ => None,
        })
        .collect()
}

fn root_usage(events: &[Event]) -> Vec<(u64, Option<u64>, u64)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Usage(u) if u.agent_id == "a1" => {
                Some((u.input_tokens, u.cached_input_tokens, u.output_tokens))
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn acp_eof_mid_prompt_is_a_death() {
    let cases = [
        (
            "codex app-server eof during handshake",
            lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
            ]),
        ),
        ("codex app-server eof mid-turn after answer text", {
            let mut s = handshake();
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"partial"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            lines(&s)
        }),
        ("codex app-server eof while waiting for a live child", {
            let mut s = handshake();
            s.extend([
                    r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                    r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
                    r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                    r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
                ]);
            lines(&s)
        }),
        ("codex app-server eof mid-nudge after child completed", {
            let mut s = handshake();
            s.extend([
                    r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                    r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
                    r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                    r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
                    r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
                    "#await turn/start 2000001".to_owned(),
                ]);
            lines(&s)
        }),
    ];

    for (name, script) in cases {
        let rig = rig_for(app_engine(&[script]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(60));
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(
            events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "{name}: expected engine death, got {events:#?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1" && f.status == AgentStatus::Completed)),
            "{name}: EOF mid-prompt must never complete"
        );
    }

    grok_acp_eof_mid_prompt_is_a_death().await;
    opencode_acp_eof_mid_prompt_is_a_death().await;
    antigravity_eof_mid_prompt_is_a_death().await;
}

async fn antigravity_eof_mid_prompt_is_a_death() {
    let after = |parts: &[&[String]]| lines(&[&agy::handshake()[..], &parts.concat()].concat());
    let cases = [
        ("mid handshake", lines(&agy::handshake()[..3])),
        ("before any text", after(&[])),
        ("mid answer", after(&[&[agy::text(1, "partial")]])),
        (
            "mid wait",
            after(&[&agy::subagent("s1"), &agy::answer(1, "waiting on it")]),
        ),
        ("after an answer", after(&[&agy::answer(1, "all but over")])),
        ("mid tool", after(&[&[agy::command("c1", 5000)]])),
        ("after an error", after(&[&[agy::failure(1, "boom")]])),
    ];
    for (name, script) in cases {
        let rig = rig_for(ScriptEngine::antigravity_acp(&[script]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(60));
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(
            events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "antigravity acp {name}: expected EngineDied, got {events:#?}"
        );
        assert!(
            !events.iter().any(
                |e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::Completed)
            ),
            "antigravity acp {name}: EOF must never complete: {events:#?}"
        );
    }
}

async fn opencode_acp_eof_mid_prompt_is_a_death() {
    let sid = "ses_oc_eof_1";
    let cases = [
        (
            "eof mid handshake",
            vec![
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                "#exit 0".to_owned(),
            ],
        ),
        ("eof mid prompt", {
            let mut s = opencode_acp_handshake(sid);
            s.push(opencode_acp_text(sid, "partial answer"));
            s.push("#exit 0".to_owned());
            s
        }),
        ("eof mid background wait", {
            let mut s = opencode_acp_handshake(sid);
            s.push(format!(
                    r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_eof","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#
                ));
            s.push(opencode_acp_text(sid, "waiting on kid"));
            s.push("#exit 0".to_owned());
            s
        }),
        ("eof mid settle", {
            let mut s = opencode_acp_handshake(sid);
            s.push(opencode_acp_text(sid, "answered before settle eof"));
            s.push(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned());
            s.push("#await _session/steering 100".to_owned());
            s.push("#exit 0".to_owned());
            s
        }),
    ];
    for (name, script) in cases {
        let rig = rig_for(opencode_acp_engine(&[lines(&script)]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(60));
        let session_id = rig.manager.create_session(spec).await.unwrap();
        let events = wait_state(&rig.store, &session_id, SessionState::Failed).await;
        assert!(
            events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "opencode acp {name}: expected EngineDied, got {events:#?}"
        );
        assert!(
            !events.iter().any(
                |e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::Completed)
            ),
            "opencode acp {name}: EOF mid-turn must never complete: {events:#?}"
        );
    }
}

async fn grok_acp_eof_mid_prompt_is_a_death() {
    let grok_cases = [
        (
            "grok acp eof during handshake",
            lines(&[r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#]),
        ),
        ("grok acp eof mid-turn after answer text", {
            let mut s = grok_handshake();
            s.push(grok_text("partial"));
            lines(&s)
        }),
        ("grok acp eof while waiting for a live child", {
            let mut s = grok_handshake();
            s.extend([
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
                grok_text("waiting"),
                grok_turn_completed("p-1", 1000, 250, 20),
                grok_prompt_result(1000, 250, 20),
            ]);
            lines(&s)
        }),
        ("grok acp eof mid-wake after child completed", {
            let mut s = grok_handshake();
            s.extend([
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
                grok_text("waiting"),
                grok_turn_completed("p-1", 1000, 250, 20),
                grok_prompt_result(1000, 250, 20),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":50,"tokens_used":50,"output":"kid done","will_wake":true}}}}}}"#),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#),
                grok_text("partial wake"),
            ]);
            lines(&s)
        }),
    ];

    for (name, script) in grok_cases {
        let rig = rig_for(grok_acp_engine(&[script]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(60));
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(
            events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "{name}: expected engine death, got {events:#?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1" && f.status == AgentStatus::Completed)),
            "{name}: EOF mid-prompt must never complete"
        );
    }
}

async fn background_wait_and_nudge() {
    let mut s = handshake();
    s.extend([
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"initial"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":2100,"inputTokens":2000,"cachedInputTokens":800,"outputTokens":100},"last":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"modelContextWindow":258400}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        sleep_line(150),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"mk-1","text":"kid done"},"threadId":"ch-1","turnId":"ct-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        "#await turn/start 2000001".to_owned(),
        r#"{"id":2000001,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"final with kid"},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned(),
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-2","tokenUsage":{"total":{"totalTokens":3150,"inputTokens":3000,"cachedInputTokens":1200,"outputTokens":150},"last":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"modelContextWindow":258400}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&s)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "all inside one ctx turn");
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("final with kid"));
    assert_eq!(root_usage(&events), vec![(3000, Some(1200), 150)]);
}

async fn background_ceiling_completes_with_usage_and_cleans_tree() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut s = handshake();
    s.extend([
        format!("#child {} ignore-term hold", pids.display()),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"parent answer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"last":{"totalTokens":1050,"inputTokens":1000,"cachedInputTokens":400,"outputTokens":50},"modelContextWindow":258400}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let rig = rig_for(app_engine(&[lines(&s)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("parent answer"));
    assert_eq!(root_usage(&events), vec![(1000, Some(400), 50)]);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f) if f.agent_id == "a2" && f.status == AgentStatus::Orphaned
    )));
    assert_gone(&procs).await;
}

async fn open_commands_end_with_log_and_tree_cleanup() {
    for app in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let script = if app {
            let mut s = handshake();
            s.extend([
                format!("#child {} ignore-term", pids.display()),
                gate_line("finish"),
                r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"c1","command":"sleep 60","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"c2","command":"sleep 90","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
                "#drain".to_owned(),
            ]);
            lines(&s)
        } else {
            lines(&[
                r#"{"type":"thread.started","thread_id":"th-1"}"#.to_owned(),
                r#"{"type":"turn.started"}"#.to_owned(),
                r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"sleep 60","status":"in_progress"}}"#.to_owned(),
                r#"{"type":"item.started","item":{"id":"item_2","type":"command_execution","command":"sleep 90","status":"in_progress"}}"#.to_owned(),
                r#"{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"done"}}"#.to_owned(),
                r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#.to_owned(),
            ])
        };
        let engine = if app {
            app_engine(&[script])
        } else {
            ScriptEngine::codex_parsed(&[script])
        };
        let rig = rig_for(engine);
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = if app {
            let procs = listed(&pids, 1).await;
            rig.runner.open_gate("finish");
            Some(procs)
        } else {
            None
        };
        let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
        let info_logs = infos(&events);
        assert!(
            info_logs
                .iter()
                .any(|m| m.contains("commands stopped with it: 2")),
            "app={app}: expected stopped_commands info log, got {info_logs:?}"
        );
        if let Some(procs) = procs {
            assert_gone(&procs).await;
        }
    }
}

async fn claude_background_agent_waits_and_wakes() {
    let script = lines(&[
        claude_init(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        claude_text("m-1", "initial"),
        sleep_line(150),
        r#"{"type":"system","subtype":"task_updated","task_id":"ag-1","patch":{"status":"completed"}}"#.to_owned(),
        r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"kid done"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
        claude_init(),
        claude_text("m-2", "final with kid"),
        claude_result("initial", 3000, 1200, 150),
        claude_result("final with kid", 3000, 1200, 150),
    ]);
    let rig = rig_for(claude_engine(&[script]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "all inside one ctx turn");
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("final with kid"));
    assert_eq!(root_usage(&events), vec![(3000, Some(1200), 150)]);
}

async fn claude_background_shell_settles_at_five_seconds_and_cleans_tree() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let script = lines(&[
        format!("#child {} ignore-term hold", pids.display()),
        claude_init(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_b1","name":"Bash","input":{"command":"sleep 300","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash","description":"dev server"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_b1","description":"dev server"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_b1","content":"started"}]},"tool_use_result":{"backgroundTaskId":"sh-1"}}"#.to_owned(),
        claude_text("m-1", "server running"),
        claude_result("server running", 1000, 400, 50),
        sleep_line(30_000),
    ]);
    let rig = rig_for(claude_engine(&[script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(60));
    let started = tokio::time::Instant::now();
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(9),
        "5s shell deadline must terminate immediately without waiting out exit grace (elapsed {elapsed:?})"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("server running"));
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "dev server settle must not emit engine.died: {events:#?}"
    );
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 1")),
        "expected stopped_commands info log, got {info_logs:?}"
    );
    assert_eq!(root_usage(&events), vec![(1000, Some(400), 50)]);
    assert_gone(&procs).await;
}

async fn claude_background_shell_kills_before_delayed_wake_turn() {
    let dir = tempfile::tempdir().unwrap();
    let wake_marker = dir.path().join("woke");
    let script = lines(&[
        claude_init(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_b1","name":"Bash","input":{"command":"sleep 6","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash","description":"short bg"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_b1","description":"short bg"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_b1","content":"started"}]},"tool_use_result":{"backgroundTaskId":"sh-1"}}"#.to_owned(),
        claude_text("m-1", "server running"),
        claude_result("server running", 1000, 400, 50),
        sleep_line(6_000),
        format!("#pid {}", wake_marker.display()),
        claude_text("m-2", "unread wake"),
        claude_result("unread wake", 2000, 800, 100),
    ]);
    let rig = rig_for(claude_engine(&[script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(60));
    let started = tokio::time::Instant::now();
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(9),
        "5s shell deadline must settle promptly without exit grace (elapsed {elapsed:?})"
    );
    assert!(
        !wake_marker.exists(),
        "process stayed alive past 5s deadline and ran an unread wake turn at 6s"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("server running"));
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 1")),
        "expected stopped_commands info log, got {info_logs:?}"
    );
}

async fn claude_background_ceiling_completes_with_usage_and_cleans_tree() {
    // Pre-result local_agent wait hitting turn_max_s completes with the root's
    // answer, marks the child orphaned, and cleans the process tree.
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let agent_script = lines(&[
        format!("#child {} ignore-term hold", pids.display()),
        claude_init(),
        claude_message_start("m-0", 10, 300, 700),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}],"usage":{"input_tokens":10,"cache_creation_input_tokens":300,"cache_read_input_tokens":700,"output_tokens":1}}}"#.to_owned(),
        claude_message_delta("tool_use", 40),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        r#"{"type":"assistant","parent_tool_use_id":"toolu_a1","message":{"id":"k-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"on it"}],"usage":{"input_tokens":500,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":5}}}"#.to_owned(),
        claude_message_start("m-1", 20, 0, 1000),
        claude_text("m-1", "parent answer"),
        claude_message_delta("end_turn", 60),
        sleep_line(30_000),
    ]);
    let rig = rig_for(claude_engine(&[agent_script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("parent answer"));
    // No `result` arrived, so the usage is what the messages of the root and
    // of the child streamed, and carries no cost.
    let usage: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Usage(u) => Some((
                u.input_tokens,
                u.cached_input_tokens,
                u.output_tokens,
                u.cost_usd,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(usage, vec![(2530, Some(1700), 105, None)]);
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "pre-result agent ceiling must not emit engine.died: {events:#?}"
    );
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f) if f.agent_id == "a2" && f.status == AgentStatus::Orphaned
    )));
    assert_gone(&procs).await;

    // Post-result engine-moved local_bash wait hitting turn_max_s completes
    // with reported usage, stopped command count, and tree cleanup.
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let moved_script = lines(&[
        format!("#child {} ignore-term hold", pids.display()),
        claude_init(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_b1","name":"Bash","input":{"command":"sleep 300"}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"sh-1","task_type":"local_bash","description":"long build"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"sh-1","task_type":"local_bash","is_backgrounded":true,"tool_use_id":"toolu_b1","description":"long build"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_b1","content":"moved to background"}]}}"#.to_owned(),
        claude_text("m-1", "build running"),
        claude_result("build running", 1000, 400, 50),
        sleep_line(30_000),
    ]);
    let rig = rig_for(claude_engine(&[moved_script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("build running"));
    assert_eq!(root_usage(&events), vec![(1000, Some(400), 50)]);
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 1")),
        "expected stopped_commands info log, got {info_logs:?}"
    );
    assert_gone(&procs).await;
}

async fn grok_exec_background_commands_end_with_log_and_tree_cleanup() {
    let script = lines(&[
        r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#.to_owned(),
        r#"{"type":"tool_call","toolCallId":"call-1","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 60","description":"bg1","block_until_ms":0},"content":[],"locations":[]}"#.to_owned(),
        r#"{"type":"tool_call_update","toolCallId":"call-1","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-1 started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-1","task_type":"bash","status":"running","command":"sleep 60"},"locations":[]}"#.to_owned(),
        r#"{"type":"tool_call","toolCallId":"call-2","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 90","description":"bg2","block_until_ms":0},"content":[],"locations":[]}"#.to_owned(),
        r#"{"type":"tool_call_update","toolCallId":"call-2","status":"completed","content":[{"type":"content","content":{"type":"text","text":"Background task task-2 started"}}],"rawOutput":{"type":"BackgroundTaskStarted","task_id":"task-2","task_type":"bash","status":"running","command":"sleep 90"},"locations":[]}"#.to_owned(),
        r#"{"type":"text","data":"turn one over"}"#.to_owned(),
        r#"{"type":"end","stopReason":"end_turn","sessionId":"01a2ab20-0000-7000-8000-000000000001","usage":{"input_tokens":750,"cache_read_input_tokens":250,"cache_creation_input_tokens":0,"output_tokens":20},"total_cost_usd":0.001}"#.to_owned(),
    ]);
    let rig = rig_for(ScriptEngine::grok_parsed(&[script]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("turn one over"));
    assert_eq!(root_usage(&events), vec![(1000, Some(250), 20)]);
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 2")),
        "grok exec: expected stopped_commands info log, got {info_logs:?}"
    );
}

async fn grok_acp_background_child_waits_and_wakes() {
    let mut s = grok_handshake();
    s.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
        grok_text("initial"),
        grok_turn_completed("p-1", 2000, 500, 40),
        grok_prompt_result(2000, 500, 40),
        sleep_line(150),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":150,"tokens_used":100,"output":"kid done","will_wake":true}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#),
        grok_text("final with kid"),
        grok_turn_completed("subagent-completed-kid-1", 1000, 250, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&s)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "all inside one ctx turn");
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("final with kid"));
    assert_eq!(root_usage(&events), vec![(3000, Some(750), 60)]);
}

async fn grok_acp_requested_command_settles_at_five_seconds_and_cleans_tree() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut s = grok_handshake();
    s.extend([
        format!("#child {} ignore-term hold", pids.display()),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"task_backgrounded","tool_call_id":"call-1","task_id":"sh-1","command":"sleep 300","cwd":"/workspace","background_reason":"requested"}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"background_tasks","tasks":[{{"task_id":"sh-1","command":"sleep 300","status":"running"}}]}}}}"#),
        grok_text("server running"),
        grok_turn_completed("p-1", 1000, 250, 20),
        grok_prompt_result(1000, 250, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&s)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(60));
    let started = tokio::time::Instant::now();
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(4) && elapsed < Duration::from_secs(12),
        "5s requested shell deadline should settle around 5s (elapsed {elapsed:?})"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("server running"));
    assert_eq!(root_usage(&events), vec![(1000, Some(250), 20)]);
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 1")),
        "grok acp requested: expected stopped_commands info log, got {info_logs:?}"
    );
    assert_gone(&procs).await;
}

async fn grok_acp_timeout_and_mixed_commands_and_ceiling() {
    // Mixed requested + timeout command uses 600s, so a 1s ceiling cuts the
    // wait, completes with usage + stopped_commands = 2, and cleans the tree.
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut s = grok_handshake();
    s.extend([
        format!("#child {} ignore-term hold", pids.display()),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"task_backgrounded","tool_call_id":"call-1","task_id":"sh-req","command":"sleep 300","cwd":"/workspace","background_reason":"requested"}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/task_backgrounded","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"task_backgrounded","tool_call_id":"call-2","task_id":"sh-to","command":"sleep 300","cwd":"/workspace","background_reason":"timeout"}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"background_tasks","tasks":[{{"task_id":"sh-req","command":"sleep 300","status":"running"}},{{"task_id":"sh-to","command":"sleep 300","status":"running"}}]}}}}"#),
        grok_text("builds running"),
        grok_turn_completed("p-1", 1000, 250, 20),
        grok_prompt_result(1000, 250, 20),
        sleep_line(30_000),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&s)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("builds running"));
    assert_eq!(root_usage(&events), vec![(1000, Some(250), 20)]);
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 2")),
        "grok acp mixed ceiling: expected stopped_commands = 2, got {info_logs:?}"
    );
    assert_gone(&procs).await;
}

async fn opencode_run_background_work_and_ceiling() {
    // Subagent wake inside one opencode run turn completes with the wake
    // answer and summed usage.
    let wake_script = lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc1","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        r#"{"type":"tool_use","timestamp":2,"sessionID":"ses_oc1","part":{"id":"call_1","type":"tool","tool":"subagent","state":{"status":"completed","input":{"agent":"general","description":"kid","prompt":"echo hi"},"output":"launched","metadata":{"metadata":{"status":"running"}}}}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_oc1","part":{"id":"prt_2","type":"step-finish","reason":"tool-calls","cost":0.0001,"tokens":{"input":1000,"output":20,"reasoning":0,"cache":{"read":200,"write":0}}}}"#.to_owned(),
        r#"{"type":"step_start","timestamp":4,"sessionID":"ses_oc1","part":{"id":"prt_3","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":5,"sessionID":"ses_oc1","part":{"id":"prt_4","type":"text","text":"initial"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":6,"sessionID":"ses_oc1","part":{"id":"prt_5","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":1000,"output":20,"reasoning":0,"cache":{"read":200,"write":0}}}}"#.to_owned(),
        r#"{"type":"background_wait","timestamp":7,"sessionID":"ses_oc1","jobs":[{"id":"ses_kid","kind":"subagent","title":"kid"}]}"#.to_owned(),
        sleep_line(150),
        r#"{"type":"step_start","timestamp":8,"sessionID":"ses_oc1","part":{"id":"prt_6","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":9,"sessionID":"ses_oc1","part":{"id":"prt_7","type":"text","text":"final with kid"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":10,"sessionID":"ses_oc1","part":{"id":"prt_8","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":1000,"output":20,"reasoning":0,"cache":{"read":200,"write":0}}}}"#.to_owned(),
    ]);
    let rig = rig_for(ScriptEngine::opencode_parsed(&[wake_script]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "all inside one ctx turn");
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("final with kid"));
    assert_eq!(root_usage(&events), vec![(3600, Some(600), 60)]);

    // Turn ceiling during background_wait completes with the root answer,
    // reports usage, and tears down stubborn descendants holding pipes open.
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let ceiling_script = lines(&[
        format!("#child {} ignore-term hold", pids.display()),
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc2","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        r#"{"type":"text","timestamp":2,"sessionID":"ses_oc2","part":{"id":"prt_2","type":"text","text":"parent answer"}}"#.to_owned(),
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_oc2","part":{"id":"prt_3","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":800,"output":50,"reasoning":0,"cache":{"read":200,"write":0}}}}"#.to_owned(),
        r#"{"type":"background_wait","timestamp":4,"sessionID":"ses_oc2","jobs":[{"id":"sh_1","kind":"shell","title":"sleep 300"}]}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let rig = rig_for(ScriptEngine::opencode_parsed(&[ceiling_script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("parent answer"));
    assert_eq!(root_usage(&events), vec![(1000, Some(200), 50)]);
    let info_logs = infos(&events);
    assert!(
        info_logs
            .iter()
            .any(|m| m.contains("commands stopped with it: 1")),
        "opencode run: expected one stopped command, got {info_logs:?}"
    );
    assert_gone(&procs).await;
}

/// The engine can print `background_wait` ahead of the answer it follows.
/// The ceiling still counts its shell, until a later step shows that the
/// model went on.
async fn opencode_run_ceiling_counts_a_wait_printed_early() {
    let answered = [
        r#"{"type":"step_start","timestamp":7687,"sessionID":"ses_oc3","part":{"type":"step-start"}}"#,
        r#"{"type":"tool_use","timestamp":8082,"sessionID":"ses_oc3","part":{"id":"call_1","type":"tool","tool":"shell","state":{"status":"completed","input":{"command":"sleep 300"},"output":"moved","metadata":{"metadata":{"status":"running"}}}}}"#,
        r#"{"type":"step_finish","timestamp":8087,"sessionID":"ses_oc3","part":{"type":"step-finish","reason":"tool-calls","tokens":{"input":10,"output":2}}}"#,
        r#"{"type":"background_wait","timestamp":8240,"sessionID":"ses_oc3","jobs":[{"id":"sh_1","kind":"shell","title":"sleep 300"}]}"#,
        r#"{"type":"step_start","timestamp":8198,"sessionID":"ses_oc3","part":{"type":"step-start"}}"#,
        r#"{"type":"text","timestamp":8210,"sessionID":"ses_oc3","part":{"type":"text","text":"started"}}"#,
        r#"{"type":"step_finish","timestamp":8215,"sessionID":"ses_oc3","part":{"type":"step-finish","reason":"stop","tokens":{"input":10,"output":2}}}"#,
    ];
    let woken = [
        r#"{"type":"step_start","timestamp":10130,"sessionID":"ses_oc3","part":{"type":"step-start"}}"#,
        r#"{"type":"text","timestamp":10142,"sessionID":"ses_oc3","part":{"type":"text","text":"finished"}}"#,
        r#"{"type":"step_finish","timestamp":10152,"sessionID":"ses_oc3","part":{"type":"step-finish","reason":"stop","tokens":{"input":10,"output":2}}}"#,
    ];
    for (wake, answer, stopped) in [(&[][..], "started", 1), (&woken[..], "finished", 0)] {
        let mut script: Vec<String> = answered.iter().chain(wake).map(|&l| l.to_owned()).collect();
        script.push(sleep_line(30_000));
        let rig = rig_for(ScriptEngine::opencode_parsed(&[lines(&script)]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(1));
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_completed_within(&rig, &sid, Duration::from_secs(20)).await;
        let result = events.iter().find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.as_str()),
            _ => None,
        });
        assert_eq!(result, Some(answer));
        let info_logs = infos(&events);
        let expected = format!("commands stopped with it: {stopped}");
        assert!(
            info_logs.iter().any(|m| m.contains(&expected)),
            "{answer}: expected {expected:?}, got {info_logs:?}"
        );
    }
}

async fn opencode_acp_background_work_and_ceiling() {
    let sid = "ses_oc_bg_1";

    // 1. Background child waits and wakes in the same prompt, settling once.
    let mut child_wake = opencode_acp_handshake(sid);
    child_wake.extend([
        format!(
            r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_bg","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"created"}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_bg","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#
        ),
        opencode_acp_msg(sid, "m1", "waiting"),
        format!(
            r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_bg","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"completed"}}}}"#
        ),
        opencode_acp_msg(sid, "m2", "child finished"),
        opencode_acp_usage(sid, 1200, 0.03),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":900,"outputTokens":50,"cachedReadTokens":100,"totalTokens":1050}}}"#.to_owned(),
    ]);
    child_wake.extend(opencode_acp_settle_tail(100, 101, 0));
    let rig = rig_for(opencode_acp_engine(&[lines(&child_wake)]));
    let session_id = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_completed_within(&rig, &session_id, Duration::from_secs(20)).await;
    assert_eq!(
        events.iter().find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.as_str()),
            _ => None,
        }),
        Some("child finished")
    );
    assert_eq!(root_usage(&events), vec![(1000, Some(100), 50)]);

    // 2. Endless shell dropped by plugin (dropped: 1) stops stubborn tree and logs count.
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut dropped = opencode_acp_handshake(sid);
    dropped.extend([
        format!("#child {} ignore-term hold", pids.display()),
        sleep_line(500),
        opencode_acp_text(sid, "server started"),
        opencode_acp_usage(sid, 500, 0.01),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":400,"outputTokens":20,"totalTokens":420}}}"#.to_owned(),
    ]);
    dropped.extend(opencode_acp_settle_tail(100, 101, 1));
    let rig = rig_for(opencode_acp_engine(&[lines(&dropped)]));
    let session_id = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &session_id, Duration::from_secs(20)).await;
    assert!(
        infos(&events)
            .iter()
            .any(|msg| msg.contains("commands stopped with it: 1")),
        "expected dropped command info log: {:?}",
        infos(&events)
    );
    assert_gone(&procs).await;

    // 3. Turn ceiling while answer_waiting() writes session/cancel, captures usage in 2 s grace,
    //    keeps completed outcome, and tears down the stubborn process tree.
    let dir2 = tempfile::tempdir().unwrap();
    let pids2 = dir2.path().join("pids");
    let mut ceiling = opencode_acp_handshake(sid);
    ceiling.extend([
        format!("#child {} ignore-term hold", pids2.display()),
        format!(
            r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_ceil","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#
        ),
        opencode_acp_text(sid, "parent answer"),
        "#await session/cancel".to_owned(),
        opencode_acp_usage(sid, 1100, 0.04),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":800,"outputTokens":50,"cachedReadTokens":200,"totalTokens":1050}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(opencode_acp_engine(&[lines(&ceiling)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let session_id = rig.manager.create_session(spec).await.unwrap();
    let procs2 = listed(&pids2, 1).await;
    let events = wait_completed_within(&rig, &session_id, Duration::from_secs(20)).await;
    assert_eq!(
        events.iter().find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.as_str()),
            _ => None,
        }),
        Some("parent answer")
    );
    assert_eq!(root_usage(&events), vec![(1000, Some(200), 50)]);
    assert_gone(&procs2).await;
}

/// The ceiling cuts the wait for two shells the engine moved to the
/// background, before the plugin could count them.
async fn opencode_acp_ceiling_counts_moved_shells() {
    let sid = "ses_oc_bg_2";
    let mut moved = opencode_acp_handshake(sid);
    for call in ["c1", "c2"] {
        moved.extend([
            format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"{call}","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#),
            format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"{call}","status":"completed","content":[],"rawOutput":{{"metadata":{{"status":"running","shellID":"sh_{call}","pid":99}}}}}}}}}}"#),
        ]);
    }
    moved.extend([
        opencode_acp_text(sid, "builds running"),
        "#await session/cancel".to_owned(),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"cancelled","usage":{"inputTokens":800,"outputTokens":50,"totalTokens":850}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(opencode_acp_engine(&[lines(&moved)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(1));
    let session_id = rig.manager.create_session(spec).await.unwrap();
    let events = wait_completed_within(&rig, &session_id, Duration::from_secs(20)).await;
    assert!(
        infos(&events)
            .iter()
            .any(|msg| msg.contains("commands stopped with it: 2")),
        "expected both moved shells in the info log: {:?}",
        infos(&events)
    );
}

/// Runs one antigravity turn beside a child process that ignores SIGTERM,
/// and returns its events, how long it took, and the session's result. The
/// child is gone by then.
async fn antigravity_wait(
    turn: Vec<String>,
    turn_max_s: u64,
    transcript: &[String],
) -> (Vec<Event>, Duration, Option<String>) {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut script = vec![format!("#child {} ignore-term hold", pids.display())];
    script.extend(agy::handshake());
    script.extend(turn);
    let rig = rig_for(ScriptEngine::antigravity_acp(&[lines(&script)]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(turn_max_s));
    let started = tokio::time::Instant::now();
    let sid = rig.manager.create_session(spec).await.unwrap();
    if !transcript.is_empty() {
        let logs = rig
            .store
            .engine_state_dir(&sid, "fake")
            .unwrap()
            .join(agy::transcript_path(agy::SID));
        fs::create_dir_all(logs.parent().unwrap()).unwrap();
        fs::write(logs, lines(transcript)).unwrap();
    }
    let procs = listed(&pids, 1).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(30)).await;
    let elapsed = started.elapsed();
    assert_gone(&procs).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "{events:#?}"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.clone()),
        _ => None,
    });
    (events, elapsed, result)
}

async fn antigravity_background_work_follows_the_table() {
    let usage = vec![(1000, Some(400), 50)];
    let stopped = |events: &[Event], count: u32| {
        let told = format!("commands stopped with it: {count}");
        assert!(
            infos(events).iter().any(|m| m.contains(&told)),
            "expected {told:?} in {:?}",
            infos(events)
        );
    };
    let parked = || sleep_line(60_000);
    let turn = |parts: &[&[String]]| parts.concat();
    let kill_all = agy::calls(&[("manage_subagents", json!({"Action": "kill_all"}))]);
    let ended_child = [&agy::started(agy::CHILD)[..], &[kill_all, agy::killed()]].concat();

    let requested = turn(&[
        &[agy::command("c1", 500)],
        &agy::answer(1, "server up"),
        &[parked()],
    ]);
    let moved = turn(&[
        &[agy::command("c1", 5000)],
        &agy::answer(1, "building"),
        &[parked()],
    ]);
    let wakes = turn(&[
        &agy::subagent("s1"),
        &agy::answer(1, "waiting"),
        &[sleep_line(6000)],
        &agy::answer(3, "\n\nit is done"),
        &[agy::ended("end_turn"), "#drain".to_owned()],
    ]);
    let both = || {
        turn(&[
            &agy::subagent("s1"),
            &[agy::command("c1", 500)],
            &agy::answer(1, "both run"),
            &[parked()],
        ])
    };
    // The connection drops inside an answer, and the next attempt takes
    // longer than the command gets.
    let retried = turn(&[
        &[agy::command("c1", 500)],
        &agy::answer(1, "partial "),
        &[sleep_line(7500)],
        &agy::answer(3, "\n\nwhole"),
        &[agy::ended("end_turn"), "#drain".to_owned()],
    ]);
    let broken_call = [
        json!({"type": "PLANNER_RESPONSE", "status": "ERROR", "content": "partial "}),
        json!({"type": "ERROR_MESSAGE", "status": "DONE"}),
    ];
    let ended_child = agy::transcript(&ended_child);
    let broken_call = agy::transcript(&broken_call);
    let (requested, moved, wakes, held, freed, retried) = tokio::join!(
        antigravity_wait(requested, 60, &[]),
        antigravity_wait(moved, 7, &[]),
        antigravity_wait(wakes, 60, &[]),
        antigravity_wait(both(), 7, &[]),
        antigravity_wait(both(), 60, &ended_child),
        antigravity_wait(retried, 60, &broken_call),
    );

    let (events, elapsed, result) = requested;
    assert_eq!(result.as_deref(), Some("server up"));
    assert!(
        (Duration::from_secs(5)..Duration::from_secs(20)).contains(&elapsed),
        "a command asked for gets 5 s, took {elapsed:?}"
    );
    stopped(&events, 1);
    assert_eq!(root_usage(&events), usage);

    // Only the turn's ceiling ends these two so early.
    for ((events, elapsed, result), text) in [(moved, "building"), (held, "both run")] {
        assert_eq!(result.as_deref(), Some(text));
        assert!(
            elapsed >= Duration::from_secs(7),
            "{text}: took {elapsed:?}"
        );
        stopped(&events, 1);
        assert_eq!(root_usage(&events), usage, "{text}");
    }

    let (events, elapsed, result) = wakes;
    assert_eq!(result.as_deref(), Some("it is done"));
    assert!(elapsed >= Duration::from_secs(6), "took {elapsed:?}");
    assert_eq!(infos(&events), [""; 0]);
    assert_eq!(root_usage(&events), usage);

    // The transcript names the end of the subagent, which leaves the
    // command that was asked for.
    let (events, elapsed, result) = freed;
    assert_eq!(result.as_deref(), Some("both run"));
    assert!(elapsed < Duration::from_secs(20), "took {elapsed:?}");
    stopped(&events, 1);

    // The prompt is answered while the command still runs.
    let (events, elapsed, result) = retried;
    assert_eq!(result.as_deref(), Some("whole"));
    assert!(elapsed >= Duration::from_millis(7500), "took {elapsed:?}");
    stopped(&events, 1);
}

#[tokio::test]
async fn background_work_follows_the_table() {
    tokio::join!(
        async {
            background_wait_and_nudge().await;
            background_ceiling_completes_with_usage_and_cleans_tree().await;
            open_commands_end_with_log_and_tree_cleanup().await;
            grok_exec_background_commands_end_with_log_and_tree_cleanup().await;
            grok_acp_background_child_waits_and_wakes().await;
            grok_acp_timeout_and_mixed_commands_and_ceiling().await;
            opencode_run_background_work_and_ceiling().await;
            opencode_run_ceiling_counts_a_wait_printed_early().await;
            opencode_acp_background_work_and_ceiling().await;
            opencode_acp_ceiling_counts_moved_shells().await;
        },
        async {
            claude_background_agent_waits_and_wakes().await;
            claude_background_ceiling_completes_with_usage_and_cleans_tree().await;
        },
        claude_background_shell_settles_at_five_seconds_and_cleans_tree(),
        claude_background_shell_kills_before_delayed_wake_turn(),
        grok_acp_requested_command_settles_at_five_seconds_and_cleans_tree(),
        antigravity_background_work_follows_the_table(),
    );
}

fn interrupt_scenario_script(name: &str, pids: &std::path::Path) -> Vec<String> {
    let mut s = handshake();
    s.push(format!("#pid {}", pids.display()));
    match name {
        "during tool" => {
            s.push(r#"{"method":"item/started","params":{"item":{"type":"commandExecution","id":"c1","command":"sleep 60","status":"inProgress"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-0","text":"running tool"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
        }
        "during answer" => {
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"answering","phase":"commentary"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
        }
        "during wait" => {
            s.push(r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            s.push(r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned());
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting for kid"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            s.push(r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned());
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"mk-1","text":"kid working"},"threadId":"ch-1","turnId":"ct-1"}}"#.to_owned());
        }
        "during wake" => {
            s.push(r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/kid","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            s.push(r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned());
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting for kid"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
            s.push(r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned());
            s.push(r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned());
            s.push("#await turn/start 2000001".to_owned());
            s.push(
                r#"{"id":2000001,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#
                    .to_owned(),
            );
            s.push(r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned());
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"waking after kid"},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned());
        }
        "steer race" => {
            s.push(r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-0","text":"ready for steer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned());
        }
        _ => unreachable!(),
    }
    s.push("#drain".to_owned());
    s
}

async fn interrupt_app_server_scenarios() {
    let scenarios: [(&str, bool); 5] = [
        ("during tool", false),
        ("during answer", false),
        ("during wait", false),
        ("during wake", false),
        ("steer race", true),
    ];
    for (name, send_steer) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let s = interrupt_scenario_script(name, &pids);

        let scripts = if send_steer {
            let mut t2 = handshake();
            t2.extend([
                r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"handled racing steer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
                r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
                "#drain".to_owned(),
            ]);
            vec![lines(&s), lines(&t2)]
        } else {
            vec![lines(&s)]
        };

        let rig = rig_for(app_engine(&scripts));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        let marker = match name {
            "during tool" => "running tool",
            "during answer" => "answering",
            "during wait" => "waiting for kid",
            "during wake" => "waking after kid",
            "steer race" => "ready for steer",
            _ => unreachable!(),
        };
        wait_text(&rig.store, &sid, marker).await;
        if name == "during wait" {
            wait_until(&rig.store, &sid, |events| {
                events.iter().any(|e| {
                    matches!(
                        e,
                        Event::TaskUpdate(u)
                            if u.agent_id == "a2" && u.summary.as_deref() == Some("kid working")
                    )
                })
            })
            .await;
        }
        if send_steer {
            let ok = rig
                .manager
                .steer(&sid, None, "racing steer", false)
                .await
                .unwrap();
            assert_eq!(ok.delivery, Delivery::Injected);
        }
        rig.manager.interrupt(&sid, None).await.unwrap();
        let expected = if send_steer {
            SessionState::Completed
        } else {
            SessionState::WaitingInput
        };
        let events = wait_state(&rig.store, &sid, expected).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "{name}: {events:#?}");
        if send_steer {
            let specs = rig.engine.specs();
            assert_eq!(
                specs.len(),
                2,
                "{name}: racing steer must requeue for one follow-up turn"
            );
            assert_eq!(specs[1].prompt, "racing steer");
        }
        assert_gone(&procs).await;
    }
}

async fn interrupt_exec_during_tool() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let exec_script = lines(&[
        format!("#pid {}", pids.display()),
        r#"{"type":"thread.started","thread_id":"th-1"}"#.to_owned(),
        r#"{"type":"turn.started"}"#.to_owned(),
        r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"sleep 60","status":"in_progress"}}"#.to_owned(),
        r#"{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"exec running"}}"#.to_owned(),
        sleep_line(30_000),
    ]);
    let rig = rig_for(ScriptEngine::codex_parsed(&[exec_script]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let procs = listed(&pids, 1).await;
    wait_text(&rig.store, &sid, "exec running").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    let interrupted_count = events
        .iter()
        .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
        .count();
    assert_eq!(interrupted_count, 1, "codex exec: {events:#?}");
    assert_gone(&procs).await;
}

fn claude_interrupt_script(name: &str, pids: &std::path::Path) -> Vec<String> {
    let mut s = vec![format!("#pid {}", pids.display()), claude_init()];
    match name {
        "during tool" => {
            s.push(r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"sleep 60"}},{"type":"text","text":"running tool"}]}}"#.to_owned());
        }
        "during answer" => {
            s.push(r#"{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"answering"}}}"#.to_owned());
            s.push(claude_text("m-1", "answering"));
        }
        "during wait" => {
            s.extend([
                r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
                r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
                r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
                r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
                r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
                claude_text("m-1", "waiting for kid"),
            ]);
        }
        "during wake" => {
            s.extend([
                r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
                r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
                r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
                r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
                r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
                claude_text("m-1", "waiting for kid"),
                r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"kid done"}"#.to_owned(),
                r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
                claude_init(),
                r#"{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"waking after kid"}}}"#.to_owned(),
                claude_text("m-2", "waking after kid"),
            ]);
        }
        "steer race" => {
            s.push(claude_text("m-0", "ready for steer"));
        }
        _ => unreachable!(),
    }
    s.push(sleep_line(30_000));
    s
}

async fn interrupt_claude_scenarios() {
    let scenarios: [(&str, &str, bool); 5] = [
        ("during tool", "running tool", false),
        ("during answer", "answering", false),
        ("during wait", "waiting for kid", false),
        ("during wake", "waking after kid", false),
        ("steer race", "ready for steer", true),
    ];
    for (name, marker, send_steer) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let s = claude_interrupt_script(name, &pids);
        let scripts = if send_steer {
            let t2 = lines(&[
                claude_init(),
                claude_text("m-2", "handled racing steer"),
                claude_result("handled racing steer", 100, 0, 20),
            ]);
            vec![lines(&s), t2]
        } else {
            vec![lines(&s)]
        };

        let rig = rig_for(claude_engine(&scripts));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        wait_text(&rig.store, &sid, marker).await;
        if send_steer {
            let ok = rig
                .manager
                .steer(&sid, None, "racing steer", false)
                .await
                .unwrap();
            assert_eq!(ok.delivery, Delivery::Queued);
        }
        rig.manager.interrupt(&sid, None).await.unwrap();
        let expected = if send_steer {
            SessionState::Completed
        } else {
            SessionState::WaitingInput
        };
        let events = wait_state(&rig.store, &sid, expected).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "claude {name}: {events:#?}");
        if send_steer {
            let specs = rig.engine.specs();
            assert_eq!(
                specs.len(),
                2,
                "claude {name}: queued steer must drive one follow-up turn"
            );
            assert_eq!(specs[1].prompt, "racing steer");
        }
        assert_gone(&procs).await;
    }
}

async fn interrupt_grok_exec_scenarios() {
    let scenarios = [
        (
            "during tool",
            vec![
                r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#
                    .to_owned(),
                r#"{"type":"tool_call","toolCallId":"call-1","title":"run_terminal_command","kind":"execute","status":"pending","toolName":"run_terminal_command","rawInput":{"command":"sleep 60","description":"slow"},"content":[],"locations":[]}"#
                    .to_owned(),
                r#"{"type":"text","data":"grok running tool"}"#.to_owned(),
                r#"{"type":"usage","usage":{"input_tokens":750,"cache_read_input_tokens":250,"output_tokens":20}}"#
                    .to_owned(),
            ],
            "grok running tool",
        ),
        (
            "during answer",
            vec![
                r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#
                    .to_owned(),
                r#"{"type":"text","data":"grok answering"}"#.to_owned(),
                r#"{"type":"usage","usage":{"input_tokens":750,"cache_read_input_tokens":250,"output_tokens":20}}"#
                    .to_owned(),
            ],
            "grok answering",
        ),
    ];
    for (name, mut lines_vec, marker) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        lines_vec.insert(0, format!("#pid {}", pids.display()));
        lines_vec.push(sleep_line(30_000));
        let rig = rig_for(ScriptEngine::grok_parsed(&[lines(&lines_vec)]));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        wait_text(&rig.store, &sid, marker).await;
        rig.manager.interrupt(&sid, None).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "grok exec {name}: {events:#?}");
        assert_gone(&procs).await;
    }

    // An unrequested SIGTERM cancelled end line with exit 0 settles as an
    // engine death ("engine reported an interrupted turn"), never completed.
    let sigterm_script = lines(&[
        r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#,
        r#"{"type":"text","data":"partial"}"#,
        r#"{"type":"end","stopReason":"cancelled","sessionId":"01a2ab20-0000-7000-8000-000000000001","requestId":"","cwd":"/workspace","usage_is_incomplete":true}"#,
        "#exit 0",
    ]);
    let rig = rig_for(ScriptEngine::grok_parsed(&[sigterm_script]));
    let mut spec = create_spec("work");
    spec.policies = Some(no_retry_policies(60));
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::EngineDied(d) if d.detail.contains("interrupted turn")
        )),
        "grok exec sigterm must report interrupted death: {events:#?}"
    );
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(f) if f.agent_id == "a1" && f.status == AgentStatus::Completed
        )),
        "grok exec sigterm must never complete: {events:#?}"
    );
}

fn grok_commands() -> String {
    json!({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":GROK_SID,
        "update":{"sessionUpdate":"available_commands_update","availableCommands":[]}}})
    .to_string()
}

async fn wait_grok_commands(rig: &Rig, sid: &str) {
    wait_until(&rig.store, sid, |events| {
        events.iter().any(|e| matches!(e, Event::Log(l) if l.message == "grok available_commands_update: 0 commands"))
    }).await;
}

fn grok_acp_interrupt_script(name: &str, pids: &std::path::Path) -> Vec<String> {
    let mut s = grok_handshake();
    s.push(format!("#pid {}", pids.display()));
    match name {
        "during tool" => {
            s.push(format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"tool_call","toolCallId":"call-1","title":"run_terminal_command","rawInput":{{"command":"sleep 60"}},"_meta":{{"x.ai/tool":{{"name":"run_terminal_command"}}}}}}}}}}"#));
            s.push(grok_text("running tool"));
            s.push(format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#));
        }
        "during answer" => {
            s.push(grok_text("answering"));
            s.push(format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#));
        }
        "during wait" => {
            s.extend([
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
                grok_text("waiting for kid"),
                grok_turn_completed("p-1", 1000, 250, 20),
                grok_prompt_result(1000, 250, 20),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_progress","subagent_id":"kid-1","tokens_used":10,"tool_call_count":1,"duration_ms":10}}}}}}"#),
            ]);
        }
        "during wake" => {
            s.extend([
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
                grok_text("waiting for kid"),
                grok_turn_completed("p-1", 1000, 250, 20),
                grok_prompt_result(1000, 250, 20),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":50,"tokens_used":50,"output":"kid done","will_wake":true}}}}}}"#),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#),
                grok_text("waking after kid"),
                format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#),
        grok_commands(),
            ]);
        }
        "steer race" => {
            s.push(grok_text("ready for steer"));
            s.push(format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#));
        }
        _ => unreachable!(),
    }
    s.push("#drain".to_owned());
    s
}

async fn interrupt_grok_acp_scenarios() {
    let scenarios: [(&str, &str, bool); 5] = [
        ("during tool", "running tool", false),
        ("during answer", "answering", false),
        ("during wait", "waiting for kid", false),
        ("during wake", "waking after kid", false),
        ("steer race", "ready for steer", true),
    ];
    for (name, marker, send_steer) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let s = grok_acp_interrupt_script(name, &pids);
        let scripts = if send_steer {
            let mut t2 = grok_handshake();
            t2.extend([
                grok_text("handled racing steer"),
                grok_turn_completed("p-1", 100, 0, 20),
                grok_prompt_result(100, 0, 20),
                "#drain".to_owned(),
            ]);
            vec![lines(&s), lines(&t2)]
        } else {
            vec![lines(&s)]
        };

        let rig = rig_for(grok_acp_engine(&scripts));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        if name == "during wake" {
            wait_grok_commands(&rig, &sid).await;
        } else {
            wait_text(&rig.store, &sid, marker).await;
        }
        if name == "during wait" {
            wait_until(&rig.store, &sid, |events| {
                events.iter().any(|e| {
                    matches!(
                        e,
                        Event::TaskUpdate(u) if u.agent_id == "a2" && u.phase == TaskPhase::Updated
                    )
                })
            })
            .await;
        }
        if send_steer {
            let ok = rig
                .manager
                .steer(&sid, None, "racing steer", false)
                .await
                .unwrap();
            assert_eq!(ok.delivery, Delivery::Injected);
        }
        rig.manager.interrupt(&sid, None).await.unwrap();
        let expected = if send_steer {
            SessionState::Completed
        } else {
            SessionState::WaitingInput
        };
        let events = wait_state(&rig.store, &sid, expected).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "grok acp {name}: {events:#?}");
        if send_steer {
            let specs = rig.engine.specs();
            assert_eq!(
                specs.len(),
                2,
                "grok acp {name}: racing steer must requeue for one follow-up turn"
            );
            assert_eq!(specs[1].prompt, "racing steer");
        }
        assert_gone(&procs).await;
    }
}

async fn interrupt_opencode_run_scenarios() {
    let scenarios = [
        (
            "during tool",
            vec![
                r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_int","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
                r#"{"type":"tool_use","timestamp":2,"sessionID":"ses_oc_int","part":{"id":"call_1","type":"tool","tool":"shell","state":{"status":"completed","input":{"command":"sleep 60"},"output":"","metadata":{"metadata":{"exit":0}}}}}"#.to_owned(),
                r#"{"type":"text","timestamp":3,"sessionID":"ses_oc_int","part":{"id":"prt_2","type":"text","text":"opencode running tool"}}"#.to_owned(),
            ],
            "opencode running tool",
        ),
        (
            "during answer",
            vec![
                r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_int","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
                r#"{"type":"text","timestamp":2,"sessionID":"ses_oc_int","part":{"id":"prt_2","type":"text","text":"opencode answering"}}"#.to_owned(),
            ],
            "opencode answering",
        ),
        (
            "during wait",
            vec![
                r#"{"type":"step_start","timestamp":1,"sessionID":"ses_oc_int","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
                r#"{"type":"text","timestamp":2,"sessionID":"ses_oc_int","part":{"id":"prt_2","type":"text","text":"opencode waiting"}}"#.to_owned(),
                r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_oc_int","part":{"id":"prt_3","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":100,"output":5,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
                r#"{"type":"background_wait","timestamp":4,"sessionID":"ses_oc_int","jobs":[{"id":"sh_1","kind":"shell","title":"sleep 60"}]}"#.to_owned(),
            ],
            "opencode waiting",
        ),
    ];
    for (name, mut lines_vec, marker) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        lines_vec.insert(0, format!("#pid {}", pids.display()));
        lines_vec.push(sleep_line(30_000));
        let rig = rig_for(ScriptEngine::opencode_parsed(&[lines(&lines_vec)]));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        wait_text(&rig.store, &sid, marker).await;
        rig.manager.interrupt(&sid, None).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "opencode run {name}: {events:#?}");
        assert_gone(&procs).await;
    }
}

#[tokio::test]
async fn interrupt_settles_once_per_drive() {
    interrupt_app_server_scenarios().await;
    interrupt_exec_during_tool().await;
    interrupt_claude_scenarios().await;
    interrupt_grok_exec_scenarios().await;
    interrupt_grok_acp_scenarios().await;
    interrupt_opencode_run_scenarios().await;
    interrupt_opencode_acp_scenarios().await;
    Box::pin(interrupt_antigravity_scenarios()).await;
}

fn antigravity_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::antigravity_acp(scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
}

/// Text that shows how far a turn is; the thought ends it.
fn antigravity_mark(words: &str) -> [String; 2] {
    [agy::text(90, words), agy::thought(91, "hm")]
}

/// The frames the CLI was sent, as JSON.
fn sent(recorded: &Path) -> Vec<Value> {
    let text = fs::read_to_string(recorded).unwrap();
    text.lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// The texts of the prompts with this method among the sent frames.
fn sent_prompts(recorded: &Path) -> Vec<String> {
    sent(recorded)
        .iter()
        .filter(|frame| frame["method"] == "session/prompt")
        .map(|frame| {
            let text = frame["params"]["prompt"][0]["text"].as_str();
            text.unwrap().to_owned()
        })
        .collect()
}

const ANTIGRAVITY_STEER: &str = "look at the logs too";

/// When a steer comes in an interrupted turn.
#[derive(Clone, Copy, PartialEq)]
enum Steered {
    Never,
    /// Before the interrupt. The CLI says nothing about it.
    Unanswered,
    /// Before the interrupt, which waits until the CLI has it.
    Taken,
    /// Right behind the interrupt.
    Late,
}

/// Whether an event shows that a turn has got as far as it should.
type Shows = fn(&Event) -> bool;

/// The first text of an antigravity turn, once it is whole.
fn at_work(event: &Event) -> bool {
    matches!(event, Event::AgentText(t) if t.text == "at work" && t.r#final == Some(true))
}

/// Interrupts one antigravity turn and checks how it ends. The interrupt
/// waits for the event that `reached` tells, if any. The turn runs beside a
/// child process that ignores SIGTERM and holds the pipes open.
async fn interrupt_antigravity(
    name: &str,
    turn: Vec<String>,
    reached: Option<Shows>,
    steered: Steered,
) {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut script = vec![format!("#child {} ignore-term hold", pids.display())];
    script.extend(turn);
    script.push("#drain".to_owned());
    let follow_up = agy::resumed_done("handled it");
    let rig = rig_for(antigravity_engine(&[lines(&script), follow_up]));
    let mut spec = create_spec("work");
    // An answer that is still being written shows only in its pieces.
    spec.deltas = Some(true);
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    if let Some(reached) = reached {
        wait_until(&rig.store, &sid, |events| events.iter().any(reached)).await;
    }
    let steer = || rig.manager.steer(&sid, None, ANTIGRAVITY_STEER, false);
    if matches!(steered, Steered::Unanswered | Steered::Taken) {
        assert_eq!(steer().await.unwrap().delivery, Delivery::Injected);
    }
    if steered == Steered::Taken {
        wait_text(&rig.store, &sid, "reads it").await;
    }
    rig.manager.interrupt(&sid, None).await.unwrap();
    if steered == Steered::Late {
        steer().await.unwrap();
    }
    // A session with an open question waits for input too.
    wait_until(&rig.store, &sid, |events| !interrupts(events).is_empty()).await;
    // A steer that the CLI may not have runs in a turn of its own.
    let again = matches!(steered, Steered::Unanswered | Steered::Late);
    let (state, turns) = if again {
        (SessionState::Completed, &["work", ANTIGRAVITY_STEER][..])
    } else {
        (SessionState::WaitingInput, &["work"][..])
    };
    let events = wait_state(&rig.store, &sid, state).await;
    assert_eq!(interrupts(&events), ["a1"], "{name}: {events:#?}");
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "{name}: {events:#?}"
    );
    let count = |shows: Shows| events.iter().filter(|e| shows(e)).count();
    let asked = count(|e| matches!(e, Event::QuestionAsked(_)));
    assert_eq!(asked, usize::from(name == "question"), "{name}");
    let expired = count(|e| matches!(e, Event::QuestionExpired(_)));
    assert_eq!(expired, asked, "{name}: {events:#?}");
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(prompts, turns, "{name}");
    assert_gone(&procs).await;
}

async fn interrupt_antigravity_scenarios() {
    let working = |parts: &[&[String]]| {
        let begun = [&agy::handshake()[..], &antigravity_mark("at work")].concat();
        [begun, parts.concat()].concat()
    };
    let server = [agy::command("c1", 500)];
    let waiting = agy::answer(1, "waiting");
    let woken = [
        agy::command_ended("c1", "completed", 0),
        agy::text(3, "so "),
    ];
    // The error text ends the text before it and shows nothing itself.
    let failing = [
        agy::text(1, "half "),
        agy::failure(2, "Error 503, Message: busy, Status: UNAVAILABLE"),
    ];
    let taken = [
        format!("#await session/prompt {}", agy::STEER_ID),
        agy::ended("end_turn"),
        agy::text(92, "reads it"),
        agy::thought(93, "hm"),
    ];
    let never = |name, turn, reached| interrupt_antigravity(name, turn, reached, Steered::Never);
    let steered = |name, turn, steered| interrupt_antigravity(name, turn, Some(at_work), steered);
    let tool: Shows = |e| matches!(e, Event::ToolStarted(_));
    let piece: Shows =
        |e| matches!(e, Event::AgentText(t) if t.text == "half " && t.r#final == Some(false));
    // A text is whole once its count or something else follows.
    let answered: Shows =
        |e| matches!(e, Event::AgentText(t) if t.text == "waiting" && t.r#final == Some(true));
    let awake: Shows = |e| matches!(e, Event::AgentText(t) if t.text == "so ");
    let question: Shows = |e| matches!(e, Event::QuestionAsked(_));
    let failed: Shows =
        |e| matches!(e, Event::AgentText(t) if t.text == "half " && t.r#final == Some(true));
    tokio::join!(
        never("handshake", agy::handshake()[..2].to_vec(), None),
        never("tool", working(&[&[agy::command("c1", 5000)]]), Some(tool)),
        never("answer", working(&[&[agy::text(1, "half ")]]), Some(piece)),
        never("wait", working(&[&server, &waiting]), Some(answered)),
        never("wake", working(&[&server, &waiting, &woken]), Some(awake)),
        never("question", working(&[&agy::asks("q1")]), Some(question)),
        never("held error", working(&[&failing]), Some(failed)),
        steered("steer unanswered", working(&[]), Steered::Unanswered),
        steered("steer taken", working(&[&taken]), Steered::Taken),
        steered("steer behind it", working(&[]), Steered::Late),
    );
    tokio::join!(
        backstop_antigravity("reply", None, &["cancelled"]),
        backstop_antigravity("no reply", None, &[]),
        backstop_antigravity("steer refused", Some(true), &["refused", "cancelled"]),
        backstop_antigravity(
            "steer taken",
            Some(false),
            &["cancelled", "cancelled steer"]
        ),
    );
}

/// Runs an antigravity turn past the context budget, which cancels it on
/// its own channel. `replies` is what the CLI says to the cancel, and
/// `requeued` whether the steer before it has to run again.
async fn backstop_antigravity(name: &str, requeued: Option<bool>, replies: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    let (pids, recorded) = (dir.path().join("pids"), dir.path().join("stdin"));
    let mut script = vec![
        format!("#child {} ignore-term hold", pids.display()),
        format!("#record {}", recorded.display()),
    ];
    script.extend(agy::handshake());
    script.extend(antigravity_mark("at work"));
    if requeued.is_some() {
        script.push(format!("#await session/prompt {}", agy::STEER_ID));
    }
    script.push(agy::count(1_040_000, 0, 50));
    script.push("#await session/cancel".to_owned());
    script.extend(replies.iter().map(|reply| match *reply {
        "refused" => agy::refused(agy::STEER_ID),
        "cancelled" => agy::ended_as(agy::PROMPT_ID, "cancelled"),
        _ => agy::ended_as(agy::STEER_ID, "cancelled"),
    }));
    script.push("#drain".to_owned());
    let later = || agy::resumed_done("went on");
    let rig = rig_for(antigravity_engine(&[lines(&script), later(), later()]));
    let mut spec = create_spec("work");
    spec.policies = Some(Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            steps: Vec::new(),
            ..ContextBudget::default()
        })),
        ..Policies::default()
    });
    let started = tokio::time::Instant::now();
    let sid = rig.manager.create_session(spec).await.unwrap();
    let procs = listed(&pids, 1).await;
    wait_text(&rig.store, &sid, "at work").await;
    if requeued.is_some() {
        let taken = rig.manager.steer(&sid, None, ANTIGRAVITY_STEER, false);
        assert_eq!(taken.await.unwrap().delivery, Delivery::Injected, "{name}");
    }
    let deaths = |events: &[Event]| {
        let deaths = events.iter().filter_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.clone()),
            _ => None,
        });
        deaths.collect::<Vec<_>>()
    };
    wait_until(&rig.store, &sid, |events| !deaths(events).is_empty()).await;
    let took = started.elapsed();
    if name == "no reply" {
        // The CLI gets five seconds, and the session would step in after ten.
        assert!(
            (Duration::from_secs(5)..Duration::from_secs(9)).contains(&took),
            "{name}: took {took:?}"
        );
    }
    assert_gone(&procs).await;
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(10)).await;
    assert_eq!(
        deaths(&events),
        ["context-budget backstop interrupted the turn"],
        "{name}"
    );
    let cancels = sent(&recorded)
        .iter()
        .filter(|frame| frame["method"] == "session/cancel")
        .count();
    assert_eq!(cancels, 1, "{name}");
    let turns = rig.engine.specs();
    let again = turns
        .iter()
        .filter(|t| t.prompt.contains(ANTIGRAVITY_STEER));
    assert_eq!(again.count(), usize::from(requeued == Some(true)), "{name}");
}

fn opencode_acp_interrupt_script(sid: &str, name: &str, pids: &std::path::Path) -> Vec<String> {
    let mut s = opencode_acp_handshake(sid);
    s.push(format!("#pid {}", pids.display()));
    match name {
        "during tool" => {
            s.push(format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call","toolCallId":"c1","name":"shell","status":"pending","rawInput":{{}}}}}}}}"#
            ));
            s.push(format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"in_progress","rawInput":{{"command":"sleep 60"}}}}}}}}"#
            ));
            s.extend(opencode_acp_visible(sid, "running tool"));
        }
        "during answer" => s.extend(opencode_acp_visible(sid, "answering")),
        "during wait" => {
            s.push(format!(
                r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_i","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"running"}}}}"#
            ));
            s.extend(opencode_acp_visible(sid, "waiting for kid"));
        }
        "during wake" => {
            s.push(format!(
                r#"{{"jsonrpc":"2.0","method":"opencode/session/child_update","params":{{"rootSessionId":"{sid}","childSessionId":"ses_kid_i","parentSessionId":"{sid}","depth":1,"title":"kid","type":"status","status":"completed"}}}}"#
            ));
            s.extend(opencode_acp_visible(sid, "waking after kid"));
        }
        "during settle" => {
            s.push(opencode_acp_text(sid, "settling now"));
            s.push(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned());
            s.push("#await _session/steering 100".to_owned());
            s.push(r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32602,"message":"Invalid params: busy"}}"#.to_owned());
        }
        "steer race" => {
            s.extend(opencode_acp_visible(sid, "ready for steer"));
            s.push("#await _session/steering 100".to_owned());
            s.push(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned());
        }
        _ => unreachable!(),
    }
    s.push("#drain".to_owned());
    s
}

async fn interrupt_opencode_acp_scenarios() {
    let sid = "ses_oc_int_1";
    let scenarios: [(&str, &str, bool); 6] = [
        ("during tool", "running tool", false),
        ("during answer", "answering", false),
        ("during wait", "waiting for kid", false),
        ("during wake", "waking after kid", false),
        ("during settle", "settling now", false),
        ("steer race", "ready for steer", true),
    ];
    for (name, marker, send_steer) in scenarios {
        let dir = tempfile::tempdir().unwrap();
        let pids = dir.path().join("pids");
        let s = opencode_acp_interrupt_script(sid, name, &pids);
        let scripts = if send_steer {
            let mut t2 = opencode_acp_resume_handshake(sid);
            t2.push(opencode_acp_text(sid, "handled racing steer"));
            t2.push(opencode_acp_usage(sid, 40, 0.02));
            t2.push(r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":30,"outputTokens":10,"totalTokens":40}}}"#.to_owned());
            t2.extend(opencode_acp_settle_tail(100, 101, 0));
            vec![lines(&s), lines(&t2)]
        } else {
            vec![lines(&s)]
        };
        let rig = rig_for(opencode_acp_engine(&scripts));
        let session_id = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        let procs = listed(&pids, 1).await;
        wait_text(&rig.store, &session_id, marker).await;
        if send_steer {
            let ok = rig
                .manager
                .steer(&session_id, None, "racing steer", false)
                .await
                .unwrap();
            assert_eq!(ok.delivery, Delivery::Injected);
        }
        rig.manager.interrupt(&session_id, None).await.unwrap();
        let expected = if send_steer {
            SessionState::Completed
        } else {
            SessionState::WaitingInput
        };
        let events = wait_state(&rig.store, &session_id, expected).await;
        let interrupted_count = events
            .iter()
            .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
            .count();
        assert_eq!(interrupted_count, 1, "opencode acp {name}: {events:#?}");
        if send_steer {
            let specs = rig.engine.specs();
            assert_eq!(specs.len(), 2, "opencode acp {name}: steer must requeue");
            assert_eq!(specs[1].prompt, "racing steer");
        }
        assert_gone(&procs).await;
    }
}

async fn steer_into_background_wait_uses_turn_start() {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin.jsonl");
    let mut s = vec![format!("#record {}", recorded.display())];
    s.extend(handshake());
    s.extend([
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s0","kind":"started","agentThreadId":"ch-1","agentPath":"/root/k1","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/started","params":{"item":{"type":"subAgentActivity","id":"s1","kind":"started","agentThreadId":"ch-2","agentPath":"/root/k2","model":"gpt-6-luna"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"ch-2","turn":{"id":"ct-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"waiting now"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        "#await turn/start 1000001".to_owned(),
        r#"{"id":1000001,"result":{"turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"userMessage","id":"u-2","content":[{"type":"text","text":"also check k1"}]},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"checked"},"threadId":"th-1","turnId":"tu-2"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-2","status":"completed"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"ch-2","turn":{"id":"ct-2","status":"completed"}}}"#.to_owned(),
        "#await turn/start 2000001".to_owned(),
        r#"{"id":2000001,"result":{"turn":{"id":"tu-3","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"turn/started","params":{"threadId":"th-1","turn":{"id":"tu-3","status":"inProgress"}}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-3","text":"all done"},"threadId":"th-1","turnId":"tu-3"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-3","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&s)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::AgentFinished(f) if f.agent_id == "a2" && f.status == AgentStatus::Completed
            )
        })
    })
    .await;

    let ok = rig
        .manager
        .steer(&sid, None, "also check k1", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "delivered inside the same turn"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("all done"));
    let stdin = fs::read_to_string(&recorded).unwrap();
    assert!(
        !stdin.contains("turn/steer"),
        "idle steer must use turn/start, got {stdin}"
    );
    assert_eq!(
        stdin.matches("also check k1").count(),
        1,
        "steer text sent exactly once: {stdin}"
    );
}

async fn steer_rejected_at_turn_end_requeues_once() {
    let mut t1 = handshake();
    t1.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"almost done"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        "#await turn/steer 1000001".to_owned(),
        r#"{"id":1000001,"error":{"code":-32600,"message":"no active turn to steer"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let mut t2 = handshake();
    t2.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"got late steer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&t1), lines(&t2)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "almost done").await;
    let ok = rig
        .manager
        .steer(&sid, None, "late steer text", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "unconfirmed late steer requeues for turn 2");
    assert_eq!(specs[1].prompt, "late steer text");
}

async fn steer_unconfirmed_before_crash_requeues_once() {
    let mut t1 = handshake();
    t1.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"working"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        "#await turn/steer 1000001".to_owned(),
        r#"{"id":1000001,"result":{"turnId":"tu-1"}}"#.to_owned(),
        "#exit 1".to_owned(),
    ]);
    let mut t2 = handshake();
    t2.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"resumed"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let mut t3 = handshake();
    t3.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-3","text":"handled steer"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&t1), lines(&t2), lines(&t3)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;
    rig.manager
        .steer(&sid, None, "must not vanish", false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    let delivered = prompts
        .iter()
        .filter(|p| p.contains("must not vanish"))
        .count();
    assert_eq!(
        delivered, 1,
        "unconfirmed steer before crash must be delivered once: {prompts:?}"
    );
}

async fn claude_steer_during_wait_and_turn_end_delivers_once() {
    // Steer sent during a pre-result background wait queues and runs once
    // after the wake completes.
    let t1 = lines(&[
        claude_init(),
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        claude_text("m-1", "waiting on agent"),
        gate_line("finish-wait"),
        r#"{"type":"system","subtype":"task_notification","task_id":"ag-1","tool_use_id":"toolu_a1","status":"completed","summary":"kid done"}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#.to_owned(),
        claude_init(),
        claude_text("m-2", "wake done"),
        claude_result("waiting on agent", 200, 0, 40),
        claude_result("wake done", 200, 0, 40),
    ]);
    let t2 = lines(&[
        claude_init(),
        claude_text("m-3", "handled queued steer"),
        claude_result("handled queued steer", 300, 0, 60),
    ]);
    let rig = rig_for(claude_engine(&[t1, t2]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "waiting on agent").await;
    let ok = rig
        .manager
        .steer(&sid, None, "follow-up steer", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Queued);
    rig.runner.open_gate("finish-wait");
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(prompts, ["work", "follow-up steer"]);

    // Steer racing turn end queues and runs once on the next turn.
    let r1 = lines(&[
        claude_init(),
        claude_text("m-1", "almost done"),
        gate_line("end-turn"),
        claude_result("almost done", 100, 0, 20),
    ]);
    let r2 = lines(&[
        claude_init(),
        claude_text("m-2", "got racing steer"),
        claude_result("got racing steer", 200, 0, 40),
    ]);
    let rig = rig_for(claude_engine(&[r1, r2]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "almost done").await;
    let ok = rig
        .manager
        .steer(&sid, None, "late claude steer", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Queued);
    rig.runner.open_gate("end-turn");
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(prompts, ["work", "late claude steer"]);
}

async fn grok_acp_steer_into_wait_and_race_delivers_once() {
    // Steer into idle background wait rides `_x.ai/interject` ->
    // `interject-fallback-*` turn inside the same ctx turn.
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin.jsonl");
    let mut s = vec![format!("#record {}", recorded.display())];
    s.extend(grok_handshake());
    s.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
        grok_text("waiting now"),
        grok_turn_completed("p-1", 1000, 250, 20),
        grok_prompt_result(1000, 250, 20),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_progress","subagent_id":"kid-1","tokens_used":10,"tool_call_count":1,"duration_ms":10}}}}}}"#),
        "#await _x.ai/interject 1000001".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#.to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{{"sessionId":"{GROK_SID}","text":"also check kid"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"interject-fallback-1","runningText":"also check kid"}}}}"#),
        grok_text("checked during wait"),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":750,"output_tokens":20,"cache_read_input_tokens":250}}}}}}}}"#),
        grok_turn_completed("interject-fallback-1", 1000, 250, 20),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":50,"tokens_used":50,"output":"kid done","will_wake":true}}}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"subagent-completed-kid-1"}}}}"#),
        grok_text("all done"),
        grok_turn_completed("subagent-completed-kid-1", 1000, 250, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&s)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "waiting now").await;
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::TaskUpdate(u) if u.agent_id == "a2" && u.phase == TaskPhase::Updated
            )
        })
    })
    .await;
    let ok = rig
        .manager
        .steer(&sid, None, "also check kid", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "delivered inside one turn");
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("all done"));
    assert_eq!(root_usage(&events), vec![(3000, Some(750), 60)]);
    let stdin = fs::read_to_string(&recorded).unwrap();
    assert_eq!(
        stdin.matches("also check kid").count(),
        1,
        "steer text sent exactly once: {stdin}"
    );

    // Rejected interject racing turn end requeues once for the next turn.
    let mut r1 = grok_handshake();
    r1.extend([
        grok_text("almost done"),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#),
        "#await _x.ai/interject 1000001".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000001,"error":{"code":-32600,"message":"turn already ended"}}"#
            .to_owned(),
        grok_turn_completed("p-1", 100, 0, 20),
        grok_prompt_result(100, 0, 20),
        "#drain".to_owned(),
    ]);
    let mut r2 = grok_handshake();
    r2.extend([
        grok_text("got late steer"),
        grok_turn_completed("p-1", 100, 0, 20),
        grok_prompt_result(100, 0, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&r1), lines(&r2)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "almost done").await;
    let ok = rig
        .manager
        .steer(&sid, None, "late grok steer", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "rejected late steer requeues for turn 2");
    assert_eq!(specs[1].prompt, "late grok steer");
}

async fn grok_acp_second_steer_during_fallback_delivers_once() {
    // Steer #2 sent after response_completed of interject-fallback-1 runs as
    // interject-fallback-2 inside the same turn without being dropped.
    let mut f2 = grok_handshake();
    f2.extend([
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_spawned","subagent_id":"kid-1","subagent_type":"general-purpose","description":"kid","model":"grok-4.5"}}}}}}"#),
        grok_text("waiting for steers"),
        grok_turn_completed("p-1", 1000, 250, 20),
        grok_prompt_result(1000, 250, 20),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_progress","subagent_id":"kid-1","tokens_used":10,"tool_call_count":1,"duration_ms":10}}}}}}"#),
        "#await _x.ai/interject 1000001".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#.to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{{"sessionId":"{GROK_SID}","text":"steer one"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"interject-fallback-1","runningText":"steer one"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"subagent_finished","subagent_id":"kid-1","status":"completed","tool_calls":0,"duration_ms":50,"tokens_used":50,"output":"kid done","will_wake":false}}}}}}"#),
        grok_text("handled steer one"),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":750,"output_tokens":20,"cache_read_input_tokens":250}}}}}}}}"#),
        grok_commands(),
        "#await _x.ai/interject 1000002".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000002,"result":{"result":{"status":"queued"}}}"#.to_owned(),
        grok_turn_completed("interject-fallback-1", 1000, 250, 20),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session/interjection","params":{{"sessionId":"{GROK_SID}","text":"steer two"}}}}"#),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{{"sessionId":"{GROK_SID}","entries":[],"runningPromptId":"interject-fallback-2","runningText":"steer two"}}}}"#),
        grok_text("handled steer two"),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":750,"output_tokens":20,"cache_read_input_tokens":250}}}}}}}}"#),
        grok_turn_completed("interject-fallback-2", 1000, 250, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&f2)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "waiting for steers").await;
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::TaskUpdate(u) if u.agent_id == "a2" && u.phase == TaskPhase::Updated
            )
        })
    })
    .await;
    let ok1 = rig
        .manager
        .steer(&sid, None, "steer one", false)
        .await
        .unwrap();
    assert_eq!(ok1.delivery, Delivery::Injected);
    wait_grok_commands(&rig, &sid).await;
    let ok2 = rig
        .manager
        .steer(&sid, None, "steer two", false)
        .await
        .unwrap();
    assert_eq!(ok2.delivery, Delivery::Injected);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "both fallback steers run inside one turn"
    );
    let result = events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    assert_eq!(result, Some("handled steer two"));
}

async fn grok_acp_uninjected_inflight_steer_before_crash_requeues_once() {
    // Steer acknowledged during an in-flight model call whose response_completed
    // arrives without `_x.ai/session/interjection` before a crash requeues once.
    let mut c1 = grok_handshake();
    c1.extend([
        grok_text("inflight work"),
        format!(r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"tool_call","toolCallId":"call-1","title":"read_file","rawInput":{{"path":"a.rs"}},"_meta":{{"x.ai/tool":{{"name":"read_file"}}}}}}}}}}"#),
        grok_text("streaming second call"),
        "#await _x.ai/interject 1000001".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#.to_owned(),
        format!(r#"{{"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{{"sessionId":"{GROK_SID}","update":{{"sessionUpdate":"response_completed","usage":{{"input_tokens":100,"output_tokens":10,"cache_read_input_tokens":0}}}}}}}}"#),
        "#exit 1".to_owned(),
    ]);
    let mut c2 = grok_handshake();
    c2.extend([
        grok_text("resumed after crash"),
        grok_turn_completed("p-1", 100, 0, 20),
        grok_prompt_result(100, 0, 20),
        "#drain".to_owned(),
    ]);
    let mut c3 = grok_handshake();
    c3.extend([
        grok_text("handled requeued steer"),
        grok_turn_completed("p-1", 100, 0, 20),
        grok_prompt_result(100, 0, 20),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(grok_acp_engine(&[lines(&c1), lines(&c2), lines(&c3)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "inflight work").await;
    let ok = rig
        .manager
        .steer(&sid, None, "must requeue after crash", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(
        prompts
            .iter()
            .filter(|p| p.contains("must requeue after crash"))
            .count(),
        1,
        "uninjected steer before crash must requeue once: {prompts:?}"
    );
}

#[tokio::test]
async fn late_steer_is_delivered_once() {
    steer_into_background_wait_uses_turn_start().await;
    steer_rejected_at_turn_end_requeues_once().await;
    steer_unconfirmed_before_crash_requeues_once().await;
    claude_steer_during_wait_and_turn_end_delivers_once().await;
    grok_acp_steer_into_wait_and_race_delivers_once().await;
    grok_acp_second_steer_during_fallback_delivers_once().await;
    grok_acp_uninjected_inflight_steer_before_crash_requeues_once().await;
    Box::pin(antigravity_steers_are_delivered_once()).await;
    opencode_acp_steer_and_flush_delivers_once().await;
    opencode_acp_rejected_and_crash_steer_requeues_once().await;
}

async fn opencode_acp_steer_and_flush_delivers_once() {
    let sid = "ses_oc_steer_1";
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin.jsonl");
    let mut s1 = vec![format!("#record {}", recorded.display())];
    s1.extend(opencode_acp_handshake(sid));
    s1.extend(opencode_acp_visible(sid, "working"));
    s1.extend([
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#.to_owned(),
        opencode_acp_usage(sid, 100, 0.01),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":80,"outputTokens":20,"totalTokens":100}}}"#.to_owned(),
        "#await _session/steering 101".to_owned(),
        r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        "#await session/prompt 102".to_owned(),
        r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32603,"message":"Internal error: {\"queued\":1,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#await session/prompt 103".to_owned(),
        opencode_acp_text(sid, "flushed answer"),
        opencode_acp_usage(sid, 140, 0.02),
        r#"{"jsonrpc":"2.0","id":103,"result":{"stopReason":"end_turn","usage":{"inputTokens":30,"outputTokens":10,"totalTokens":40}}}"#.to_owned(),
    ]);
    s1.extend(opencode_acp_settle_tail(104, 105, 0));

    let rig = rig_for(opencode_acp_engine(&[lines(&s1)]));
    let session_id = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &session_id, "working").await;
    let ok = rig
        .manager
        .steer(&session_id, None, "/compact check this", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    let events = wait_state(&rig.store, &session_id, SessionState::Completed).await;
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "injected steer flushed in-turn must never requeue"
    );
    assert_eq!(root_usage(&events), vec![(110, None, 30)]);
    let frames = std::fs::read_to_string(&recorded).unwrap();
    assert!(
        frames.contains(r#""text":"/compact check this""#),
        "slash steer must be sent verbatim: {frames}"
    );
    assert!(
        frames.contains(r#""prompt":[]"#),
        "queued steer must trigger an empty flush prompt: {frames}"
    );

    // Late _session/steering reply arriving after session/prompt (id 6) and
    // busy probe (id 101): settle must wait for id 100 before querying hold,
    // flush in-turn, and never requeue the already-persisted steer.
    let sid_late = "ses_oc_steer_late";
    let mut s_late = opencode_acp_handshake(sid_late);
    s_late.extend(opencode_acp_visible(sid_late, "finishing with late steer"));
    s_late.extend([
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":60,"outputTokens":10,"totalTokens":70}}}"#.to_owned(),
        "#await _session/steering 101".to_owned(),
        r#"{"jsonrpc":"2.0","id":101,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#.to_owned(),
        "#await session/prompt 102".to_owned(),
        r#"{"jsonrpc":"2.0","id":102,"error":{"code":-32603,"message":"Internal error: {\"queued\":1,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#await session/prompt 103".to_owned(),
        opencode_acp_text(sid_late, "flushed late steer"),
        r#"{"jsonrpc":"2.0","id":103,"result":{"stopReason":"end_turn","usage":{"inputTokens":20,"outputTokens":5,"totalTokens":25}}}"#.to_owned(),
    ]);
    s_late.extend(opencode_acp_settle_tail(104, 105, 0));

    let rig_late = rig_for(opencode_acp_engine(&[lines(&s_late)]));
    let session_late = rig_late
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig_late.store, &session_late, "finishing with late steer").await;
    let ok_late = rig_late
        .manager
        .steer(&session_late, None, "late steer once", false)
        .await
        .unwrap();
    assert_eq!(ok_late.delivery, Delivery::Injected);
    wait_state(&rig_late.store, &session_late, SessionState::Completed).await;
    assert_eq!(
        rig_late.engine.specs().len(),
        1,
        "late-confirmed steer must flush in-turn and never requeue"
    );
}

async fn opencode_acp_rejected_and_crash_steer_requeues_once() {
    let sid = "ses_oc_steer_2";
    let mut r1 = opencode_acp_handshake(sid);
    r1.extend(opencode_acp_visible(sid, "finishing"));
    r1.extend([
        "#await _session/steering 100".to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned(),
    ]);
    r1.extend(opencode_acp_settle_tail(101, 102, 0));
    let mut r2 = opencode_acp_resume_handshake(sid);
    r2.extend([
        opencode_acp_text(sid, "handled rejected steer"),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned(),
    ]);
    r2.extend(opencode_acp_settle_tail(100, 101, 0));
    let rig = rig_for(opencode_acp_engine(&[lines(&r1), lines(&r2)]));
    let session_id = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &session_id, "finishing").await;
    let ok = rig
        .manager
        .steer(&session_id, None, "requeue me once", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &session_id, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(prompts, ["work", "requeue me once"]);

    let mut c1 = opencode_acp_handshake(sid);
    c1.extend(opencode_acp_visible(sid, "inflight before crash"));
    c1.extend([
        "#await _session/steering 100".to_owned(),
        "#exit 1".to_owned(),
    ]);
    let mut c2 = opencode_acp_resume_handshake(sid);
    c2.extend([
        opencode_acp_text(sid, "recovered"),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned(),
    ]);
    c2.extend(opencode_acp_settle_tail(100, 101, 0));
    let mut c3 = opencode_acp_resume_handshake(sid);
    c3.extend([
        opencode_acp_text(sid, "handled crash steer"),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#.to_owned(),
    ]);
    c3.extend(opencode_acp_settle_tail(100, 101, 0));
    let rig = rig_for(opencode_acp_engine(&[lines(&c1), lines(&c2), lines(&c3)]));
    let session_id = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &session_id, "inflight before crash").await;
    let ok = rig
        .manager
        .steer(&session_id, None, "must survive crash", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &session_id, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(
        prompts
            .iter()
            .filter(|p| p.contains("must survive crash"))
            .count(),
        1,
        "unconfirmed steer before crash must requeue once: {prompts:?}"
    );
}

async fn steer_unconfirmed_before_backstop_cancel_requeues_once() {
    let mut t1 = handshake();
    t1.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"working"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        "#await turn/steer 1000001".to_owned(),
        r#"{"id":1000001,"result":{"turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"thread/tokenUsage/updated","params":{"threadId":"th-1","turnId":"tu-1","tokenUsage":{"total":{"totalTokens":900,"inputTokens":850,"outputTokens":50},"last":{"totalTokens":900,"inputTokens":850,"outputTokens":50},"modelContextWindow":1000}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let cfg = ManagerConfig {
        interrupt_grace: Duration::from_millis(50),
        ..ManagerConfig::default()
    };
    let completed = |text: &str| {
        let mut turn = handshake();
        turn.extend([
            json!({
                "method": "item/completed",
                "params": {
                    "item": {"type": "agentMessage", "id": "m-1", "text": text},
                    "threadId": "th-1",
                    "turnId": "tu-1",
                }
            })
            .to_string(),
            r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
            "#drain".to_owned(),
        ]);
        lines(&turn)
    };
    let rig = rig_with(
        app_engine(&[
            lines(&t1),
            completed("handed off"),
            completed("handled steer"),
        ]),
        cfg,
        HarnessConfig::default(),
    );
    let mut spec = create_spec("work");
    spec.policies = Some(Policies {
        context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
            steps: Vec::new(),
            ..ContextBudget::default()
        })),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "working").await;
    let ok = rig
        .manager
        .steer(&sid, None, "must survive backstop", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let prompts: Vec<String> = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    let delivered = prompts
        .iter()
        .filter(|p| p.contains("must survive backstop"))
        .count();
    assert_eq!(
        delivered, 1,
        "unconfirmed steer before backstop cancel must be delivered once: {prompts:?}"
    );
}

async fn steer_unconfirmed_before_operator_interrupt_requeues_once() {
    let mut i1 = handshake();
    i1.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"ready"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        "#await turn/steer 1000001".to_owned(),
        r#"{"id":1000001,"result":{"turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-2","text":"steer handed"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let mut i2 = handshake();
    i2.extend([
        r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-3","text":"handled after interrupt"},"threadId":"th-1","turnId":"tu-1"}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&i1), lines(&i2)]));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "ready").await;
    let ok = rig
        .manager
        .steer(&sid, None, "must survive interrupt", false)
        .await
        .unwrap();
    assert_eq!(ok.delivery, Delivery::Injected);
    wait_text(&rig.store, &sid, "steer handed").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::SessionState(s)
                    if matches!(s.state, SessionState::Completed | SessionState::WaitingInput)
            )
        })
    })
    .await;
    let final_state = events.iter().rev().find_map(|e| match e {
        Event::SessionState(s) => Some(s.state),
        _ => None,
    });
    assert_eq!(
        final_state,
        Some(SessionState::Completed),
        "requeued steer must drive a follow-up turn to completion: {events:#?}"
    );
    let interrupted_count = events
        .iter()
        .filter(|e| matches!(e, Event::TurnInterrupted(i) if i.agent_id == "a1"))
        .count();
    assert_eq!(interrupted_count, 1);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "interrupt requeues unconfirmed steer once");
    assert_eq!(specs[1].prompt, "must survive interrupt");
}

#[tokio::test]
async fn steer_unconfirmed_before_cancel_requeues_once() {
    steer_unconfirmed_before_backstop_cancel_requeues_once().await;
    steer_unconfirmed_before_operator_interrupt_requeues_once().await;
}

fn opencode_acp_question_transcript(sid: &str) -> String {
    let req0 = json!({
        "jsonrpc": "2.0",
        "id": 0,
        "method": "elicitation/create",
        "params": {
            "mode": "form",
            "sessionId": sid,
            "toolCallId": "call_q0",
            "message": "Questions",
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "q0": {
                        "type": "string",
                        "title": "Pick",
                        "description": "Pick?",
                        "oneOf": [
                            {"const": "opt_a", "title": "A", "description": "a"},
                            {"const": "opt_b", "title": "B", "description": "b"}
                        ]
                    },
                    "q0_custom": {
                        "type": "string",
                        "title": "Pick (other)",
                        "description": "Type your own answer"
                    },
                    "q1": {
                        "type": "array",
                        "title": "Tags",
                        "description": "Tags?",
                        "items": {
                            "anyOf": [
                                {"const": "tag_a", "title": "Alpha"},
                                {"const": "tag_b", "title": "Beta"}
                            ]
                        }
                    },
                    "q1_custom": {
                        "type": "string",
                        "title": "Tags (other)",
                        "description": "Other tag"
                    },
                    "q2": {
                        "type": "string",
                        "title": "Reason",
                        "description": "Why?"
                    }
                },
                "required": []
            }
        }
    });
    let req1 = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "elicitation/create",
        "params": {
            "mode": "form",
            "sessionId": sid,
            "toolCallId": "call_q1",
            "message": "Followup",
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "q0": {
                        "type": "string",
                        "title": "Note",
                        "description": "One line?"
                    }
                },
                "required": []
            }
        }
    });
    format!(
        "{}\n",
        [
            json!({"d": "<", "m": req0}).to_string(),
            json!({"d": ">", "m": {"id": 0}}).to_string(),
            json!({"d": "<", "m": req1}).to_string(),
            json!({"d": ">", "m": {"id": 1}}).to_string(),
        ]
        .join("\n")
    )
}

#[tokio::test]
async fn opencode_acp_questions_round_trip_through_harness() {
    let dir = tempfile::tempdir().unwrap();
    let seen_path = dir.path().join("seen-stdin.jsonl");
    let transcript_path = dir.path().join("questions-transcript.jsonl");
    let sid = "ses_oc_q_e2e";
    fs::write(&transcript_path, opencode_acp_question_transcript(sid)).unwrap();

    let mut script = vec![format!("#record {}", seen_path.display())];
    script.extend(opencode_acp_handshake(sid));
    script.push(format!("#transcript {}", transcript_path.display()));
    script.push(opencode_acp_text(sid, "questions done"));
    script.push(
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":20,"outputTokens":4,"totalTokens":24}}}"#
            .to_owned(),
    );
    script.extend(opencode_acp_settle_tail(100, 101, 0));

    let rig = rig_for(opencode_acp_engine(&[lines(&script)]));
    let session_id = rig
        .manager
        .create_session(create_spec("ask me"))
        .await
        .unwrap();

    let events = wait_until(&rig.store, &session_id, |ev| {
        ev.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    let first_q = events
        .iter()
        .find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        })
        .unwrap();
    let res = rig
        .harness
        .answer_question(
            &first_q,
            json!({
                "q0": {"other": "custom pick"},
                "q1": {"selected": ["Alpha", "Beta"], "other": "Gamma"},
                "q2": {"text": "because"}
            }),
        )
        .await
        .unwrap();
    assert_eq!(res, PendingResolution::Blocking);

    let events = wait_until(&rig.store, &session_id, |ev| {
        ev.iter()
            .filter(|e| matches!(e, Event::QuestionAsked(_)))
            .count()
            >= 2
    })
    .await;
    let second_q = events
        .iter()
        .filter_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        })
        .nth(1)
        .unwrap();
    let res = rig
        .harness
        .answer_question(&second_q, json!("shorthand reply"))
        .await
        .unwrap();
    assert_eq!(res, PendingResolution::Blocking);

    let _ = wait_completed_within(&rig, &session_id, Duration::from_secs(10)).await;

    let seen: Vec<Value> = fs::read_to_string(&seen_path)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let reply0 = seen
        .iter()
        .find(|v| v.get("id") == Some(&json!(0)) && v.get("result").is_some())
        .expect("missing reply for elicitation id 0");
    assert_eq!(reply0["result"]["action"], "accept");
    assert!(reply0["result"]["content"].get("q0").is_none());
    assert_eq!(reply0["result"]["content"]["q0_custom"], "custom pick");
    assert_eq!(reply0["result"]["content"]["q1"], json!(["tag_a", "tag_b"]));
    assert_eq!(reply0["result"]["content"]["q1_custom"], "Gamma");
    assert_eq!(reply0["result"]["content"]["q2"], "because");

    let reply1 = seen
        .iter()
        .find(|v| v.get("id") == Some(&json!(1)) && v.get("result").is_some())
        .expect("missing reply for elicitation id 1");
    assert_eq!(reply1["result"]["action"], "accept");
    assert_eq!(reply1["result"]["content"]["q0"], "shorthand reply");
}

const STEERED: &str = "steered";

/// Steers one antigravity turn, which shows "at work" first, and returns
/// the prompts of all turns, those the CLI got in the first one, the
/// events, and how the session took the steer. The gate `STEERED` in `turn`
/// opens once the session has taken it.
async fn steer_antigravity(
    turn: &[String],
    later: &[String],
    steer: &str,
) -> (Vec<String>, Vec<String>, Vec<Event>, Delivery) {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin");
    let mut script = vec![format!("#record {}", recorded.display())];
    script.extend(agy::handshake());
    script.extend(antigravity_mark("at work"));
    script.extend_from_slice(turn);
    let scripts = [&[lines(&script)][..], later].concat();
    let rig = rig_for(antigravity_engine(&scripts));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "at work").await;
    // A question that is on its way is read before the steer comes.
    if turn.iter().any(|line| line.contains("elicitation/create")) {
        wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
        })
        .await;
    }
    let taken = rig.manager.steer(&sid, None, steer, false).await.unwrap();
    rig.runner.open_gate(STEERED);
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(30)).await;
    let prompts = rig.engine.specs().into_iter().map(|s| s.prompt).collect();
    (prompts, sent_prompts(&recorded), events, taken.delivery)
}

fn result_text(events: &[Event]) -> Option<&str> {
    events.iter().rev().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    })
}

/// The steer stays in the turn it was written into.
async fn antigravity_takes(name: &str, turn: Vec<String>, result: &str) {
    let (turns, prompts, events, _) = steer_antigravity(&turn, &[], ANTIGRAVITY_STEER).await;
    assert_eq!(turns, ["work"], "{name}: {events:#?}");
    assert_eq!(prompts, ["work", ANTIGRAVITY_STEER], "{name}");
    assert_eq!(result_text(&events), Some(result), "{name}");
}

/// The steer runs once in a turn of its own. `written` tells whether the
/// first turn had it on its stdin.
async fn antigravity_requeues(name: &str, turn: Vec<String>, crashed: bool, written: bool) {
    let mut later = vec![agy::resumed_done("handled it")];
    if crashed {
        later.push(agy::resumed_done("handled it"));
    }
    let (turns, prompts, events, _) = steer_antigravity(&turn, &later, ANTIGRAVITY_STEER).await;
    assert_eq!(prompts.len(), 1 + usize::from(written), "{name}");
    assert_eq!(turns.len(), 2 + usize::from(crashed), "{name}: {events:#?}");
    let runs = turns.iter().filter(|p| p.contains(ANTIGRAVITY_STEER));
    assert_eq!(runs.count(), 1, "{name}: {turns:?}");
    assert_eq!(result_text(&events), Some("handled it"), "{name}");
}

async fn antigravity_steers_are_delivered_once() {
    let steer_read = || format!("#await session/prompt {}", agy::STEER_ID);
    let end = |id: u64| agy::ended_as(id, "end_turn");
    let turn = |parts: &[&[String]]| parts.concat();
    let exchange = |name: &str| {
        let play = format!("#transcript {}", agy::exchange(name).display());
        vec![play, "#drain".to_owned()]
    };
    let answered = turn(&[
        &agy::answer(3, "saw it"),
        &[end(agy::STEER_ID), "#drain".to_owned()],
    ]);
    // The CLI ends the older prompt by itself before it reads the steer, and
    // the session gets that result after it has written the steer.
    let at_the_end = turn(&[
        &agy::answer(1, "done"),
        &[gate_line(STEERED), agy::ended("end_turn"), steer_read()],
        &answered,
    ]);
    let crash = turn(&[&[steer_read(), "#exit 1".to_owned()]]);
    let crash_after = turn(&[&[steer_read(), end(agy::PROMPT_ID), "#exit 1".to_owned()]]);
    let refused = turn(&[
        &[steer_read(), agy::refused(agy::STEER_ID)],
        &agy::answer(1, "done"),
        &[agy::ended("end_turn"), "#drain".to_owned()],
    ]);
    let asking = turn(&[
        &agy::asks("q1"),
        &[gate_line(STEERED), agy::asked("q1", "completed")],
        &agy::answer(3, "done"),
        &[agy::ended("end_turn"), "#drain".to_owned()],
    ]);
    let slash = async |steer: &str, parked: bool| {
        let waiting = turn(&[&[agy::command("c1", 500)], &agy::answer(1, "waiting")]);
        let turn = turn(&[
            if parked { &waiting } else { &[] },
            &[steer_read(), agy::ended("end_turn")],
            &answered,
        ]);
        let (turns, prompts, events, taken) = steer_antigravity(&turn, &[], steer).await;
        assert_eq!(turns, ["work"], "{steer}: {events:#?}");
        assert_eq!(taken, Delivery::Injected);
        // The CLI drops the character, so the model reads the text alone.
        assert_eq!(prompts, ["work".to_owned(), format!("\u{200b}{steer}")]);
        assert_eq!(result_text(&events), Some("saw it"));
    };
    let survives = async {
        let later = [agy::resumed_done("went on")];
        let (turns, prompts, events, _) =
            steer_antigravity(&crash_after, &later, ANTIGRAVITY_STEER).await;
        assert_eq!(prompts, ["work", ANTIGRAVITY_STEER]);
        assert_eq!(turns.len(), 2, "{events:#?}");
        assert!(!turns[1].contains(ANTIGRAVITY_STEER), "{turns:?}");
    };
    tokio::join!(
        antigravity_takes("tool", exchange("steer-during-tool"), "STEER-ANSWER"),
        antigravity_takes("answer", exchange("steer-during-answer"), "STEER-ANSWER"),
        antigravity_takes("chunk", exchange("steer-after-last-chunk"), "STEER-ANSWER"),
        antigravity_takes("parked", exchange("steer-while-parked"), "STEER-2"),
        antigravity_takes("end of the turn", at_the_end, "saw it"),
        antigravity_requeues("refused", refused, false, true),
        antigravity_requeues("crash before a word", crash, true, true),
        antigravity_requeues("open question", asking, false, false),
        survives,
        slash("/compact", false),
        slash("/usage", false),
        slash("/goal finish it", false),
        slash("/compact", true),
        slash("/usage", true),
        slash("/goal finish it", true),
    );
}

/// The CLI never answers a steer that waited while a model call failed.
/// The turn ends as failed two seconds after the error text, and keeps the
/// cause of the failure. The steer is in the conversation by then.
#[tokio::test]
async fn antigravity_unanswered_steer_is_cancelled() {
    let run = async |name: &str, log: Option<&str>| {
        let dir = tempfile::tempdir().unwrap();
        let (pids, recorded) = (dir.path().join("pids"), dir.path().join("stdin"));
        let mut script = vec![
            format!("#child {} ignore-term hold", pids.display()),
            format!("#record {}", recorded.display()),
        ];
        script.extend(agy::handshake());
        script.extend(log.map(|line| format!("#stderr {line}")));
        script.extend(antigravity_mark("at work"));
        script.push(format!("#transcript {}", agy::exchange(name).display()));
        script.push("#drain".to_owned());
        let rig = rig_for(antigravity_engine(&[
            lines(&script),
            agy::resumed_done("went on"),
        ]));
        let mut spec = create_spec("work");
        spec.policies = Some(no_retry_policies(60));
        let sid = rig.manager.create_session(spec).await.unwrap();
        let procs = listed(&pids, 1).await;
        wait_text(&rig.store, &sid, "at work").await;
        let started = tokio::time::Instant::now();
        let taken = rig.manager.steer(&sid, None, ANTIGRAVITY_STEER, false);
        assert_eq!(taken.await.unwrap().delivery, Delivery::Injected, "{name}");
        let events = wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| {
                matches!(
                    e,
                    Event::EngineDied(_) | Event::EngineRetrying(_) | Event::RateLimited(_)
                )
            })
        })
        .await;
        let took = started.elapsed();
        assert!(
            (Duration::from_secs(2)..Duration::from_secs(5)).contains(&took),
            "{name}: took {took:?}"
        );
        assert_gone(&procs).await;
        let frames = sent(&recorded);
        assert_eq!(frames.last().unwrap()["method"], "session/cancel", "{name}");
        assert_eq!(sent_prompts(&recorded), ["work", ANTIGRAVITY_STEER]);
        // Whatever runs next, the steer is not sent again.
        let turns = rig.engine.specs();
        let again = turns
            .iter()
            .filter(|t| t.prompt.contains(ANTIGRAVITY_STEER));
        assert_eq!(again.count(), 0, "{name}");
        rig.manager.kill(&sid).await.unwrap();
        events
    };
    let quota_log = "E1225 04:11:24 305 errorreport.go:271] agent executor error: Error 429, \
                     Message: quota, Details: \
                     [map[metadata:map[quotaResetTimeStamp:2099-01-01T00:00:00Z]]]";
    let (login, overload, quota) = tokio::join!(
        run("steer-then-error-401", None),
        run("steer-then-error-503", None),
        run("steer-then-quota", Some(quota_log)),
    );
    assert!(
        login.iter().any(|e| matches!(
            e,
            Event::EngineDied(d) if d.detail.contains("failed turn")
        )),
        "{login:#?}"
    );
    assert!(
        login
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.message.contains("login expired"))),
        "{login:#?}"
    );
    assert!(
        overload
            .iter()
            .any(|e| matches!(e, Event::EngineRetrying(r) if r.retry_at.is_some())),
        "{overload:#?}"
    );
    assert!(
        quota.iter().any(|e| matches!(
            e,
            Event::RateLimited(l) if l.reset_at.as_deref() == Some("2099-01-01T00:00:00Z")
        )),
        "{quota:#?}"
    );
}

/// Runs an antigravity turn that plays a captured question, answers it with
/// `answer` unless it is left to expire, and returns the CLI's reply and
/// the events.
async fn ask_antigravity(name: &str, answer: Option<Value>) -> (Value, Vec<Event>) {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("stdin");
    let mut script = vec![format!("#record {}", recorded.display())];
    script.extend(agy::handshake());
    script.push(format!("#transcript {}", agy::exchange(name).display()));
    script.push("#drain".to_owned());
    let rig = rig_for(antigravity_engine(&[lines(&script)]));
    let mut spec = create_spec("ask me");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            ttl_s: answer.is_none().then_some(1),
            ..QuestionPolicy::default()
        }),
        ..no_retry_policies(60)
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let asked = |events: &[Event]| {
        events.iter().find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        })
    };
    let events = wait_until(&rig.store, &sid, |events| asked(events).is_some()).await;
    if let Some(answer) = answer {
        let id = asked(&events).unwrap();
        let answered = rig.harness.answer_question(&id, answer).await.unwrap();
        assert_eq!(answered, PendingResolution::Blocking);
    }
    let events = wait_completed_within(&rig, &sid, Duration::from_secs(10)).await;
    assert_eq!(result_text(&events), Some("AFTER-ASK"), "{name}");
    let frames = sent(&recorded);
    let mut replies = frames.iter().filter(|frame| frame["id"] == "1");
    let reply = replies.next().unwrap()["result"].clone();
    assert_eq!(replies.next(), None, "{name}: one reply");
    (reply, events)
}

#[tokio::test]
async fn antigravity_questions_round_trip_through_harness() {
    let (choices, texts, one, expired) = tokio::join!(
        ask_antigravity(
            "question-answered",
            Some(json!({
                "q1": {"selected": ["Red"]},
                "q2": {"selected": ["A", "C"], "other": "zed, with \"quotes\""},
            })),
        ),
        ask_antigravity(
            "question-other-text",
            Some(json!({"q1": {"other": "Green"}, "q2": {"other": "D"}})),
        ),
        ask_antigravity(
            "question-answered",
            Some(json!({"q2": {"selected": ["B"]}})),
        ),
        ask_antigravity("question-declined", None),
    );
    let accepted = |content: Value| json!({"action": "accept", "content": content});
    assert_eq!(
        choices.0,
        accepted(json!({"q1": "1", "q2": ["1", "3"], "q2_other": "zed, with \"quotes\""}))
    );
    assert_eq!(
        texts.0,
        accepted(json!({"q1_other": "Green", "q2_other": "D"}))
    );
    assert_eq!(one.0, accepted(json!({"q2": ["2"]})));
    assert_eq!(expired.0, json!({"action": "decline"}));
    let expiries = |events: &[Event]| {
        let expired = events
            .iter()
            .filter(|e| matches!(e, Event::QuestionExpired(_)));
        expired.count()
    };
    assert_eq!(expiries(&expired.1), 1);
    assert_eq!(expiries(&choices.1), 0);
}

#[tokio::test]
async fn explicit_stops_survive_the_budget_interrupt() {
    use ctx::wire::StopCause;
    for (reason, cause) in [
        ("refusal", StopCause::Refusal),
        ("max_tokens", StopCause::OutputLimit),
        ("other", StopCause::Unknown),
    ] {
        let mut script = agy::handshake();
        script.extend([
            agy::count(1_040_000, 0, 50),
            "#await session/cancel".to_owned(),
            agy::ended_as(agy::PROMPT_ID, reason),
            "#drain".to_owned(),
        ]);
        let rig = tokio::task::spawn_blocking(move || {
            rig_for(antigravity_engine(&[
                lines(&script),
                agy::resumed_done("unexpected"),
            ]))
        })
        .await
        .unwrap();
        let mut spec = create_spec("work");
        spec.policies = Some(Policies {
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                steps: Vec::new(),
                ..ContextBudget::default()
            })),
            ..Policies::default()
        });
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_until(&rig.store, &sid, |events| {
            events
                .iter()
                .any(|event| matches!(event, Event::AgentFinished(_) | Event::EngineDied(_)))
        })
        .await;
        assert!(
            events.iter().any(
                |event| matches!(event, Event::AgentFinished(f) if f.stop_cause == Some(cause))
            ),
            "{events:?}"
        );
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::EngineDied(_) | Event::SessionResult(_)))
        );
        assert_eq!(rig.engine.specs().len(), 1);
    }
}

#[tokio::test]
async fn native_steer_written_before_turn_end_is_recorded_once() {
    struct Release<'a>(&'a common_fake::GateStore);
    impl Drop for Release<'_> {
        fn drop(&mut self) {
            self.0.release();
        }
    }
    let (dir, rig) = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let mut script = handshake();
        script.extend([
            format!("#pid {}", dir.path().join("pid").display()),
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
            format!("#record {}", dir.path().join("stdin").display()),
            "#await turn/steer".to_owned(),
            gate_line("finish"),
            r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
            r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
            "#drain".to_owned(),
        ]);
        (dir, common_fake::gated_engine(app_engine(&[lines(&script)]), "late"))
    }).await.unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let procs = listed(&dir.path().join("pid"), 1).await;
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;
    let manager = rig.manager.clone();
    let id = sid.clone();
    let steer = tokio::spawn(async move { manager.steer(&id, Some("a2"), "late", false).await });
    let release = Release(&rig.gate);
    wait_until(&rig.store, &sid, |_| rig.gate.parked()).await;
    rig.runner.open_gate("finish");
    assert_gone(&procs).await;
    drop(release);
    assert_eq!(steer.await.unwrap().unwrap().delivery, Delivery::Injected);
    let stdin = tokio::fs::read_to_string(dir.path().join("stdin"))
        .await
        .unwrap();
    assert!(stdin.contains("late"));
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        events
            .iter()
            .filter(
                |e| matches!(e, Event::AgentSteered(s) if s.agent_id == "a2" && s.text == "late")
            )
            .count(),
        1
    );
    assert_eq!(events.iter().filter(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.injected && i.text == "late")).count(), 1);
}

fn assert_no_native_steer(events: &[Event]) {
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentSteered(s) if s.agent_id == "a2"))
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.injected))
    );
}

#[tokio::test]
async fn native_steer_after_process_exit_leaves_no_delivery_records() {
    let (dir, rig) = tokio::task::spawn_blocking(|| {
    let dir = tempfile::tempdir().unwrap();
    let pid = dir.path().join("pid");
    let mut script = vec![format!("#pid {}", pid.display()), gate_line("start")];
    script.extend(handshake());
    script.extend([
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
        gate_line("finish"),
        r#"{"method":"turn/completed","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"completed"}}}"#.to_owned(),
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
    ]);
    let rig = rig_for(app_engine(&[lines(&script)]));
        (dir, rig)
    }).await.unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let procs = listed(&dir.path().join("pid"), 1).await;
    rig.runner.open_gate("start");
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;
    assert_gone(&procs).await;
    let result = rig.manager.steer(&sid, Some("a2"), "late", false).await;
    rig.runner.open_gate("finish");
    std::assert_matches!(result, Err(ctx::session::SessionError::NotSteerable { .. }));
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_no_native_steer(&events);
}

#[tokio::test]
async fn eof_keeps_explicit_stops_with_an_outstanding_prompt() {
    let mut ag = agy::handshake();
    ag.extend(antigravity_mark("ready"));
    ag.extend([
        format!("#await session/prompt {}", agy::STEER_ID),
        agy::ended("refusal"),
        "#exit 1".to_owned(),
    ]);
    let mut grok = grok_handshake();
    grok.extend([
        grok_text("ready"),
        json!({"jsonrpc":"2.0","method":"_x.ai/session_notification","params":{
            "sessionId":GROK_SID,"update":{"sessionUpdate":"response_completed","usage":{"output_tokens":2}}
        }}).to_string(),
        "#await _x.ai/interject 1000001".to_owned(),
        r#"{"jsonrpc":"2.0","id":1000001,"result":{"result":{"status":"queued"}}}"#.to_owned(),
        grok_turn_completed("p-1", 1000, 250, 20),
        json!({"jsonrpc":"2.0","method":"_x.ai/queue/changed","params":{
            "sessionId":GROK_SID,"entries":[],"runningPromptId":"interject-fallback-1","runningText":"more"
        }}).to_string(),
        grok_turn_completed("interject-fallback-1", 30, 0, 5).replace("end_turn", "refusal"),
        "#exit 1".to_owned(),
    ]);
    for (engine, usage) in [
        (antigravity_engine(&[lines(&ag)]), (1000, 50)),
        (grok_acp_engine(&[lines(&grok)]), (1030, 25)),
    ] {
        let rig = rig_for(engine);
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        wait_text(&rig.store, &sid, "ready").await;
        let steer = rig.manager.steer(&sid, None, "more", false).await.unwrap();
        assert_eq!(steer.delivery, Delivery::Injected);
        let events = wait_until(&rig.store, &sid, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::EngineDied(_) | Event::AgentFinished(_)))
        })
        .await;
        assert!(
            !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "{events:?}"
        );
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.stop_cause == Some(ctx::wire::StopCause::Refusal))));
        let billed = events.iter().find_map(|e| match e {
            Event::Usage(u) => Some((u.input_tokens, u.output_tokens)),
            _ => None,
        });
        assert_eq!(billed, Some(usage));
        assert_eq!(rig.engine.specs().len(), 1);
    }
}

#[tokio::test]
async fn native_steer_racing_kill_keeps_the_written_receipt() {
    let (dir, rig) = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let mut script = handshake();
        script.extend([
            r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#.to_owned(),
            format!("#record {}", dir.path().join("stdin").display()),
            "#await turn/steer".to_owned(),
            format!("#pid {}", dir.path().join("received").display()),
            "#drain".to_owned(),
        ]);
        (dir, common_fake::gated_engine(app_engine(&[lines(&script)]), "stop during delivery"))
    }).await.unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"))
    })
    .await;
    rig.manager.session_state(&sid).await.unwrap();
    let release = async {
        let received = tokio::time::timeout(Duration::from_secs(5), async {
            while !rig.gate.parked()
                || !tokio::fs::try_exists(dir.path().join("received"))
                    .await
                    .unwrap()
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        rig.gate.release();
        received.unwrap();
    };
    let (reply, killed, ()) = tokio::join!(
        biased;
        rig.manager.steer(&sid, Some("a2"), "during kill", false),
        rig.manager.kill_with_reason(&sid, "stop during delivery"),
        release,
    );
    killed.unwrap();
    let stdin = tokio::fs::read_to_string(dir.path().join("stdin"))
        .await
        .unwrap();
    assert_eq!(stdin.matches("during kill").count(), 1);
    assert_eq!(reply.unwrap().delivery, Delivery::Injected);
    let events = wait_state(&rig.store, &sid, SessionState::Killed).await;
    assert_eq!(events.iter().filter(|e| matches!(e, Event::AgentSteered(s) if s.agent_id == "a2" && s.text == "during kill")).count(), 1);
    assert_eq!(events.iter().filter(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.injected && i.text == "during kill")).count(), 1);
}

#[tokio::test]
async fn captured_claude_child_kill_survives_adoption() {
    use ctx::wire::StopCause;
    let rig = tokio::task::spawn_blocking(|| {
        rig_for(claude_engine(&[include_str!(
            "fixtures/claude/bgwait-agent.jsonl"
        )
        .to_owned()]))
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let child = events
        .iter()
        .find_map(|e| match e {
            Event::AgentFinished(f) if f.agent_id == "a2" => Some(f),
            _ => None,
        })
        .unwrap();
    assert_eq!(child.status, AgentStatus::Failed);
    assert_eq!(child.message.as_deref(), Some("stopped: kid"));
    assert_eq!(child.stop_cause, Some(StopCause::Interrupted));
    drop(rig.manager);
    drop(rig.harness);
    let manager = ctx::session::SessionManager::new(
        rig.store.clone(),
        Arc::new(ctx::server::EventHub::default()),
        rig.runner,
        ManagerConfig::default(),
    );
    manager.register_engine(rig.engine);
    manager.adopt_session(&sid).await.unwrap();
    manager.session_state(&sid).await.unwrap();
    let meta = tokio::task::spawn_blocking(move || rig.store.read_meta(&sid).unwrap())
        .await
        .unwrap();
    let row = &meta.agents["a2"];
    assert_eq!(row.status, Some(child.status));
    assert_eq!(row.stop_cause, child.stop_cause);
}
