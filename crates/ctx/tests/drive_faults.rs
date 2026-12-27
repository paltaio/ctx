//! End-to-end fault coverage per engine drive: mid-prompt EOF, work left at
//! turn end, single-settle interrupts, and late-steer delivery races.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::{SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{
    AgentStatus, ContextBudget, ContextBudgetPolicy, Delivery, EngineDeathPolicy, Event, Policies,
    SessionState, TaskPhase,
};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_process;

use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, gate_line, lines, rig_with, sleep_line,
    wait_state, wait_text, wait_until,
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
        r#"{"type":"assistant","message":{"id":"m-0","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"tool_use","id":"toolu_a1","name":"Agent","input":{"description":"kid","run_in_background":true}}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"ag-1","task_type":"local_agent","description":"kid"}]}"#.to_owned(),
        r#"{"type":"system","subtype":"task_started","task_id":"ag-1","task_type":"local_agent","is_backgrounded":true,"tool_use_id":"toolu_a1","description":"kid"}"#.to_owned(),
        r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_a1","content":"launched"}]}}"#.to_owned(),
        r#"{"type":"system","subtype":"status","status":"requesting"}"#.to_owned(),
        claude_text("m-1", "parent answer"),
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
    assert_gone(&procs).await;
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
        },
        async {
            claude_background_agent_waits_and_wakes().await;
            claude_background_ceiling_completes_with_usage_and_cleans_tree().await;
        },
        claude_background_shell_settles_at_five_seconds_and_cleans_tree(),
        claude_background_shell_kills_before_delayed_wake_turn(),
        grok_acp_requested_command_settles_at_five_seconds_and_cleans_tree(),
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
        wait_text(&rig.store, &sid, marker).await;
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
    wait_text(&rig.store, &sid, "handled steer one").await;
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
    let rig = rig_with(
        app_engine(&[
            lines(&t1),
            lines(&[final_line("handed off").as_str(), EXIT_OK]),
            lines(&[final_line("handled steer").as_str(), EXIT_OK]),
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
