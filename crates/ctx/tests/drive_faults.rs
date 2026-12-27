//! End-to-end fault coverage per engine drive: mid-prompt EOF, work left at
//! turn end, single-settle interrupts, and late-steer delivery races.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::{SteerAdvert, SteerClass};
use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::wire::{
    AgentStatus, ContextBudget, ContextBudgetPolicy, Delivery, EngineDeathPolicy, Event, Policies,
    SessionState,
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
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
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

#[tokio::test]
async fn background_work_follows_the_table() {
    background_wait_and_nudge().await;
    background_ceiling_completes_with_usage_and_cleans_tree().await;
    open_commands_end_with_log_and_tree_cleanup().await;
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

#[tokio::test]
async fn interrupt_settles_once_per_drive() {
    interrupt_app_server_scenarios().await;
    interrupt_exec_during_tool().await;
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

#[tokio::test]
async fn late_steer_is_delivered_once() {
    steer_into_background_wait_uses_turn_start().await;
    steer_rejected_at_turn_end_requeues_once().await;
    steer_unconfirmed_before_crash_requeues_once().await;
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
