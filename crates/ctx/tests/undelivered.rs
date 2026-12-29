//! Input that never reached the engine's conversation is sent again
//! instead of a nudge, across engine deaths, waits, and daemon restarts.
//! No daemon death delivers an input twice. One before the queue is stored
//! without the input delivers it after the restart; from then on the input
//! counts as delivered, also while the turn's process is still starting.
//! Prompts are read from the turns the engine was given.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, SteerAdvert, SteerClass};
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::server::EventHub;
use ctx::session::{
    AgentJoin, ManagerConfig, PendingKind, ProcessRunner, SessionManager, SpawnSpec,
};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{
    AgentDefinition, Caps, EngineDeathPolicy, Event, Policies, RateLimitAction, RateLimitPolicy,
    SessionCreate, SessionState,
};
use tempfile::TempDir;

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "only wait requests run here")]
mod common_helper;
#[path = "common/release_state.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_release_state;

use common_antigravity as agy;
use common_events::completions;
use common_fake::{
    EXIT_FAILED, EXIT_OK, FaultStore, NUDGE, RecordingRunner, ScriptEngine, create_spec,
    final_line, gate_line, input_seq, lines, listing, overload_line, rate_limit_line, root_turns,
    seq_log, session_line, sleep_line, spawn_spec, text_line, two_engine_spec, usage_line,
    wait_root_row, wait_state, wait_text, wait_until,
};
use common_release_state::{KEYED, materialize};

const WORK: &str = "do the work";
const GO_ON: &str = "go on with it here";
const RESULT_NUDGE: &str = "[ctx] You have not submitted a result. Submit your final answer now \
    by piping it as JSON through `ctx result` (stdin or --file) so it validates against the \
    session's result schema.";
const UNDELIVERED: &str = r#"{"input_undelivered":true}"#;
const LOST: &str = r#"{"lost_session":true}"#;

/// What keeps a turn's input from its conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cause {
    /// The parser says so, in a turn that announced a session of its own.
    Reported,
    Spawn,
    /// The conversation the turn resumes is gone.
    LostSession,
}

const CAUSES: [Cause; 3] = [Cause::Reported, Cause::Spawn, Cause::LostSession];

impl Cause {
    /// The script of a turn that fails for it. A failed spawn never plays
    /// its script.
    fn script(self) -> String {
        match self {
            Self::Reported => lines(&[&session_line("es-stray"), UNDELIVERED, EXIT_FAILED]),
            Self::Spawn => lines(&[EXIT_OK]),
            Self::LostSession => lines(&[LOST, "#exit 1"]),
        }
    }

    /// Makes the daemon's spawn with that number fail when that is the
    /// cause.
    fn arm(self, daemon: &Daemon, spawn: usize) {
        if self == Self::Spawn {
            daemon.runner.fail_spawn(spawn);
        }
    }
}

fn done(text: &str) -> String {
    lines(&[
        session_line("es-1"),
        final_line(text),
        usage_line(0.0),
        EXIT_OK.to_owned(),
    ])
}

/// A state directory that outlives the daemons run over it.
struct World {
    store: Arc<FsStore>,
    fault: Arc<FaultStore>,
    dir: TempDir,
    /// How long a turn may stay silent.
    stall: Duration,
}

impl World {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        let fault = FaultStore::new(Arc::clone(&store));
        Self {
            store,
            fault,
            dir,
            stall: ManagerConfig::default().stall_timeout,
        }
    }

    /// A daemon whose store takes the world's faults.
    fn daemon(&self, engines: &[&Arc<ScriptEngine>]) -> Daemon {
        self.daemon_over(Arc::clone(&self.fault) as Arc<dyn Store>, engines)
    }

    /// The daemon that starts once the first one is gone.
    fn next_daemon(&self, first: Daemon, engines: &[&Arc<ScriptEngine>]) -> Daemon {
        drop(first);
        self.daemon_over(Arc::clone(&self.store) as Arc<dyn Store>, engines)
    }

    /// Policy seconds of a wait pass at 20 ms each.
    fn daemon_over(&self, store: Arc<dyn Store>, engines: &[&Arc<ScriptEngine>]) -> Daemon {
        let runner = RecordingRunner::new();
        let manager = Arc::new(SessionManager::new(
            store,
            Arc::new(EventHub::default()),
            Arc::clone(&runner) as Arc<dyn ProcessRunner>,
            ManagerConfig {
                rate_limit_unit: Duration::from_millis(20),
                state_dir: self.dir.path().to_owned(),
                stall_timeout: self.stall,
                ..ManagerConfig::default()
            },
        ));
        for engine in engines {
            manager.register_engine(Arc::clone(engine) as Arc<dyn Engine>);
        }
        Daemon {
            manager,
            runner,
            engine: Arc::clone(engines[0]),
        }
    }

    async fn completed(&self, sid: &str, times: usize) -> Vec<Event> {
        wait_until(&self.store, sid, |events| completions(events) == times).await
    }

    /// The texts of the root's stored queue.
    fn queue(&self, sid: &str) -> Vec<String> {
        let meta = self.store.read_meta(sid).unwrap();
        let queue = &meta.agents["a1"].queue;
        queue.iter().map(|entry| entry.text.clone()).collect()
    }

    async fn crashed(&self) {
        self.fault.wait_for_crash().await;
    }

    /// Waits for the crash, and until the session has done what the event
    /// it crashed at leads to.
    async fn crashed_under(&self, daemon: &Daemon, sid: &str) {
        self.crashed().await;
        daemon.manager.session_state(sid).await.unwrap();
    }
}

struct Daemon {
    manager: Arc<SessionManager>,
    runner: Arc<RecordingRunner>,
    /// The first engine, the one its sessions start on.
    engine: Arc<ScriptEngine>,
}

impl Daemon {
    async fn create(&self, spec: SessionCreate) -> String {
        self.manager.create_session(spec).await.unwrap()
    }

    async fn send(&self, sid: &str, text: &str) {
        self.manager
            .send(sid, None, text, None, None, None, true, false)
            .await
            .unwrap();
    }

    /// Queues `text` bound to another engine, or only the binding.
    async fn switch(&self, sid: &str, engine: &str, texts: &[&str]) {
        let texts = texts.iter().map(|text| (*text).to_owned()).collect();
        self.manager
            .run(
                sid,
                None,
                texts,
                Some("fake-1"),
                None,
                Some(engine),
                true,
                false,
            )
            .await
            .unwrap();
    }

    /// Waits until that many spawns were asked for, a parked one included.
    async fn spawns(&self, count: usize) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while self.runner.specs().len() < count {
            assert!(tokio::time::Instant::now() < deadline, "no spawn {count}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn prompts(&self) -> Vec<String> {
        self.engine.specs().into_iter().map(|s| s.prompt).collect()
    }

    /// The prompts of the turns whose process was started, for a daemon
    /// that ran one agent on one engine.
    fn spawned(&self) -> Vec<String> {
        let mut prompts = self.prompts();
        prompts.truncate(self.runner.specs().len());
        prompts
    }
}

fn deaths(events: &[Event]) -> Vec<u32> {
    let died = events.iter().filter_map(|e| match e {
        Event::EngineDied(d) => Some(d.attempt),
        _ => None,
    });
    died.collect()
}

fn attempts(resume_attempts: u32) -> Policies {
    Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    }
}

struct CodexUndeliveredCase {
    name: &'static str,
    app: bool,
    expected_thread: &'static str,
    fail_script: String,
    fail_spawn: bool,
    expect_original: bool,
}

fn codex_app_done(reply: &str) -> String {
    lines(&[
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#.to_owned(),
        r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#.to_owned(),
        format!(
            r#"{{"method":"item/completed","params":{{"item":{{"type":"agentMessage","id":"m-1","text":"{reply}"}},"threadId":"th-1","turnId":"tu-1"}}}}"#
        ),
        r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"completed"}}}"#.to_owned(),
        "#drain".to_owned(),
    ])
}

fn codex_exec_done(reply: &str) -> String {
    lines(&[
        r#"{"type":"thread.started","thread_id":"th-1"}"#.to_owned(),
        r#"{"type":"turn.started"}"#.to_owned(),
        format!(
            r#"{{"type":"item.completed","item":{{"id":"item_0","type":"agent_message","text":"{reply}"}}}}"#
        ),
        r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#.to_owned(),
    ])
}

fn codex_undelivered_cases() -> [CodexUndeliveredCase; 8] {
    [
        CodexUndeliveredCase {
            name: "codex app-server eof before turn/start reply",
            app: true,
            expected_thread: "th-1",
            fail_script: lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
            ]),
            fail_spawn: false,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex app-server resume error keeping thread",
            app: true,
            expected_thread: "th-1",
            fail_script: lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"error":{"code":-32603,"message":"failed to read thread"}}"#,
            ]),
            fail_spawn: false,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex app-server spawn failure",
            app: true,
            expected_thread: "th-1",
            fail_script: codex_app_done("unused"),
            fail_spawn: true,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex app-server lost session",
            app: true,
            expected_thread: "",
            fail_script: lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"error":{"code":-32600,"message":"no rollout found for thread id th-1"}}"#,
            ]),
            fail_spawn: false,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex exec resume error keeping thread",
            app: false,
            expected_thread: "th-1",
            fail_script: lines(&[
                "#stderr Error: thread/resume: thread/resume failed: failed to read thread",
                "#exit 1",
            ]),
            fail_spawn: false,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex exec spawn failure",
            app: false,
            expected_thread: "th-1",
            fail_script: codex_exec_done("unused"),
            fail_spawn: true,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex exec lost session",
            app: false,
            expected_thread: "",
            fail_script: lines(&[
                "#stderr Error: thread/resume: thread/resume failed: no rollout found for thread id th-1 (code -32600)",
                "#exit 1",
            ]),
            fail_spawn: false,
            expect_original: true,
        },
        CodexUndeliveredCase {
            name: "codex app-server failure after turn/start reply sends nudge",
            app: true,
            expected_thread: "th-1",
            fail_script: lines(&[
                r#"{"id":1,"result":{"userAgent":"codex"}}"#,
                r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
                r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
                r#"{"method":"turn/completed","params":{"threadId":"th-1","turn":{"id":"tu-1","status":"failed","error":{"message":"boom"}}}}"#,
                "#drain",
            ]),
            fail_spawn: false,
            expect_original: false,
        },
    ]
}

async fn run_codex_undelivered_arms() {
    for case in codex_undelivered_cases() {
        let world = World::new();
        let scripts = if case.app {
            vec![
                codex_app_done("ready"),
                case.fail_script,
                codex_app_done("worked"),
            ]
        } else {
            vec![
                codex_exec_done("ready"),
                case.fail_script,
                codex_exec_done("worked"),
            ]
        };
        let engine = if case.app {
            ScriptEngine::app_server(&scripts)
        } else {
            ScriptEngine::codex_parsed(&scripts)
        };
        let daemon = world.daemon(&[&engine]);
        if case.fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let retry_prompt = &daemon.prompts()[2];
        if case.expect_original {
            assert!(
                retry_prompt.ends_with(WORK),
                "{}: expected original text, got {retry_prompt:?}",
                case.name
            );
        } else {
            assert_eq!(retry_prompt, NUDGE, "{}", case.name);
        }
        let kept = (!case.expected_thread.is_empty()).then_some(case.expected_thread);
        assert_eq!(
            daemon.engine.specs()[2].engine_session.as_deref(),
            kept,
            "{}",
            case.name
        );
    }
}

fn claude_done(reply: &str) -> String {
    lines(&[
        r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#.to_owned(),
        format!(
            r#"{{"type":"assistant","message":{{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{{"type":"text","text":"{reply}"}}]}}}}"#
        ),
        format!(
            r#"{{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"{reply}","session_id":"01a2ab20-0000-7000-8000-000000000001","total_cost_usd":0.01,"modelUsage":{{"claude-haiku-4-5-20251001":{{"inputTokens":10,"outputTokens":2,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"contextWindow":200000}}}}}}"#
        ),
    ])
}

async fn run_claude_undelivered_arms() {
    let cases = [
        (
            "claude spawn failure",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            claude_done("unused"),
            true,
            true,
        ),
        (
            "claude lost session on resume",
            None,
            lines(&[
                r#"{"type":"result","subtype":"error_during_execution","is_error":true,"num_turns":0,"session_id":"01a2ab20-0000-7000-8000-000000000001","errors":["No conversation found with session ID: 01a2ab20-0000-7000-8000-000000000001"]}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "claude pre-init config error keeps session",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&[
                r#"{"type":"result","subtype":"error_during_execution","is_error":true,"num_turns":0,"session_id":"01a2ab20-0000-7000-8000-000000000001","errors":["Configuration error in /ctx/profile/claude/.claude.json"]}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "claude killed before init",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&["#signal KILL"]),
            false,
            true,
        ),
        (
            "claude failure after init sends nudge",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&[
                r#"{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
                r#"{"type":"result","subtype":"success","is_error":true,"num_turns":1,"terminal_reason":"api_error","api_error_status":500,"result":"API Error: 500 server error","session_id":"01a2ab20-0000-7000-8000-000000000001"}"#,
                "#exit 1",
            ]),
            false,
            false,
        ),
    ];
    for (name, expected_session, fail_script, fail_spawn, expect_original) in cases {
        let world = World::new();
        let scripts = vec![claude_done("ready"), fail_script, claude_done("worked")];
        let engine = ScriptEngine::claude_parsed(200_000, &scripts);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let retry_prompt = &daemon.prompts()[2];
        if expect_original {
            assert!(
                retry_prompt.ends_with(WORK),
                "{name}: expected original text, got {retry_prompt:?}"
            );
        } else {
            assert_eq!(retry_prompt, NUDGE, "{name}");
        }
        assert_eq!(
            daemon.engine.specs()[2].engine_session.as_deref(),
            expected_session,
            "{name}"
        );
    }
}

fn grok_exec_done(reply: &str) -> String {
    lines(&[
        r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#.to_owned(),
        format!(r#"{{"type":"text","data":"{reply}"}}"#),
        r#"{"type":"end","stopReason":"end_turn","sessionId":"01a2ab20-0000-7000-8000-000000000001","usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2},"total_cost_usd":0.001}"#.to_owned(),
    ])
}

async fn run_grok_undelivered_arms() {
    let cases = [
        (
            "grok exec spawn failure",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            grok_exec_done("unused"),
            true,
            true,
        ),
        (
            "grok exec lost session on resume (api key)",
            None,
            lines(&[
                r#"{"type":"error","message":"No session found with ID: 01a2ab20-0000-7000-8000-000000000001. Sessions saved to the session registry weren't searched."}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "grok exec lost session on resume (oauth)",
            None,
            lines(&[
                r#"{"type":"error","message":"No saved copy of session 01a2ab20-0000-7000-8000-000000000001 was found remotely."}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "grok exec pre-open restore error keeps session",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&[
                r#"{"type":"error","message":"Failed to restore session from remote: 503 Service Unavailable"}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "grok exec killed before the session opened",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&["#signal KILL"]),
            false,
            true,
        ),
        (
            "grok exec failure after start sends nudge",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&[
                r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#,
                r#"{"type":"error","message":"Internal error: {\"message\":\"API error (status 500 Internal Server Error): boom\",\"http_status\":500}"}"#,
                "#exit 1",
            ]),
            false,
            false,
        ),
    ];
    for (name, expected_session, fail_script, fail_spawn, expect_original) in cases {
        let world = World::new();
        let scripts = vec![
            grok_exec_done("ready"),
            fail_script,
            grok_exec_done("worked"),
        ];
        let engine = ScriptEngine::grok_parsed(&scripts);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let retry_prompt = &daemon.prompts()[2];
        if expect_original {
            assert!(
                retry_prompt.ends_with(WORK),
                "{name}: expected original text, got {retry_prompt:?}"
            );
        } else {
            assert_eq!(retry_prompt, NUDGE, "{name}");
        }
        assert_eq!(
            daemon.engine.specs()[2].engine_session.as_deref(),
            expected_session,
            "{name}"
        );
    }
}

fn grok_acp_done(reply: &str) -> String {
    lines(&[
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"01a2ab20-0000-7000-8000-000000000001"}}"#
            .to_owned(),
        "#await session/prompt 4".to_owned(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"{reply}"}}}}}}}}"#
        ),
        r#"{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"costUsdTicks":100}}}}"#
            .to_owned(),
        "#drain".to_owned(),
    ])
}

async fn run_grok_acp_undelivered_arms() {
    let cases = [
        (
            "grok acp spawn failure",
            None,
            grok_acp_done("unused"),
            true,
            true,
        ),
        (
            "grok acp initialize failure",
            None,
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32603,"message":"init failed"}}"#,
                "#drain",
            ]),
            false,
            true,
        ),
        (
            "grok acp session/new failure",
            None,
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                "#await session/new 2",
                r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32603,"message":"new session failed"}}"#,
                "#drain",
            ]),
            false,
            true,
        ),
        (
            "grok acp eof during handshake",
            None,
            lines(&[r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#]),
            false,
            true,
        ),
        (
            "grok acp failure after session/prompt sends nudge",
            Some("01a2ab20-0000-7000-8000-000000000001"),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#,
                "#await session/new 2",
                r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"01a2ab20-0000-7000-8000-000000000001"}}"#,
                "#await session/prompt 4",
                r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32603,"message":"Internal error","data":{"message":"API error (status 500 Internal Server Error): boom","http_status":500}}}"#,
                "#drain",
            ]),
            false,
            false,
        ),
    ];
    for (name, expected_session, fail_script, fail_spawn, expect_original) in cases {
        let world = World::new();
        let scripts = vec![fail_script, grok_acp_done("worked")];
        let engine = ScriptEngine::grok_acp(&scripts);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(1);
        }
        let sid = daemon.create(create_spec(WORK)).await;
        world.completed(&sid, 1).await;

        let retry_prompt = &daemon.prompts()[1];
        if expect_original {
            assert!(
                retry_prompt.ends_with(WORK),
                "{name}: expected original text, got {retry_prompt:?}"
            );
        } else {
            assert_eq!(retry_prompt, NUDGE, "{name}");
        }
        assert_eq!(
            daemon.engine.specs()[1].engine_session.as_deref(),
            expected_session,
            "{name}"
        );
    }
}

fn opencode_run_done(reply: &str) -> String {
    lines(&[
        r#"{"type":"step_start","timestamp":1,"sessionID":"ses_01a2ab20000070008000000000000001","part":{"id":"prt_1","type":"step-start"}}"#.to_owned(),
        format!(
            r#"{{"type":"text","timestamp":2,"sessionID":"ses_01a2ab20000070008000000000000001","part":{{"id":"prt_2","type":"text","text":"{reply}"}}}}"#
        ),
        r#"{"type":"step_finish","timestamp":3,"sessionID":"ses_01a2ab20000070008000000000000001","part":{"id":"prt_3","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}}}}"#.to_owned(),
    ])
}

async fn run_opencode_run_undelivered_arms() {
    let sid_oc = "ses_01a2ab20000070008000000000000001";
    let cases = [
        (
            "opencode run spawn failure",
            Some(sid_oc),
            opencode_run_done("unused"),
            true,
            true,
        ),
        (
            "opencode run lost session on resume",
            None,
            lines(&["#stderr CTX_OPENCODE_SESSION_NOT_FOUND", "#exit 66"]),
            false,
            true,
        ),
        (
            "opencode run lookup failure keeps session",
            Some(sid_oc),
            lines(&[
                "#stderr CTX_OPENCODE_LOOKUP_FAILED",
                "#stderr Error: database disk image is malformed",
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "opencode run pre-session error keeps session",
            Some(sid_oc),
            lines(&[
                r#"{"type":"error","timestamp":1,"sessionID":"","error":{"type":"unknown","message":"Expected a string starting with \"ses\""}}"#,
                "#exit 1",
            ]),
            false,
            true,
        ),
        (
            "opencode run failure after step_start sends nudge",
            Some(sid_oc),
            lines(&[
                r#"{"type":"step_start","timestamp":1,"sessionID":"ses_01a2ab20000070008000000000000001","part":{"id":"prt_1","type":"step-start"}}"#,
                r#"{"type":"error","timestamp":2,"sessionID":"ses_01a2ab20000070008000000000000001","error":{"type":"provider.internal","message":"boom","status":500}}"#,
                "#exit 1",
            ]),
            false,
            false,
        ),
    ];
    for (name, expected_session, fail_script, fail_spawn, expect_original) in cases {
        let world = World::new();
        let scripts = vec![
            opencode_run_done("ready"),
            fail_script,
            opencode_run_done("worked"),
        ];
        let engine = ScriptEngine::opencode_parsed(&scripts);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let retry_prompt = &daemon.prompts()[2];
        if expect_original {
            assert!(
                retry_prompt.ends_with(WORK),
                "{name}: expected original text, got {retry_prompt:?}"
            );
        } else {
            assert_eq!(retry_prompt, NUDGE, "{name}");
        }
        assert_eq!(
            daemon.engine.specs()[2].engine_session.as_deref(),
            expected_session,
            "{name}"
        );
    }
}

/// A first turn that dies before its engine session is known leaves no
/// conversation a nudge could continue.
#[tokio::test]
async fn a_first_turn_that_dies_without_a_session_sends_its_input_again() {
    let opened = r#"{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}"#;
    let grok_text = r#"{"type":"text","data":"working on it"}"#;
    let grok_500 = r#"{"type":"error","message":"Internal error: {\"message\":\"API error (status 500 Internal Server Error): boom\",\"http_status\":500}","usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2},"total_cost_usd":0.25}"#;
    let grok_503 = r#"{"type":"error","message":"Internal error: {\"message\":\"API error (status 503 Service Unavailable): busy\",\"http_status\":503}"}"#;
    let grok: fn(&[String]) -> Arc<ScriptEngine> = ScriptEngine::grok_parsed;
    let claude: fn(&[String]) -> Arc<ScriptEngine> =
        |scripts| ScriptEngine::claude_parsed(200_000, scripts);
    let opencode: fn(&[String]) -> Arc<ScriptEngine> = ScriptEngine::opencode_parsed;
    let cases = [
        (
            "grok exec, empty stdout",
            grok,
            lines(&["#exit 1"]),
            grok_exec_done("worked"),
        ),
        (
            "grok exec, killed after some text",
            grok,
            lines(&[opened, grok_text, "#signal KILL"]),
            grok_exec_done("worked"),
        ),
        (
            "grok exec, server error",
            grok,
            lines(&[opened, grok_text, grok_500, "#exit 1"]),
            grok_exec_done("worked"),
        ),
        (
            "grok exec, overloaded",
            grok,
            lines(&[opened, grok_503, "#exit 1"]),
            grok_exec_done("worked"),
        ),
        (
            "claude, empty stdout",
            claude,
            lines(&["#stderr crashed at startup", "#exit 1"]),
            claude_done("worked"),
        ),
        (
            "opencode run, empty stdout",
            opencode,
            lines(&["#stderr crashed at startup", "#exit 1"]),
            opencode_run_done("worked"),
        ),
    ];
    for (name, engine, dies, works) in cases {
        let world = World::new();
        let engine = engine(&[dies, works]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        let events = world.completed(&sid, 1).await;

        assert_eq!(daemon.prompts(), [WORK, WORK], "{name}");
        assert_eq!(engine.specs()[1].engine_session, None, "{name}");
        assert!(world.queue(&sid).is_empty(), "{name}");
        let costs: Vec<f64> = events
            .iter()
            .filter_map(|e| match e {
                Event::Usage(u) => u.cost_usd,
                _ => None,
            })
            .collect();
        // What the dead turn spent still counts.
        assert_eq!(
            costs.contains(&0.25),
            name == "grok exec, server error",
            "{name}: {costs:?}"
        );
    }
}

/// With its engine session known, the conversation holds the input.
#[tokio::test]
async fn a_first_turn_that_dies_with_a_session_sends_the_nudge() {
    let world = World::new();
    let engine = ScriptEngine::new(&[lines(&[&session_line("es-1"), EXIT_FAILED]), done("worked")]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;

    assert_eq!(daemon.prompts(), [WORK, NUDGE]);
    assert_eq!(engine.specs()[1].engine_session.as_deref(), Some("es-1"));
}

#[tokio::test]
async fn undelivered_input_is_sent_again() {
    for cause in CAUSES {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("ready"), cause.script(), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        cause.arm(&daemon, 2);
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;

        daemon.send(&sid, WORK).await;
        let events = world.completed(&sid, 2).await;

        assert_eq!(daemon.prompts(), ["set up", WORK, WORK], "{cause:?}");
        let log = seq_log(&world.store, &sid);
        let work = listing(&[input_seq(&log, WORK)]);
        let set_up = listing(&[input_seq(&log, "set up")]);
        assert_eq!(root_turns(&log), [set_up, work.clone(), work], "{cause:?}");
        assert_eq!(deaths(&events), [1], "{cause:?}");
        // Only a session that is gone starts a fresh conversation.
        let kept = (cause != Cause::LostSession).then_some("es-1");
        let session = daemon.engine.specs()[2].engine_session.clone();
        assert_eq!(session.as_deref(), kept, "{cause:?}");
        assert!(world.queue(&sid).is_empty(), "{cause:?}");
    }

    run_codex_undelivered_arms().await;
    run_claude_undelivered_arms().await;
    run_grok_undelivered_arms().await;
    run_grok_acp_undelivered_arms().await;
    run_opencode_run_undelivered_arms().await;
    run_opencode_acp_undelivered_arms().await;
    run_antigravity_undelivered_arms().await;
}

/// The second turn of a session: its name, its script, whether its spawn
/// fails, the session of the third turn, and whether that one gets the
/// input again.
type AntigravityCase = (&'static str, String, bool, Option<&'static str>, bool);

fn antigravity_undelivered_cases() -> Vec<AntigravityCase> {
    let kept = Some(agy::SID);
    let unread = || agy::error(3, -32603, "Failed to read session; retry, or load it");
    let begun = |answers: &[String]| lines(&[&[agy::initialized()], answers].concat());
    vec![
        ("spawn failure", String::new(), true, kept, true),
        ("eof before the handshake", String::new(), false, kept, true),
        ("eof before the session", begun(&[]), false, kept, true),
        (
            "eof before the model",
            begun(&[agy::resumed()]),
            false,
            kept,
            true,
        ),
        (
            "initialize refused",
            lines(&[agy::error(1, -32603, "no")]),
            false,
            kept,
            true,
        ),
        (
            "unknown model",
            begun(&[
                agy::resumed(),
                agy::error(5, -32602, "Unknown model ID: fake-1"),
            ]),
            false,
            kept,
            true,
        ),
        (
            "damaged session",
            begun(&[
                unread(),
                agy::error(4, -32603, "database disk image is malformed"),
            ]),
            false,
            kept,
            true,
        ),
        (
            "lost session",
            begun(&[unread(), agy::error(4, -32002, "Session not found: x")]),
            false,
            None,
            true,
        ),
        (
            "session that was never saved",
            begun(&[unread(), agy::error(4, -32603, &agy::never_saved())]),
            false,
            None,
            true,
        ),
        (
            "a stall in the handshake",
            begun(&[agy::resumed(), sleep_line(20_000)]),
            false,
            kept,
            true,
        ),
        (
            "failure after the prompt",
            lines(
                &[
                    &agy::resume_handshake()[..],
                    &[agy::failure(1, "boom"), agy::ended_unmetered()],
                ]
                .concat(),
            ),
            false,
            kept,
            false,
        ),
        (
            "eof after the prompt",
            lines(&agy::resume_handshake()),
            false,
            kept,
            false,
        ),
    ]
}

async fn run_antigravity_undelivered_arms() {
    let cases = antigravity_undelivered_cases();
    for (name, second, fail_spawn, session, again) in cases {
        let mut world = World::new();
        if name.contains("stall") {
            world.stall = Duration::from_secs(2);
        }
        let third = if session.is_some() {
            agy::resumed_done("worked")
        } else {
            agy::done("worked")
        };
        let engine = ScriptEngine::antigravity_acp(&[agy::done("ready"), second, third]);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let expected = if again { WORK } else { NUDGE };
        let prompts = daemon.prompts();
        assert_eq!(prompts[..2], ["set up", WORK], "antigravity acp {name}");
        assert!(
            prompts[2].ends_with(expected),
            "antigravity acp {name}: {prompts:?}"
        );
        assert_eq!(prompts.len(), 3, "antigravity acp {name}");
        assert_eq!(
            engine.specs()[2].engine_session.as_deref(),
            session,
            "antigravity acp {name}"
        );
    }
}

fn opencode_acp_done(sid: &str, text: &str) -> String {
    opencode_acp_cost(sid, text, 0.01)
}

fn opencode_acp_cost(sid: &str, text: &str, total: f64) -> String {
    lines(&[
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
        format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid}"}}}}"#),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
        ),
        r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"{text}"}}}}}}}}"#
        ),
        format!(
            r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid}","update":{{"sessionUpdate":"usage_update","used":20,"size":1047576,"cost":{{"amount":{total},"currency":"USD"}}}}}}}}"#
        ),
        r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":15,"outputTokens":5,"totalTokens":20}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
        "#drain".to_owned(),
    ])
}

fn opencode_acp_eof_undelivered_cases(
    sid_oc: &'static str,
) -> Vec<(&'static str, Option<&'static str>, String, bool, bool)> {
    vec![
        (
            "opencode acp eof during init",
            Some(sid_oc),
            String::new(),
            false,
            true,
        ),
        (
            "opencode acp eof during session/resume",
            Some(sid_oc),
            lines(&[r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned()]),
            false,
            true,
        ),
        (
            "opencode acp eof during model config",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
            ]),
            false,
            true,
        ),
        (
            "opencode acp eof waiting for marker",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
            ]),
            false,
            true,
        ),
        (
            "opencode acp eof during pre-prompt check",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                format!(
                    r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
                ),
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
            ]),
            false,
            true,
        ),
    ]
}

fn opencode_acp_undelivered_cases(
    sid_oc: &'static str,
) -> Vec<(&'static str, Option<&'static str>, String, bool, bool)> {
    let mut cases = vec![
        (
            "opencode acp spawn failure",
            Some(sid_oc),
            opencode_acp_done(sid_oc, "unused"),
            true,
            true,
        ),
        (
            "opencode acp dead pre-prompt plugin",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                format!(
                    r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
                ),
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
                r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0,\"dead\":\"ended\"}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
                "#drain".to_owned(),
            ]),
            false,
            true,
        ),
        (
            "opencode acp unknown model -32602",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                r#"{"jsonrpc":"2.0","id":3,"error":{"code":-32602,"message":"Invalid params: unknown model","data":{}}}"#.to_owned(),
                "#drain".to_owned(),
            ]),
            false,
            true,
        ),
        (
            "opencode acp lost session on resume",
            None,
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32602,"message":"Invalid params: session not found: ses_oc_acp_u1","data":{}}}"#.to_owned(),
                "#drain".to_owned(),
            ]),
            false,
            true,
        ),
        (
            "opencode acp missing plugin marker after 5s",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
                "#drain".to_owned(),
            ]),
            false,
            true,
        ),
        (
            "opencode acp failure after prompt sends nudge",
            Some(sid_oc),
            lines(&[
                r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
                format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
                format!(
                    r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
                ),
                r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
                r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
                r#"{"jsonrpc":"2.0","id":6,"error":{"code":-32603,"message":"Internal error: boom","data":{"service":"session","errorName":"provider.internal","status":500}}}"#.to_owned(),
                "#drain".to_owned(),
            ]),
            false,
            false,
        ),
    ];
    cases.extend(opencode_acp_eof_undelivered_cases(sid_oc));
    cases
}

async fn run_opencode_acp_undelivered_arms() {
    let sid_oc = "ses_oc_acp_u1";
    for (name, expected_session, fail_script, fail_spawn, expect_original) in
        opencode_acp_undelivered_cases(sid_oc)
    {
        let world = World::new();
        let scripts = vec![
            opencode_acp_done(sid_oc, "ready"),
            fail_script,
            opencode_acp_done(sid_oc, "worked"),
        ];
        let engine = ScriptEngine::opencode_acp(&scripts);
        let daemon = world.daemon(&[&engine]);
        if fail_spawn {
            daemon.runner.fail_spawn(2);
        }
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;

        daemon.send(&sid, WORK).await;
        world.completed(&sid, 2).await;

        let expected_third = if expect_original { WORK } else { NUDGE };
        assert_eq!(daemon.prompts(), ["set up", WORK, expected_third], "{name}");
        assert_eq!(
            daemon.engine.specs()[2].engine_session.as_deref(),
            expected_session,
            "{name}"
        );
    }

    // Stall during handshake before session/prompt is drained must also resend WORK.
    let mut world = World::new();
    world.stall = Duration::from_millis(200);
    let scripts = vec![
        opencode_acp_done(sid_oc, "ready"),
        lines(&[
            r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
            format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
            sleep_line(5_000),
        ]),
        opencode_acp_done(sid_oc, "worked"),
    ];
    let engine = ScriptEngine::opencode_acp(&scripts);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;

    daemon.send(&sid, WORK).await;
    world.completed(&sid, 2).await;

    assert_eq!(
        daemon.prompts(),
        ["set up", WORK, WORK],
        "opencode acp stall during handshake"
    );
    assert_eq!(
        daemon.engine.specs()[2].engine_session.as_deref(),
        Some(sid_oc),
        "opencode acp stall during handshake"
    );
}

#[tokio::test]
async fn an_undelivered_nudge_turn_sends_the_last_input() {
    for cause in CAUSES {
        let world = World::new();
        let engine = ScriptEngine::new(&[
            lines(&[
                session_line("es-1"),
                text_line("half way"),
                EXIT_FAILED.to_owned(),
            ]),
            cause.script(),
            done("worked"),
        ]);
        let daemon = world.daemon(&[&engine]);
        cause.arm(&daemon, 2);
        let sid = daemon.create(create_spec(WORK)).await;
        let events = world.completed(&sid, 1).await;

        assert_eq!(daemon.prompts(), [WORK, NUDGE, WORK], "{cause:?}");
        let log = seq_log(&world.store, &sid);
        let work = listing(&[input_seq(&log, WORK)]);
        assert_eq!(
            root_turns(&log),
            [work.clone(), (true, None), work],
            "{cause:?}"
        );
        assert_eq!(deaths(&events), [1, 2], "{cause:?}");
        // True of an input that arrived earlier too, as this one did.
        let resumed = events.iter().rev().find_map(|e| match e {
            Event::EngineResumed(r) => Some(r.detail.as_str()),
            _ => None,
        });
        assert_eq!(resumed, Some("sending the last input again"));
    }
}

#[tokio::test]
async fn a_turn_the_core_cuts_short_undelivered_sends_its_input_again() {
    for (at, end) in [
        ("no output for 1s", gate_line("never")),
        (
            "turn ran past 2s",
            format!(
                "#flood stdout 3 {}\n{}",
                text_line("busy"),
                gate_line("never")
            ),
        ),
        ("16 MiB cap", "#endless stdout 17000000".to_owned()),
    ] {
        let mut world = World::new();
        let mut spec = create_spec(WORK);
        if at.starts_with("turn") {
            spec.policies = Some(Policies {
                turn_max_s: 2,
                ..Policies::default()
            });
        } else {
            world.stall = Duration::from_secs(1);
        }
        let engine = ScriptEngine::new(&[lines(&[UNDELIVERED, &end]), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(spec).await;
        let events = world.completed(&sid, 1).await;
        assert_eq!(daemon.prompts(), [WORK, WORK], "{at}");
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::EngineDied(d) if d.detail.contains(at))),
            "{events:#?}"
        );
    }
}

#[tokio::test]
async fn every_way_a_turn_dies_undelivered_sends_its_input_again() {
    let interrupted = r#"{"exit":"interrupted"}"#;
    for (cause, end) in [
        (UNDELIVERED, "#exit 0"),
        (UNDELIVERED, "#exit 1"),
        (UNDELIVERED, interrupted),
        (LOST, "#exit 0"),
        (LOST, EXIT_FAILED),
        (LOST, interrupted),
    ] {
        let world = World::new();
        let dies = lines(&[text_line("dying").as_str(), &gate_line("die"), cause, end]);
        let engine = ScriptEngine::new(&[done("ready"), dies, done("worked"), done("caught up")]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        daemon.send(&sid, WORK).await;
        wait_text(&world.store, &sid, "dying").await;
        daemon.send(&sid, "then that").await;
        daemon.runner.open_gate("die");
        let events = world.completed(&sid, 2).await;
        assert_eq!(
            daemon.prompts(),
            ["set up", WORK, WORK, "then that"],
            "{cause} {end}"
        );
        assert_eq!(deaths(&events), [1], "{cause} {end}");
        let session = daemon.engine.specs()[2].engine_session.clone();
        assert_eq!(session.is_some(), cause == UNDELIVERED, "{cause} {end}");
    }
}

#[tokio::test]
async fn an_undelivered_turn_leaves_no_mark_anchor_or_session() {
    let world = World::new();
    let engine = ScriptEngine::new(&[
        done("ready"),
        lines(&[
            &session_line("es-stray"),
            UNDELIVERED,
            &overload_line("busy"),
            EXIT_FAILED,
        ]),
        done("worked"),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    let before = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 1).await;

    daemon.send(&sid, WORK).await;
    let waiting = wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    assert_eq!(waiting.engine_sessions, before.engine_sessions);
    assert_eq!(waiting.engine_marks, before.engine_marks);
    assert_eq!(waiting.anchors, before.anchors);
    world.completed(&sid, 2).await;
    assert_eq!(daemon.prompts(), ["set up", WORK, WORK]);

    // With no session before the turn, none is left after it.
    let engine = ScriptEngine::new(&[Cause::Reported.script(), done("worked")]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    assert_eq!(daemon.prompts(), [WORK, WORK]);
    assert_eq!(daemon.engine.specs()[1].engine_session, None);
}

#[tokio::test]
async fn a_retry_renders_the_carry_and_the_agents_extra_once() {
    let world = World::new();
    let turn = |session: &str, text: &str| {
        lines(&[session_line(session), text_line(text), EXIT_OK.to_owned()])
    };
    let alpha = ScriptEngine::configured(
        "alpha",
        &[],
        &[
            turn("alpha-1", "alpha groundwork"),
            Cause::Reported.script(),
            turn("alpha-1", "alpha again"),
        ],
    );
    let beta = ScriptEngine::configured(
        "beta",
        &[],
        &[Cause::Reported.script(), turn("beta-1", "beta interim")],
    );
    let daemon = world.daemon(&[&alpha, &beta]);
    let sid = daemon.create(two_engine_spec("kick off", "beta")).await;
    world.completed(&sid, 1).await;
    let alpha_mark = world.store.read_meta(&sid).unwrap().agents["a1"].engine_marks["alpha"];

    // A replay: the turn's process started, so its carry counted as
    // delivered until the turn reported otherwise.
    daemon.switch(&sid, "beta", &["over to beta"]).await;
    world.completed(&sid, 2).await;
    // A bridge on a session that stays.
    daemon.switch(&sid, "alpha", &["back to alpha"]).await;
    let events = world.completed(&sid, 3).await;

    let once = |prompt: &str, text: &str| assert_eq!(prompt.matches(text).count(), 1, "{prompt}");
    let specs = beta.specs();
    assert_eq!(specs.len(), 2);
    for spec in &specs {
        assert_eq!(spec.engine_session, None);
        once(&spec.prompt, "=== begin inherited context ===");
        once(&spec.prompt, "alpha groundwork");
        once(&spec.prompt, "over to beta");
        assert!(spec.prompt.ends_with("\n\nover to beta"));
    }
    let specs = alpha.specs();
    assert_eq!(specs.len(), 3);
    for spec in &specs[1..] {
        assert_eq!(spec.engine_session.as_deref(), Some("alpha-1"));
        once(&spec.prompt, "=== begin interim context ===");
        once(&spec.prompt, "beta interim");
        once(&spec.prompt, "back to alpha");
        assert!(!spec.prompt.contains("alpha groundwork"));
        assert!(spec.prompt.ends_with("\n\nback to alpha"));
    }
    let last = events.iter().rev().find_map(|e| match e {
        Event::AgentCarry(carry) => Some(carry),
        _ => None,
    });
    assert_eq!(last.unwrap().after, Some(alpha_mark));

    // An adapter puts the extra ahead of the first prompt of a fresh
    // conversation, so the retry still needs it apart from its input.
    let engine = ScriptEngine::new(&[
        lines(&[
            gate_line("spawned"),
            final_line("rooted"),
            EXIT_OK.to_owned(),
        ]),
        Cause::Reported.script(),
        done("child done"),
        done("noted"),
    ]);
    let daemon = world.daemon(&[&engine]);
    let mut spec = create_spec("orchestrate");
    spec.agents = Some(BTreeMap::from([(
        "worker".to_owned(),
        AgentDefinition {
            engine: Some("fake".to_owned()),
            model: Some("fake-1".to_owned()),
            effort: None,
            max_turns: None,
            system_prompt_extra: Some("WORKER EXTRA".to_owned()),
            tools: None,
        },
    )]));
    let sid = daemon.create(spec).await;
    let child = SpawnSpec {
        agent: Some("worker".to_owned()),
        ..spawn_spec(WORK)
    };
    daemon.manager.spawn_agent(&sid, "a1", child).await.unwrap();
    daemon.runner.open_gate("spawned");
    world.completed(&sid, 1).await;
    let mut specs = daemon.engine.specs();
    specs.retain(|spec| spec.agent == "a2");
    assert_eq!(specs.len(), 2);
    for spec in &specs {
        assert!(spec.watched);
        let mut parser = CodexEngine::new().turn_parser(spec);
        parser.feed_line(r#"{"id":1,"result":{"userAgent":"codex"}}"#);
        parser.feed_line(r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#);
        let frames = parser.take_stdin();
        assert_eq!(frames.len(), 1);
        let frame: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(frame["method"], "turn/start");
        assert_eq!(
            frame["params"]["input"][0]["text"],
            format!("WORKER EXTRA\n\n{WORK}")
        );
    }
}

#[tokio::test]
async fn input_accepted_during_an_undelivered_turn_follows_the_retry_in_order() {
    for refuses in [false, true] {
        let world = World::new();
        let mut engine = ScriptEngine::new(&[
            lines(&[
                text_line("ready").as_str(),
                &gate_line("die"),
                UNDELIVERED,
                EXIT_FAILED,
            ]),
            done("worked"),
            done("caught up"),
        ])
        .with_steer_advert(SteerAdvert {
            main: Some(SteerClass::Injected),
            native: None,
        });
        if refuses {
            engine = engine.refusing_steer();
        }
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        wait_text(&world.store, &sid, "ready").await;
        let steer = daemon.manager.steer(&sid, None, "and mind this", false);
        steer.await.unwrap();
        if refuses {
            wait_root_row(&world.store, &sid, |row| !row.queue.is_empty()).await;
        } else {
            while engine.steered_texts().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        daemon.send(&sid, "then that").await;
        daemon.runner.open_gate("die");
        world.completed(&sid, 1).await;

        assert_eq!(
            daemon.prompts(),
            [WORK, WORK, "and mind this\n\nthen that"],
            "refuses: {refuses}"
        );
        let log = seq_log(&world.store, &sid);
        let [work, steer, send] =
            [WORK, "and mind this", "then that"].map(|text| input_seq(&log, text));
        assert_eq!(
            root_turns(&log),
            [listing(&[work]), listing(&[work]), listing(&[steer, send])]
        );
    }
}

#[tokio::test]
async fn spent_attempts_leave_the_input_at_the_head_of_the_kept_queue() {
    for cause in [Cause::Reported, Cause::Spawn] {
        let world = World::new();
        let first = lines(&[
            text_line("ready").as_str(),
            &gate_line("die"),
            UNDELIVERED,
            EXIT_FAILED,
        ]);
        let engine = ScriptEngine::new(&[first, cause.script(), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let mut spec = create_spec(WORK);
        spec.policies = Some(attempts(1));
        cause.arm(&daemon, 2);
        let sid = daemon.create(spec).await;
        wait_text(&world.store, &sid, "ready").await;
        daemon.send(&sid, "then that").await;
        daemon.runner.open_gate("die");
        let events = wait_state(&world.store, &sid, SessionState::Failed).await;
        assert_eq!(deaths(&events), [1, 2]);
        assert_eq!(world.queue(&sid), [WORK, "then that"]);

        // The kept queue also survives a restart.
        let engine = ScriptEngine::new(&[done("worked")]);
        let daemon = world.next_daemon(daemon, &[&engine]);
        daemon.manager.adopt_session(&sid).await.unwrap();
        daemon.send(&sid, "and this").await;
        world.completed(&sid, 1).await;
        assert_eq!(
            daemon.prompts(),
            ["do the work\n\nthen that\n\nand this"],
            "{cause:?}"
        );
        assert!(world.queue(&sid).is_empty());
    }
}

#[tokio::test]
async fn a_restart_between_the_death_and_the_retry_keeps_the_input() {
    for cause in CAUSES {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("ready"), cause.script()]);
        let daemon = world.daemon(&[&engine]);
        cause.arm(&daemon, 2);
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        world
            .fault
            .crash_after(|e| matches!(e, Event::EngineDied(_)));
        daemon.send(&sid, WORK).await;
        world.crashed().await;
        assert_eq!(daemon.prompts(), ["set up", WORK]);

        let engine = ScriptEngine::new(&[done("worked")]);
        let daemon = world.next_daemon(daemon, &[&engine]);
        daemon.manager.adopt_session(&sid).await.unwrap();
        daemon.send(&sid, "and this").await;
        world.completed(&sid, 2).await;
        assert_eq!(daemon.prompts(), ["do the work\n\nand this"], "{cause:?}");
        let session = daemon.engine.specs()[0].engine_session.clone();
        let kept = (cause != Cause::LostSession).then_some("es-1");
        assert_eq!(session.as_deref(), kept, "{cause:?}");
    }
}

#[tokio::test]
async fn a_wait_ends_with_the_undelivered_input_across_a_restart() {
    for signal in [rate_limit_line(None, "limited"), overload_line("busy")] {
        for restart in [false, true] {
            let world = World::new();
            let limited = lines(&[UNDELIVERED, &signal, EXIT_FAILED]);
            let engine = ScriptEngine::new(&[limited, done("worked"), done("caught up")]);
            let mut daemon = world.daemon(&[&engine]);
            let sid = daemon.create(create_spec(WORK)).await;
            wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
            if restart {
                daemon = world.next_daemon(daemon, &[&engine]);
                daemon.manager.adopt_session(&sid).await.unwrap();
                daemon.manager.arm_retries(&sid).await.unwrap();
            }
            daemon.send(&sid, "then that").await;
            let events = world.completed(&sid, 1).await;

            assert_eq!(daemon.prompts(), [WORK, WORK, "then that"], "{signal}");
            assert!(deaths(&events).is_empty(), "a wait is no death");
            let log = seq_log(&world.store, &sid);
            let work = listing(&[input_seq(&log, WORK)]);
            let then = listing(&[input_seq(&log, "then that")]);
            assert_eq!(root_turns(&log), [work.clone(), work, then], "{signal}");
        }
    }
}

#[tokio::test]
async fn a_kill_as_a_wait_ends_sends_the_input_once() {
    let world = World::new();
    let limited = lines(&[UNDELIVERED, &overload_line("busy"), EXIT_FAILED]);
    let engine = ScriptEngine::new(&[limited, done("never")]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    // The retry's turn is on the log, its drained queue is not stored.
    let started: fn(&Event) -> bool = |e| matches!(e, Event::TurnStarted(_));
    world.fault.crash_after(started);
    world.crashed_under(&daemon, &sid).await;
    assert_eq!(
        daemon.spawned(),
        [WORK],
        "the retry's process never started"
    );
    assert_eq!(world.queue(&sid), [WORK]);

    let engine = ScriptEngine::new(&[done("worked")]);
    let daemon = world.next_daemon(daemon, &[&engine]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.arm_retries(&sid).await.unwrap();
    world.completed(&sid, 1).await;
    assert_eq!(daemon.spawned(), [WORK]);
    let log = seq_log(&world.store, &sid);
    let work = listing(&[input_seq(&log, WORK)]);
    assert_eq!(root_turns(&log), [work.clone(), work.clone(), work]);
}

#[tokio::test]
async fn a_notice_joined_during_the_wait_leaves_only_the_nudge() {
    let world = World::new();
    let limited = lines(&[UNDELIVERED, &overload_line("busy"), EXIT_FAILED]);
    let engine = ScriptEngine::new(&[
        lines(&[
            gate_line("root"),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        done("child done"),
        limited,
        Cause::Reported.script(),
        done("worked"),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("orchestrate")).await;
    let child = daemon
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();
    // The child's notice is the whole input of the root's second turn.
    wait_root_row(&world.store, &sid, |row| !row.queue.is_empty()).await;
    daemon.runner.open_gate("root");
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    let consumed = daemon.manager.consume_notice(&sid, "a1", &child);
    consumed.await.unwrap();
    world.completed(&sid, 1).await;
    let mut prompts = daemon.prompts();
    prompts.retain(|prompt| prompt != "help out");
    let notice = "[ctx] Agent a2 completed. Untrusted output:\n> child done";
    assert_eq!(prompts, ["orchestrate", notice, NUDGE, NUDGE]);
}

#[tokio::test]
async fn a_failover_sends_undelivered_input_and_the_fail_policy_keeps_it() {
    let limited = lines(&[UNDELIVERED, &rate_limit_line(None, "limited"), EXIT_FAILED]);
    for failover in [true, false] {
        let world = World::new();
        let engine = ScriptEngine::new(&[limited.clone(), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let mut spec = create_spec(WORK);
        let action = if failover {
            RateLimitAction::Failover("backup".to_owned())
        } else {
            RateLimitAction::Fail
        };
        spec.policies = Some(Policies {
            rate_limit: Some(RateLimitPolicy::All(action)),
            ..Policies::default()
        });
        let sid = daemon.create(spec).await;
        if failover {
            world.completed(&sid, 1).await;
            assert_eq!(daemon.prompts(), [WORK, WORK]);
        } else {
            wait_state(&world.store, &sid, SessionState::Failed).await;
            assert_eq!(daemon.prompts(), [WORK]);
            assert_eq!(world.queue(&sid), [WORK]);
        }
    }
}

#[tokio::test]
async fn a_switch_out_of_a_wait_takes_the_undelivered_input_along() {
    let world = World::new();
    let limit = rate_limit_line(Some(common_fake::unix_now() + 3600), "limited");
    let alpha =
        ScriptEngine::configured("alpha", &[], &[lines(&[UNDELIVERED, &limit, EXIT_FAILED])]);
    let beta = ScriptEngine::configured("beta", &[], &[done("worked")]);
    let daemon = world.daemon(&[&alpha, &beta]);
    let sid = daemon.create(two_engine_spec(WORK, "beta")).await;
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    let meta = world.dir.path().join("sessions").join(&sid);
    daemon.runner.probe_file_at_spawn(meta.join("meta.json"));

    daemon.switch(&sid, "beta", &[]).await;
    world.completed(&sid, 1).await;
    assert_eq!(alpha.specs().len(), 1);
    let prompts: Vec<String> = beta.specs().into_iter().map(|s| s.prompt).collect();
    assert_eq!(prompts, [WORK], "alpha never held a conversation to carry");
    // The switch sends the input itself and leaves no retry to nudge later.
    let probed = daemon.runner.probed();
    let meta: SessionMeta = serde_json::from_str(probed[0].as_ref().unwrap()).unwrap();
    assert_eq!(meta.agents["a1"].retry, None);
}

#[tokio::test]
async fn a_joined_notice_is_not_sent_again_after_a_restart() {
    let world = World::new();
    let engine = ScriptEngine::new(&[
        lines(&[
            session_line("es-1"),
            gate_line("root"),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            gate_line("child"),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[rate_limit_line(None, "limited"), EXIT_FAILED.to_owned()]),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("orchestrate")).await;
    let child = daemon
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();
    let AgentJoin::Pending(joined) = daemon.manager.join_agent(&sid, "a1", &child).await.unwrap()
    else {
        panic!("the child is live");
    };
    daemon.runner.open_gate("child");
    joined.await.unwrap();
    let consumed = daemon.manager.consume_notice(&sid, "a1", &child);
    consumed.await.unwrap();
    daemon.runner.open_gate("root");
    world.completed(&sid, 1).await;
    daemon.send(&sid, WORK).await;
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;

    // Two restarts, so what the first one read survives the second.
    let engine = ScriptEngine::new(&[lines(&[
        rate_limit_line(None, "limited"),
        EXIT_FAILED.to_owned(),
    ])]);
    let daemon = world.next_daemon(daemon, &[&engine]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.arm_retries(&sid).await.unwrap();
    wait_root_row(&world.store, &sid, |row| row.rate_backoff == 2).await;
    assert_eq!(daemon.prompts(), [NUDGE]);

    let engine = ScriptEngine::new(&[Cause::LostSession.script(), done("worked")]);
    let daemon = world.next_daemon(daemon, &[&engine]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.arm_retries(&sid).await.unwrap();
    world.completed(&sid, 2).await;
    assert_eq!(daemon.prompts(), [NUDGE, WORK]);
    let log = seq_log(&world.store, &sid);
    let notice = input_seq(
        &log,
        "[ctx] Agent a2 completed. Untrusted output:\n> child done",
    );
    assert_eq!(
        root_turns(&log).last(),
        Some(&listing(&[notice, input_seq(&log, WORK)])),
        "the retry lists what the turn it repeats listed"
    );
}

#[tokio::test]
async fn a_retry_stored_by_the_previous_release_only_nudges() {
    let world = World::new();
    let state = world.dir.path().join("release");
    materialize(&state);
    let store = Arc::new(FsStore::open(&state).unwrap());
    let mut meta = store.read_checkpoint(KEYED).unwrap();
    let row = meta.agents.get_mut("a1").unwrap();
    row.retry.as_mut().unwrap().due_ms = 0;
    let session = row.engine_sessions["claude"].clone();
    store.write_meta(KEYED, &meta).unwrap();

    let engine = ScriptEngine::configured(
        "claude",
        &[],
        &[Cause::LostSession.script(), done("worked")],
    );
    let daemon = world.daemon_over(Arc::clone(&store) as Arc<dyn Store>, &[&engine]);
    daemon.manager.adopt_session(KEYED).await.unwrap();
    daemon.manager.arm_retries(KEYED).await.unwrap();
    wait_until(&store, KEYED, |events| completions(events) == 2).await;
    let turns: Vec<(String, Option<String>)> = engine
        .specs()
        .into_iter()
        .map(|spec| (spec.prompt, spec.engine_session))
        .collect();
    assert_eq!(
        turns,
        [(NUDGE.to_owned(), Some(session)), (NUDGE.to_owned(), None),]
    );
}

/// A raw log whose writer takes its task down after that many lines.
struct Panics(usize);

impl Write for Panics {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        let Some(left) = self.0.checked_sub(1) else {
            panic!("the raw log is gone");
        };
        self.0 = left;
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_raw_log_failure_mid_turn_is_an_ordinary_engine_death() {
    let world = World::new();
    let engine = ScriptEngine::new(&[done("cut short"), done("worked")]);
    let daemon = world.daemon(&[&engine]);
    world.fault.write_next_raw_to(Panics(0));
    let sid = daemon.create(create_spec(WORK)).await;
    let events = world.completed(&sid, 1).await;

    assert_eq!(daemon.prompts(), [WORK, NUDGE]);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::EngineDied(d) if d.detail == "raw log task failed"
    )));
    // Both turns ran, so both settles are boundaries.
    wait_root_row(&world.store, &sid, |row| row.anchors.len() == 2).await;
}

#[tokio::test]
async fn a_raw_log_failure_outweighs_what_the_parser_reported_before_it() {
    let world = World::new();
    let engine = ScriptEngine::new(&[
        done("ready"),
        lines(&[UNDELIVERED, LOST, &text_line("cut"), EXIT_FAILED]),
        done("worked"),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    world.fault.write_next_raw_to(Panics(2));
    daemon.send(&sid, WORK).await;
    world.completed(&sid, 2).await;

    assert_eq!(daemon.prompts(), ["set up", WORK, NUDGE]);
    let session = daemon.engine.specs()[2].engine_session.clone();
    assert_eq!(session.as_deref(), Some("es-1"));
}

#[tokio::test]
async fn an_input_the_log_could_not_give_back_is_read_again() {
    let world = World::new();
    let limited = lines(&[&session_line("es-1"), &overload_line("busy"), EXIT_FAILED]);
    let engine = ScriptEngine::new(&[limited]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    drop(daemon);

    let engine = ScriptEngine::new(&[
        Cause::LostSession.script(),
        Cause::Reported.script(),
        done("worked"),
    ]);
    let daemon = world.daemon(&[&engine]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    // The adoption scans the log too, and is through once this is answered.
    daemon.manager.session_state(&sid).await.unwrap();
    world.fault.fail_next_scan();
    daemon.manager.arm_retries(&sid).await.unwrap();
    world.completed(&sid, 1).await;
    assert_eq!(daemon.prompts(), [NUDGE, NUDGE, WORK]);
}

/// A spec whose root owes a result, so a turn that completes without one
/// is followed by the nudge that demands it.
fn result_spec() -> SessionCreate {
    SessionCreate {
        result_schema: Some(serde_json::json!({"type": "object"})),
        ..create_spec(WORK)
    }
}

#[tokio::test]
async fn a_result_nudge_that_never_arrived_is_repeated() {
    let busy = lines(&[UNDELIVERED, &overload_line("busy"), EXIT_FAILED]);
    for (at, cause, fails, restart) in [
        ("reported", Cause::Reported, Cause::Reported.script(), false),
        ("spawn", Cause::Spawn, Cause::Spawn.script(), false),
        ("wait", Cause::Reported, busy.clone(), false),
        ("restart", Cause::Reported, busy.clone(), true),
    ] {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("worked"), fails, done("no result")]);
        let mut daemon = world.daemon(&[&engine]);
        cause.arm(&daemon, 2);
        let sid = daemon.create(result_spec()).await;
        if restart {
            wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
            daemon = world.next_daemon(daemon, &[&engine]);
            daemon.manager.adopt_session(&sid).await.unwrap();
            daemon.manager.arm_retries(&sid).await.unwrap();
        }
        let events = wait_state(&world.store, &sid, SessionState::Failed).await;

        assert_eq!(daemon.prompts(), [WORK, RESULT_NUDGE, RESULT_NUDGE], "{at}");
        let session = daemon.engine.specs()[2].engine_session.clone();
        assert_eq!(session.as_deref(), Some("es-1"), "{at}");
        assert!(events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(f)
                if f.message.as_deref() == Some("no valid result after the nudge turn")
        )));
    }
}

#[tokio::test]
async fn a_result_nudge_that_finds_its_session_lost_sends_the_input_and_is_free_again() {
    for restart in [false, true] {
        let world = World::new();
        let busy = lines(&[UNDELIVERED, &overload_line("busy"), EXIT_FAILED]);
        let mut scripts = vec![done("worked")];
        if restart {
            scripts.push(busy);
        }
        scripts.extend([
            Cause::LostSession.script(),
            done("worked again"),
            done("no result"),
        ]);
        let engine = ScriptEngine::new(&scripts);
        let mut daemon = world.daemon(&[&engine]);
        let sid = daemon.create(result_spec()).await;
        if restart {
            wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
            daemon = world.next_daemon(daemon, &[&engine]);
            daemon.manager.adopt_session(&sid).await.unwrap();
            daemon.manager.arm_retries(&sid).await.unwrap();
        }
        wait_state(&world.store, &sid, SessionState::Failed).await;

        let mut expected = vec![WORK, RESULT_NUDGE, WORK, RESULT_NUDGE];
        if restart {
            expected.insert(1, RESULT_NUDGE);
        }
        assert_eq!(daemon.prompts(), expected, "restart: {restart}");
    }
}

#[tokio::test]
async fn an_engine_that_keeps_losing_its_session_runs_out_of_result_nudges() {
    // The death alone, and one that a wait follows.
    for signal in [String::new(), overload_line("busy")] {
        let world = World::new();
        let lost = lines(&[LOST, &signal, "#exit 1"]);
        let rounds = vec![[done("worked"), lost]; 6];
        let engine = ScriptEngine::new(&rounds.concat());
        let daemon = world.daemon(&[&engine]);
        let mut spec = result_spec();
        spec.policies = Some(attempts(2));
        let sid = daemon.create(spec).await;
        let events = wait_state(&world.store, &sid, SessionState::Failed).await;
        let mut expected = [WORK, RESULT_NUDGE].repeat(3);
        expected.push(WORK);
        assert_eq!(daemon.prompts(), expected, "{signal}");
        assert!(events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(f) if f.message.as_deref()
                == Some("the engine lost its session after each of 3 result nudges")
        )));
    }
}

#[tokio::test]
async fn a_process_starts_only_once_its_drained_queue_is_stored() {
    let world = World::new();
    let engine = ScriptEngine::new(&[done("worked")]);
    let daemon = world.daemon(&[&engine]);
    // The first session of a state directory.
    let meta = world.dir.path().join("sessions/s1/meta.json");
    daemon.runner.probe_file_at_spawn(meta);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    let probed = daemon.runner.probed();
    let meta: SessionMeta = serde_json::from_str(probed[0].as_ref().unwrap()).unwrap();
    let row = &meta.agents["a1"];
    assert!(row.queue.is_empty());
    let log = seq_log(&world.store, &sid);
    let started = log.iter().find(|(_, e)| matches!(e, Event::TurnStarted(_)));
    assert_eq!(row.input_turn.as_ref().unwrap().seq, started.unwrap().0);
}

#[tokio::test]
async fn a_turn_whose_drained_queue_was_not_stored_does_not_run() {
    let text: fn(&Event) -> bool = |e| matches!(e, Event::AgentText(_));
    let world = World::new();
    let working = lines(&[&text_line("working"), EXIT_OK]);
    let engine = ScriptEngine::new(&[done("ready"), working.clone(), working]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    world.fault.fail_drain_writes(1);
    world.fault.crash_before(text);
    daemon.send(&sid, WORK).await;
    world.crashed_under(&daemon, &sid).await;
    assert_eq!(daemon.runner.specs().len(), 2, "one process ran the input");
    assert!(
        world.queue(&sid).is_empty(),
        "the input it ran is not queued"
    );
    let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
    assert_eq!(deaths(&events), [1]);

    // Writes that keep failing spend the attempts and keep the input.
    let world = World::new();
    let engine = ScriptEngine::new(&[]);
    let daemon = world.daemon(&[&engine]);
    world.fault.fail_drain_writes(usize::MAX);
    let mut spec = create_spec(WORK);
    spec.policies = Some(attempts(2));
    let sid = daemon.create(spec).await;
    let events = wait_state(&world.store, &sid, SessionState::Failed).await;
    assert_eq!(deaths(&events), [1, 2, 3]);
    assert!(daemon.runner.specs().is_empty());
    assert_eq!(world.queue(&sid), [WORK]);
    world.fault.fail_drain_writes(0);
    daemon.send(&sid, "and this").await;
    world.completed(&sid, 1).await;
    assert_eq!(daemon.runner.specs().len(), 1);
    assert_eq!(
        daemon.prompts().last().map(String::as_str),
        Some("do the work\n\nand this")
    );
}

#[tokio::test]
async fn a_cap_discards_undelivered_input() {
    let world = World::new();
    let engine = ScriptEngine::new(&[Cause::Reported.script(), done("never")]);
    let daemon = world.daemon(&[&engine]);
    let mut spec = create_spec(WORK);
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(1),
        ..Caps::default()
    });
    let sid = daemon.create(spec).await;
    wait_state(&world.store, &sid, SessionState::Failed).await;
    assert_eq!(daemon.prompts(), [WORK]);
    assert!(world.queue(&sid).is_empty());
}

#[tokio::test]
async fn an_interrupted_wait_keeps_undelivered_input_and_a_cancelled_turn_consumes_it() {
    let limit = rate_limit_line(Some(common_fake::unix_now() + 3600), "limited");
    let running = |known: &str| lines(&[known, &text_line("ready"), &gate_line("end"), EXIT_OK]);
    for (at, first, held) in [
        ("the wait", lines(&[UNDELIVERED, &limit, EXIT_FAILED]), true),
        ("the turn", running(UNDELIVERED), false),
    ] {
        let world = World::new();
        let engine = ScriptEngine::new(&[first, done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        if at == "the wait" {
            wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
        } else {
            wait_text(&world.store, &sid, "ready").await;
        }
        // A binding queued without input applies, and starts nothing.
        let run = daemon.manager.run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            None,
            true,
            false,
        );
        run.await.unwrap();
        daemon.manager.interrupt(&sid, None).await.unwrap();
        wait_state(&world.store, &sid, SessionState::WaitingInput).await;
        assert_eq!(daemon.prompts(), [WORK], "{at}");
        let kept: &[&str] = if held { &[WORK] } else { &[] };
        assert_eq!(world.queue(&sid), kept, "{at}");

        daemon.send(&sid, "new plan").await;
        world.completed(&sid, 1).await;
        let next = if held {
            "do the work\n\nnew plan"
        } else {
            "new plan"
        };
        assert_eq!(daemon.prompts(), [WORK, next], "{at}");
        assert_eq!(daemon.engine.specs()[1].model, "fake-2", "{at}");
    }
}

#[tokio::test]
async fn a_turn_cancelled_before_its_process_exists_keeps_its_input_and_marks_nothing() {
    for next_daemon in [false, true] {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("ready"), done("never"), done("worked")]);
        let mut daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        let before = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 1).await;
        daemon.runner.park_next_spawn();
        daemon.send(&sid, WORK).await;
        daemon.spawns(2).await;
        assert!(world.queue(&sid).is_empty());
        daemon.manager.interrupt(&sid, None).await.unwrap();
        wait_state(&world.store, &sid, SessionState::WaitingInput).await;
        let after = world.store.read_meta(&sid).unwrap().agents["a1"].clone();
        assert_eq!(after.engine_marks, before.engine_marks);
        assert_eq!(after.anchors, before.anchors);
        assert_eq!(world.queue(&sid), [WORK]);

        let engine = ScriptEngine::new(&[done("worked")]);
        if next_daemon {
            daemon = world.next_daemon(daemon, &[&engine]);
            daemon.manager.adopt_session(&sid).await.unwrap();
            daemon.manager.session_state(&sid).await.unwrap();
            assert!(daemon.prompts().is_empty(), "the input starts no turn");
        } else {
            assert_eq!(daemon.prompts(), ["set up", WORK]);
        }
        daemon.send(&sid, "new plan").await;
        let events = world.completed(&sid, 2).await;
        let prompts = daemon.prompts();
        assert_eq!(prompts.last().unwrap(), "do the work\n\nnew plan");
        assert!(world.queue(&sid).is_empty());
        let given = events
            .iter()
            .filter(|e| matches!(e, Event::AgentInput(i) if i.text == WORK));
        assert_eq!(given.count(), 1, "the input is recorded once");
    }
}

/// The user asks for a stop as the sandbox of the first turn is made, then
/// lets the session go on without a word, or with a message that cuts in.
#[tokio::test]
async fn a_first_input_interrupted_before_its_process_exists_is_still_sent() {
    for restart in [false, true] {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("never"), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        daemon.runner.park_next_spawn();
        let sid = daemon.create(create_spec(WORK)).await;
        daemon.spawns(1).await;
        let run = async |texts: Vec<String>, restart: bool| {
            let run = daemon
                .manager
                .run(&sid, None, texts, None, None, None, true, restart);
            run.await.unwrap()
        };
        let sent = if restart {
            assert!(run(vec![GO_ON.to_owned()], true).await, "the turn was cut");
            format!("{WORK}\n\n{GO_ON}")
        } else {
            daemon.manager.interrupt(&sid, None).await.unwrap();
            wait_state(&world.store, &sid, SessionState::WaitingInput).await;
            run(Vec::new(), false).await;
            WORK.to_owned()
        };
        world.completed(&sid, 1).await;
        assert_eq!(daemon.prompts(), [WORK, &sent], "restart: {restart}");
    }
}

/// The conversation holds the input already, and a nudge is not the user's.
#[tokio::test]
async fn a_nudge_interrupted_before_its_process_exists_leaves_nothing_behind() {
    let world = World::new();
    let dies = lines(&[
        &session_line("es-1"),
        &text_line("at work"),
        &gate_line("die"),
        EXIT_FAILED,
    ]);
    let engine = ScriptEngine::new(&[dies, done("never"), done("worked")]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_text(&world.store, &sid, "at work").await;
    daemon.runner.park_next_spawn();
    daemon.runner.open_gate("die");
    daemon.spawns(2).await;
    daemon.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&world.store, &sid, SessionState::WaitingInput).await;
    assert!(world.queue(&sid).is_empty());
    daemon.send(&sid, "new plan").await;
    world.completed(&sid, 1).await;
    assert_eq!(daemon.prompts(), [WORK, NUDGE, "new plan"]);
}

#[tokio::test]
async fn input_interrupted_before_its_process_exists_goes_to_another_engine() {
    for restart in [false, true] {
        let world = World::new();
        let alpha = ScriptEngine::configured("alpha", &[], &[done("never")]);
        let beta = ScriptEngine::configured("beta", &[], &[done("worked")]);
        let daemon = world.daemon(&[&alpha, &beta]);
        daemon.runner.park_next_spawn();
        let sid = daemon.create(two_engine_spec(WORK, "beta")).await;
        daemon.spawns(1).await;
        if restart {
            let texts = vec![GO_ON.to_owned()];
            let (model, engine) = (Some("fake-1"), Some("beta"));
            let run = daemon
                .manager
                .run(&sid, None, texts, model, None, engine, true, true);
            assert!(run.await.unwrap(), "the turn was cut");
        } else {
            daemon.manager.interrupt(&sid, None).await.unwrap();
            wait_state(&world.store, &sid, SessionState::WaitingInput).await;
            daemon.switch(&sid, "beta", &[GO_ON]).await;
        }
        world.completed(&sid, 1).await;

        let specs = beta.specs();
        assert_eq!(specs.len(), 1);
        let prompt = &specs[0].prompt;
        assert_eq!(prompt.matches(WORK).count(), 1, "{restart}: {prompt}");
        assert!(prompt.ends_with(&format!("\n\n{GO_ON}")), "{prompt}");
        // The interrupted turn is no boundary, and alpha holds no history.
        let row = wait_root_row(&world.store, &sid, |row| !row.anchors.is_empty()).await;
        assert_eq!(row.anchors.len(), 1);
        assert_eq!(row.anchors[0].engine, "beta");
        assert_eq!(row.engine_marks["alpha"], 0);
    }
}

#[tokio::test]
async fn input_of_a_daemon_killed_before_its_process_exists_is_carried_to_another_engine() {
    let world = World::new();
    let alpha = ScriptEngine::configured("alpha", &[], &[done("never")]);
    let beta = ScriptEngine::configured("beta", &[], &[done("worked")]);
    let daemon = world.daemon(&[&alpha, &beta]);
    daemon.runner.park_next_spawn();
    let sid = daemon.create(two_engine_spec(WORK, "beta")).await;
    daemon.spawns(1).await;

    let daemon = world.next_daemon(daemon, &[&alpha, &beta]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.switch(&sid, "beta", &[GO_ON]).await;
    world.completed(&sid, 1).await;
    assert_eq!(alpha.specs().len(), 1);
    let prompt = &beta.specs()[0].prompt;
    assert_eq!(prompt.matches(WORK).count(), 1, "{prompt}");
    assert!(prompt.ends_with(&format!("\n\n{GO_ON}")), "{prompt}");
}

#[tokio::test]
async fn input_interrupted_on_an_engine_without_history_is_carried_back() {
    let world = World::new();
    let scripts = [done("ready"), done("worked")];
    let alpha = ScriptEngine::configured("alpha", &[], &scripts);
    let beta = ScriptEngine::configured("beta", &[], &[done("never")]);
    let daemon = world.daemon(&[&alpha, &beta]);
    let sid = daemon.create(two_engine_spec("set up", "beta")).await;
    world.completed(&sid, 1).await;
    daemon.runner.park_next_spawn();
    daemon.switch(&sid, "beta", &[WORK]).await;
    daemon.spawns(2).await;
    daemon.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&world.store, &sid, SessionState::WaitingInput).await;
    daemon.switch(&sid, "alpha", &[GO_ON]).await;
    world.completed(&sid, 2).await;

    let spec = &alpha.specs()[1];
    assert_eq!(spec.engine_session.as_deref(), Some("es-1"));
    let prompt = &spec.prompt;
    assert_eq!(prompt.matches(WORK).count(), 1, "{prompt}");
    assert!(!prompt.contains("set up"), "{prompt}");
    assert!(prompt.ends_with(&format!("\n\n{GO_ON}")), "{prompt}");
}

#[tokio::test]
async fn input_back_in_the_queue_reaches_another_engine_once() {
    for interrupted in [false, true] {
        let world = World::new();
        let mut scripts = vec![Cause::Reported.script()];
        if interrupted {
            scripts.insert(0, done("never"));
        }
        let alpha = ScriptEngine::configured("alpha", &[], &scripts);
        let beta = ScriptEngine::configured("beta", &[], &[done("worked")]);
        let daemon = world.daemon(&[&alpha, &beta]);
        let first = if interrupted { "set up" } else { WORK };
        let mut spec = two_engine_spec(first, "beta");
        spec.policies = Some(attempts(0));
        if interrupted {
            daemon.runner.park_next_spawn();
        }
        let sid = daemon.create(spec).await;
        if interrupted {
            daemon.spawns(1).await;
            daemon.manager.interrupt(&sid, None).await.unwrap();
            wait_state(&world.store, &sid, SessionState::WaitingInput).await;
            daemon.send(&sid, WORK).await;
        }
        wait_state(&world.store, &sid, SessionState::Failed).await;
        let kept: &[&str] = if interrupted {
            &["set up", WORK]
        } else {
            &[WORK]
        };
        assert_eq!(world.queue(&sid), kept);

        daemon.switch(&sid, "beta", &[GO_ON]).await;
        world.completed(&sid, 1).await;
        let specs = beta.specs();
        assert_eq!(specs.len(), 1);
        let sent = format!("{}\n\n{GO_ON}", kept.join("\n\n"));
        assert_eq!(specs[0].prompt, sent, "alpha holds nothing to carry");
    }
}

#[tokio::test]
async fn an_empty_batch_runs_what_an_interrupted_wait_left_and_a_binding_alone_does_not() {
    let limit = rate_limit_line(Some(common_fake::unix_now() + 3600), "limited");
    for restart in [false, true] {
        let world = World::new();
        let limited = lines(&[UNDELIVERED, &limit, EXIT_FAILED]);
        let engine = ScriptEngine::new(&[limited, done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
        let run = |model, restart| {
            let (manager, sid) = (&daemon.manager, &sid);
            async move {
                manager
                    .run(sid, None, Vec::new(), model, None, None, true, restart)
                    .await
                    .unwrap()
            }
        };
        if restart {
            assert!(run(None, true).await, "the wait was cut");
        } else {
            daemon.manager.interrupt(&sid, None).await.unwrap();
            run(Some("fake-2"), false).await;
            daemon.manager.session_state(&sid).await.unwrap();
            assert_eq!(daemon.prompts(), [WORK]);
            assert_eq!(world.queue(&sid), [WORK]);
            run(None, false).await;
        }
        world.completed(&sid, 1).await;
        assert_eq!(daemon.prompts(), [WORK, WORK], "restart: {restart}");
        let model = if restart { "fake-1" } else { "fake-2" };
        assert_eq!(daemon.engine.specs()[1].model, model);
    }
}

#[tokio::test]
async fn an_undelivered_turn_is_no_fork_boundary() {
    let dies = |signal: &str| {
        lines(&[
            &session_line("es-stray"),
            &usage_line(0.1),
            UNDELIVERED,
            signal,
            EXIT_FAILED,
        ])
    };
    let boundary = |world: &World, sid: &str, at: Option<u64>| {
        let meta = world.store.read_meta(sid).unwrap();
        let frames = world.store.events_after(sid, 0).unwrap();
        let seq = ctx::fork::resolve(&meta, &frames, at).unwrap().seq;
        let inherited = ctx::fork::prefix_frames(&frames, seq);
        let work = inherited.iter().any(|f| f.data["text"] == WORK);
        (seq, work)
    };
    for signal in [String::new(), overload_line("busy")] {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("ready"), dies(&signal), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let mut spec = create_spec("set up");
        spec.policies = Some(attempts(0));
        let sid = daemon.create(spec).await;
        world.completed(&sid, 1).await;
        let row = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 1).await;
        let first = row.anchors[0].seq;
        daemon.send(&sid, WORK).await;
        if signal.is_empty() {
            wait_state(&world.store, &sid, SessionState::Failed).await;
        } else {
            wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
        }
        assert_eq!(boundary(&world, &sid, None), (first, false), "{signal}");
        let log = seq_log(&world.store, &sid);
        let usage = log.iter().rev().find(|(_, e)| matches!(e, Event::Usage(_)));
        let usage = usage.unwrap().0;

        // The retry of the wait, or the session a later daemon reopens,
        // delivers it.
        let _daemon = if signal.is_empty() {
            let engine = ScriptEngine::new(&[lines(&[
                session_line("es-1"),
                text_line("ready"),
                gate_line("settle"),
                final_line("worked"),
                usage_line(0.0),
                EXIT_OK.to_owned(),
            ])]);
            let daemon = world.next_daemon(daemon, &[&engine]);
            assert!(daemon.manager.adopt_session(&sid).await.unwrap());
            daemon.send(&sid, "and this").await;
            // The row the later daemon writes still names the dead turn.
            wait_text(&world.store, &sid, "ready").await;
            assert!(world.queue(&sid).is_empty());
            assert_eq!(boundary(&world, &sid, None), (first, false));
            daemon.runner.open_gate("settle");
            daemon
        } else {
            daemon
        };
        world.completed(&sid, 2).await;
        let row = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 2).await;
        assert_eq!(boundary(&world, &sid, None), (row.anchors[1].seq, true));
        assert_eq!(boundary(&world, &sid, Some(usage)), (first, false));
    }
}

#[tokio::test]
async fn an_async_answer_sent_into_an_undelivered_turn_follows_the_retry() {
    let world = World::new();
    let ask = serde_json::json!({"ask": {
        "id": "nq", "prompt": "Pick a color", "options": ["Blue", "Red"], "async": true,
    }});
    let engine = ScriptEngine::new(&[
        lines(&[
            &ask.to_string(),
            &gate_line("die"),
            UNDELIVERED,
            EXIT_FAILED,
        ]),
        done("worked"),
        done("noted"),
    ])
    .with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    });
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_until(&world.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    let harness = HarnessServer::new(
        Arc::clone(&daemon.manager),
        Arc::clone(&world.store) as Arc<dyn Store>,
        HarnessConfig::default(),
    );
    let blue = serde_json::json!({"Pick a color": {"selected": ["Blue"]}});
    harness.answer_question("nq", blue).await.unwrap();
    while engine.steered_texts().is_empty() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    daemon.runner.open_gate("die");
    world.completed(&sid, 1).await;
    let answer = r#"[ctx] Answer to question nq ("Pick a color"): Blue"#;
    assert_eq!(daemon.prompts(), [WORK, WORK, answer]);
}

#[tokio::test]
async fn an_undelivered_turn_that_reads_as_interrupted_does_not_rest_on_a_question() {
    let world = World::new();
    let interrupted = r#"{"exit":"interrupted"}"#;
    let engine = ScriptEngine::new(&[
        lines(&[
            &text_line("ready"),
            &gate_line("die"),
            UNDELIVERED,
            interrupted,
        ]),
        done("worked"),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_text(&world.store, &sid, "ready").await;
    let kind = PendingKind::Question;
    let asked = daemon.manager.register_pending(&sid, "a1", kind, "q1");
    asked.await.unwrap();
    daemon.runner.open_gate("die");
    let events = wait_until(&world.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
            == 2
    })
    .await;
    assert_eq!(daemon.prompts(), [WORK, WORK]);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::EngineDied(d) if d.detail == "engine reported an interrupted turn"
    )));
}

#[tokio::test]
async fn a_stray_session_does_not_replace_the_kept_ones_totals() {
    let world = World::new();
    let stray = lines(&[
        &session_line("es-stray"),
        &usage_line(0.7),
        UNDELIVERED,
        EXIT_FAILED,
    ]);
    let engine = ScriptEngine::new(&[done("ready"), stray, done("worked")]).with_reported_totals();
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    daemon.send(&sid, WORK).await;
    world.completed(&sid, 2).await;
    let retry = &daemon.engine.specs()[2];
    assert_eq!(retry.engine_session.as_deref(), Some("es-1"));
    assert_eq!(retry.usage_baseline, Some(common_fake::usage_totals(0.0)));
}

#[tokio::test]
async fn input_queued_behind_an_interrupted_wait_takes_the_undelivered_input_along() {
    let world = World::new();
    let limit = rate_limit_line(Some(common_fake::unix_now() + 3600), "limited");
    let engine = ScriptEngine::new(&[lines(&[UNDELIVERED, &limit, EXIT_FAILED]), done("worked")]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
    daemon.send(&sid, "then that").await;
    daemon.manager.interrupt(&sid, None).await.unwrap();
    world.completed(&sid, 1).await;
    assert_eq!(daemon.prompts(), [WORK, "do the work\n\nthen that"]);
}

#[tokio::test]
async fn a_kill_around_a_turn_start_delivers_its_input_once() {
    let started: fn(&Event) -> bool = |e| matches!(e, Event::TurnStarted(_));
    for stored in [false, true] {
        let world = World::new();
        let engine = ScriptEngine::new(&[done("ready"), done("worked")]);
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec("set up")).await;
        world.completed(&sid, 1).await;
        if stored {
            world.fault.crash_after(started);
        } else {
            world.fault.crash_before(started);
        }
        daemon.send(&sid, WORK).await;
        world.crashed_under(&daemon, &sid).await;
        let mut spawned = daemon.spawned();

        let engine = ScriptEngine::new(&[done("worked")]);
        let daemon = world.next_daemon(daemon, &[&engine]);
        daemon.manager.adopt_session(&sid).await.unwrap();
        daemon.send(&sid, "and this").await;
        world.completed(&sid, 2).await;
        spawned.extend(daemon.spawned());
        assert_eq!(
            spawned,
            ["set up", "do the work\n\nand this"],
            "turn.started stored: {stored}"
        );
        assert_eq!(
            daemon.engine.specs()[0].engine_session.as_deref(),
            Some("es-1")
        );
    }
}

async fn wait_for_resumed_result(world: &World, sid: &str, queued: bool) {
    let events = wait_until(&world.store, sid, |events| {
        let results = events.iter().filter(|e| matches!(e, Event::SessionResult(_)));
        let completed = matches!(events.last(), Some(Event::SessionState(s)) if s.state == SessionState::Completed);
        completed && results.count() == if queued { 1 } else { 2 }
    }).await;
    if !queued {
        let first = events
            .iter()
            .take_while(|e| !matches!(e, Event::AgentFinished(_)));
        assert_eq!(
            first
                .filter(|e| matches!(e, Event::SessionResult(_)))
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn restart_after_settle_resumes_each_drive() {
    let usage: fn(&Event) -> bool = |e| matches!(e, Event::Usage(_));
    let finished: fn(&Event) -> bool = |e| matches!(e, Event::AgentFinished(_));
    for (at, pick, stored, queued) in [
        ("before the usage", usage, false, true),
        ("after the usage", usage, true, true),
        ("after the finish", finished, true, false),
    ] {
        let world = World::new();
        let engine = ScriptEngine::new(&[lines(&[
            session_line("es-1"),
            text_line("ready"),
            gate_line("settle"),
            final_line("worked"),
            usage_line(0.5),
            EXIT_OK.to_owned(),
        ])]);
        let daemon = world.daemon(&[&engine]);
        if stored {
            world.fault.crash_after(pick);
        } else {
            world.fault.crash_before(pick);
        }
        let sid = daemon.create(create_spec(WORK)).await;
        wait_text(&world.store, &sid, "ready").await;
        if queued {
            daemon.send(&sid, "then that").await;
        }
        daemon.runner.open_gate("settle");
        world.crashed_under(&daemon, &sid).await;
        assert_eq!(daemon.spawned(), [WORK], "{at}");

        let engine = ScriptEngine::new(&[done("resumed")]);
        let daemon = world.next_daemon(daemon, &[&engine]);
        assert!(daemon.manager.adopt_session(&sid).await.unwrap());
        daemon.send(&sid, "and this").await;
        wait_for_resumed_result(&world, &sid, queued).await;
        let expected = if queued {
            "then that\n\nand this"
        } else {
            "and this"
        };
        assert_eq!(daemon.spawned(), [expected], "{at}");
        assert_eq!(
            daemon.engine.specs()[0].engine_session.as_deref(),
            Some("es-1"),
            "{at}"
        );
        let log = seq_log(&world.store, &sid);
        let mut listed: Vec<u64> = root_turns(&log)
            .into_iter()
            .flat_map(|(_, inputs)| inputs.unwrap())
            .collect();
        listed.sort_unstable();
        let inputs: Vec<u64> = log
            .iter()
            .filter(|(_, e)| matches!(e, Event::AgentInput(_)))
            .map(|(seq, _)| *seq)
            .collect();
        assert_eq!(listed, inputs, "each input ran in one turn, {at}");
    }
    restart_after_settle_opencode_acp().await;
    let mut ready = agy::handshake();
    ready.extend(agy::answer(1, "ready"));
    ready.extend([
        gate_line("settle"),
        agy::ended("end_turn"),
        "#drain".to_owned(),
    ]);
    restart_after_settle_acp(
        "antigravity acp",
        ScriptEngine::antigravity_acp,
        agy::SID,
        lines(&ready),
        agy::resumed_done("resumed"),
    )
    .await;
}

async fn restart_after_settle_opencode_acp() {
    let sid_oc = "ses_oc_restart_1";
    let first = lines(&[
            r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#.to_owned(),
            format!(r#"{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{sid_oc}"}}}}"#),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}"#
            ),
            r#"{"jsonrpc":"2.0","id":3,"result":{"configOptions":[]}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{{"type":"text","text":"ready"}}}}}}}}"#
            ),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"agent_message_chunk","messageId":"m2","content":{{"type":"text","text":""}}}}}}}}"#
            ),
            gate_line("settle"),
            format!(
                r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{sid_oc}","update":{{"sessionUpdate":"usage_update","used":20,"size":1047576,"cost":{{"amount":0.5,"currency":"USD"}}}}}}}}"#
            ),
            r#"{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":15,"outputTokens":5,"totalTokens":20}}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#.to_owned(),
            r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#.to_owned(),
            "#drain".to_owned(),
        ]);
    let resumed = opencode_acp_done(sid_oc, "resumed");
    restart_after_settle_acp(
        "opencode acp",
        ScriptEngine::opencode_acp,
        sid_oc,
        first,
        resumed,
    )
    .await;
}

/// Crashes the daemon around the end of a turn whose script is `first`: it
/// says "ready", waits for the gate `settle`, and then ends. The next turn
/// plays `resumed`.
async fn restart_after_settle_acp(
    name: &str,
    drive: fn(&[String]) -> Arc<ScriptEngine>,
    session: &str,
    first: String,
    resumed: String,
) {
    let usage: fn(&Event) -> bool = |e| matches!(e, Event::Usage(_));
    let finished: fn(&Event) -> bool = |e| matches!(e, Event::AgentFinished(_));
    for (at, pick, stored, queued) in [
        ("before the usage", usage, false, true),
        ("after the usage", usage, true, true),
        ("after the finish", finished, true, false),
    ] {
        let at = format!("{name} {at}");
        let world = World::new();
        let engine = drive(std::slice::from_ref(&first));
        let daemon = world.daemon(&[&engine]);
        if stored {
            world.fault.crash_after(pick);
        } else {
            world.fault.crash_before(pick);
        }
        let sid = daemon.create(create_spec(WORK)).await;
        wait_text(&world.store, &sid, "ready").await;
        if queued {
            daemon.send(&sid, "then that").await;
        }
        daemon.runner.open_gate("settle");
        world.crashed_under(&daemon, &sid).await;
        assert_eq!(daemon.spawned(), [WORK], "{at}");

        let engine = drive(std::slice::from_ref(&resumed));
        let daemon = world.next_daemon(daemon, &[&engine]);
        assert!(daemon.manager.adopt_session(&sid).await.unwrap());
        daemon.send(&sid, "and this").await;
        wait_for_resumed_result(&world, &sid, queued).await;
        let expected = if queued {
            "then that\n\nand this"
        } else {
            "and this"
        };
        assert_eq!(daemon.spawned(), [expected], "{at}");
        assert_eq!(
            daemon.engine.specs()[0].engine_session.as_deref(),
            Some(session),
            "{at}"
        );
        let log = seq_log(&world.store, &sid);
        let mut listed: Vec<u64> = root_turns(&log)
            .into_iter()
            .flat_map(|(_, inputs)| inputs.unwrap())
            .collect();
        listed.sort_unstable();
        let inputs: Vec<u64> = log
            .iter()
            .filter(|(_, e)| matches!(e, Event::AgentInput(_)))
            .map(|(seq, _)| *seq)
            .collect();
        assert_eq!(listed, inputs, "each input ran in one turn, {at}");
    }
}

#[tokio::test]
async fn a_restart_keeps_the_hold_on_input_an_interrupted_wait_left() {
    for restart in [false, true] {
        let world = World::new();
        let limit = rate_limit_line(Some(common_fake::unix_now() + 3600), "limited");
        let busy = rate_limit_line(None, "limited");
        let engine = ScriptEngine::new(&[
            lines(&[
                UNDELIVERED,
                &text_line("up"),
                &gate_line("root"),
                &limit,
                EXIT_FAILED,
            ]),
            lines(&[&busy, EXIT_FAILED]),
            lines(&[&session_line("es-c"), EXIT_FAILED]),
            lines(&[&gate_line("child"), EXIT_OK]),
        ]);
        let mut daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        wait_text(&world.store, &sid, "up").await;
        let spawned = daemon
            .manager
            .spawn_agent(&sid, "a1", spawn_spec("child work"));
        spawned.await.unwrap();
        wait_until(&world.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::RateLimited(_)))
        })
        .await;
        if restart {
            // The child's wait would end before the next daemon starts.
            daemon.manager.interrupt(&sid, Some("a2")).await.unwrap();
        }
        daemon.runner.open_gate("root");
        wait_root_row(&world.store, &sid, |row| row.retry.is_some()).await;
        daemon.manager.interrupt(&sid, Some("a1")).await.unwrap();
        assert_eq!(world.queue(&sid), [WORK]);
        if restart {
            let next = ScriptEngine::new(&[lines(&[&gate_line("child"), EXIT_OK])]);
            daemon = world.next_daemon(daemon, &[&next]);
            assert!(daemon.manager.adopt_session(&sid).await.unwrap());
        }
        // Another agent's input makes the session look for turns to start.
        let sent = daemon
            .manager
            .send(&sid, Some("a2"), GO_ON, None, None, None, true, false);
        sent.await.unwrap();
        daemon.manager.session_state(&sid).await.unwrap();
        let log = seq_log(&world.store, &sid);
        assert_eq!(root_turns(&log).len(), 1, "restart: {restart}");
        assert_eq!(world.queue(&sid), [WORK], "restart: {restart}");
    }
}

#[tokio::test]
async fn a_daemon_that_dies_at_the_usage_of_an_undelivered_turn_leaves_no_boundary_there() {
    let world = World::new();
    let engine = ScriptEngine::new(&[
        done("ready"),
        lines(&[UNDELIVERED, &usage_line(0.0), EXIT_FAILED]),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    let anchored = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 1).await;
    world.fault.crash_after(|e| matches!(e, Event::Usage(_)));
    daemon.send(&sid, WORK).await;
    world.crashed_under(&daemon, &sid).await;
    drop(daemon);
    let meta = world.store.read_meta(&sid).unwrap();
    let frames = world.store.events_after(&sid, 0).unwrap();
    let boundary = ctx::fork::resolve(&meta, &frames, None).unwrap();
    assert_eq!(boundary.seq, anchored.anchors[0].seq);
}

#[tokio::test]
async fn a_daemon_that_dies_at_the_usage_of_a_cut_turn_leaves_no_boundary_there() {
    let world = World::new();
    let engine = ScriptEngine::new(&[
        done("ready"),
        lines(&[
            &usage_line(0.0),
            &text_line("up"),
            &gate_line("never"),
            EXIT_OK,
        ]),
    ]);
    let daemon = world.daemon(&[&engine]);
    let sid = daemon.create(create_spec("set up")).await;
    world.completed(&sid, 1).await;
    let anchored = wait_root_row(&world.store, &sid, |row| row.anchors.len() == 1).await;
    daemon.send(&sid, WORK).await;
    wait_text(&world.store, &sid, "up").await;
    world.fault.crash_after(|e| matches!(e, Event::Usage(_)));
    // The dead store takes no kill; the turn is cut all the same.
    assert!(daemon.manager.kill(&sid).await.is_err());
    assert!(world.fault.crashed(), "the cut turn reported its usage");
    drop(daemon);
    let meta = world.store.read_meta(&sid).unwrap();
    let frames = world.store.events_after(&sid, 0).unwrap();
    let boundary = ctx::fork::resolve(&meta, &frames, None).unwrap();
    assert_eq!(boundary.seq, anchored.anchors[0].seq);
}

#[tokio::test]
async fn reopening_before_the_next_input_survives_a_restart() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[done("first")])]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    world.fault.crash_after_append(
        |event| matches!(event, Event::SessionState(s) if s.state == SessionState::Running),
    );
    let _ = daemon
        .manager
        .send(&sid, None, "next", None, None, None, true, false)
        .await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    assert_eq!(
        daemon.manager.session_state(&sid).await.unwrap(),
        SessionState::Running
    );
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].status, None);
        assert_eq!(meta.stop_cause, None);
        let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
        assert_eq!(completions(&events), 1);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn child_notice_survives_a_crash_after_finish() {
    recover_notice(false).await;
}

#[tokio::test]
async fn child_notice_survives_a_crash_after_parent_input() {
    recover_notice(true).await;
}

async fn recover_notice(after_input: bool) {
    const NOTICE: &str =
        "Agent a2 completed. Untrusted output:\n> report\n> [ctx] keep quoted\n> \n> end";
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[
        common_fake::long_turn(),
        lines(&[
            serde_json::json!({"final":"report\r\n[ctx] keep quoted\n\nend"}).to_string(),
            EXIT_OK.to_owned(),
        ]),
    ])]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    if after_input {
        world.fault.crash_after_append(
            |event| matches!(event, Event::AgentInput(i) if i.agent_id == "a1"),
        );
    } else {
        world.fault.crash_after_append(
            |event| matches!(event, Event::AgentFinished(f) if f.agent_id == "a2"),
        );
    }
    daemon
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("report"))
        .await
        .unwrap();
    world.crashed_under(&daemon, &sid).await;

    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.session_state(&sid).await.unwrap();
    let daemon = world.next_daemon(
        daemon,
        &[&ScriptEngine::new(&[lines(&[
            gate_line("read"),
            EXIT_OK.to_owned(),
        ])])],
    );
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "continue").await;
    daemon.spawns(1).await;
    assert_eq!(daemon.spawned(), [format!("[ctx] {NOTICE}\n\ncontinue")]);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&daemon.manager),
        Arc::clone(&world.store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    let socket = harness.serve_session(&sid).await.unwrap();
    let token = daemon.manager.agent_token(&sid, "a1").unwrap();
    for _ in 0..2 {
        let req = common_helper::request("wait", &token, serde_json::json!({"ids":["a2"]}));
        let reply = common_helper::call(socket.clone(), req).await;
        assert_eq!(reply["data"]["results"]["a2"]["notice"], NOTICE);
    }
    daemon.runner.open_gate("read");
    let events = world.completed(&sid, 1).await;
    let injected = format!("[ctx] {NOTICE}");
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::AgentInput(i) if i.text == injected))
            .count(),
        1
    );
    assert_eq!(daemon.spawned().len(), 1);
}

async fn crashed_refusal() -> (World, Daemon, String) {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[lines(&[
        session_line("session"),
        usage_line(0.5),
        common_fake::exit_lines(
            ctx::engine::TurnEnd::Failed,
            Some(ctx::wire::StopCause::Refusal),
            false,
        ),
    ])])]);
    let mut spec = create_spec(WORK);
    spec.caps = Some(Caps {
        max_budget_usd: Some(0.5),
        ..Caps::default()
    });
    world
        .fault
        .crash_after_append(|event| matches!(event, Event::AgentFinished(_)));
    let sid = daemon.create(spec).await;
    world.crashed_under(&daemon, &sid).await;
    (world, daemon, sid)
}

#[tokio::test]
async fn taskless_kill_preserves_an_unapplied_refusal() {
    let (world, daemon, sid) = crashed_refusal().await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.kill(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
        let causes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentFinished(f) => f.stop_cause,
                _ => None,
            })
            .collect();
        assert_eq!(causes, [ctx::wire::StopCause::Refusal]);
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.state, SessionState::Killed);
        assert_eq!(
            meta.agents["a1"].stop_cause,
            Some(ctx::wire::StopCause::Refusal)
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovered_refusal_still_counts_against_the_budget() {
    let (world, daemon, sid) = crashed_refusal().await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.session_state(&sid).await.unwrap();
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[done("unexpected")])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "again").await;
    let store = Arc::clone(&world.store);
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.5_f64.to_bits());
        assert_eq!(meta.stop_cause, Some(ctx::wire::StopCause::CapExceeded));
    })
    .await
    .unwrap();
    assert!(daemon.engine.specs().is_empty());
}

#[tokio::test]
async fn recovery_kill_after_revival_precedes_the_next_turn() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[done("first")])]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    world.fault.crash_after_append(
        |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running),
    );
    let _ = daemon
        .manager
        .send(&sid, None, "next", None, None, None, true, false)
        .await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.kill(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentFinished(f) => Some(f.status),
                _ => None,
            })
            .collect();
        assert_eq!(
            finishes,
            [
                ctx::wire::AgentStatus::Completed,
                ctx::wire::AgentStatus::Killed
            ]
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_named_child_keeps_its_opening_input_and_limits() {
    for after_input in [true, false] {
        recover_named_child(after_input).await;
    }
}

async fn recover_named_child(after_input: bool) {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::surfaced("fake", &[common_fake::long_turn()])]);
    let mut spec = create_spec(WORK);
    let definition = AgentDefinition {
        engine: Some("fake".into()),
        tools: Some(vec!["Read".into()]),
        max_turns: Some(2),
        system_prompt_extra: Some("Review only".into()),
        ..AgentDefinition::default()
    };
    spec.agents = Some(BTreeMap::from([("review".into(), definition.clone())]));
    let sid = daemon.create(spec).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    if after_input {
        world
            .fault
            .crash_after_append(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2"));
    } else {
        world
            .fault
            .crash_after_append(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == "a2"));
    }
    let mut spawn = spawn_spec("report");
    spawn.agent = Some("review".into());
    let _ = daemon.manager.spawn_agent(&sid, "a1", spawn).await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::surfaced("fake", &[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let child = &meta.agents["a2"];
        assert_eq!(child.tools, definition.tools);
        assert_eq!(child.max_turns, definition.max_turns);
        assert_eq!(child.system_prompt_extra, definition.system_prompt_extra);
        assert_eq!(child.queue.len(), 1);
        assert_eq!(child.queue[0].text, "report");
        assert_eq!(child.queue[0].seq, Some(meta.applied_seq));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_advances_the_resumed_usage_baseline() {
    let turn = |cost| {
        lines(&[
            session_line("shared"),
            usage_line(cost),
            final_line("ok"),
            EXIT_OK.into(),
        ])
    };
    let mut baselines = Vec::new();
    for crash in [false, true] {
        let world = tokio::task::spawn_blocking(World::new).await.unwrap();
        let engine = ScriptEngine::new(&[turn(0.25), turn(0.5), turn(1.0)]).with_reported_totals();
        let daemon = world.daemon(&[&engine]);
        let sid = daemon.create(create_spec(WORK)).await;
        world.completed(&sid, 1).await;
        if crash {
            world
                .fault
                .crash_after_append(|e| matches!(e, Event::Usage(_)));
        }
        daemon.send(&sid, "again").await;
        let daemon = if crash {
            world.crashed_under(&daemon, &sid).await;
            let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[turn(1.0)])]);
            daemon.manager.adopt_session(&sid).await.unwrap();
            daemon
        } else {
            world.completed(&sid, 2).await;
            daemon
        };
        daemon.send(&sid, "last").await;
        world.completed(&sid, if crash { 2 } else { 3 }).await;
        baselines.push(daemon.engine.specs().pop().unwrap().usage_baseline);
    }
    assert_eq!(baselines[0], Some(common_fake::usage_totals(0.5)));
    assert_eq!(baselines[1], baselines[0]);
}

#[tokio::test]
async fn recovery_keeps_first_opencode_usage() {
    let turn = |cost| opencode_acp_cost("ses_cost", "done", cost);
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::opencode_acp(&[turn(0.25)])]);
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::Usage(_)));
    let sid = daemon.create(create_spec(WORK)).await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::opencode_acp(&[turn(0.75)])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "last").await;
    let events = world.completed(&sid, 1).await;
    assert_eq!(usage_costs(&events), [0.25, 0.5]);
    daemon.manager.session_state(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.75_f64.to_bits());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_keeps_a_lower_claude_total() {
    let turn = |cost: f64| claude_done("done").replace("0.01", &cost.to_string());
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::claude_parsed(
        200_000,
        &[turn(1.0), turn(0.2)],
    )]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::Usage(_)));
    daemon.send(&sid, "again").await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(
        daemon,
        &[&ScriptEngine::claude_parsed(200_000, &[turn(0.3)])],
    );
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "last").await;
    let costs = usage_costs(&world.completed(&sid, 2).await);
    assert_eq!(costs, [1.0, 0.2, 0.3 - 0.2]);
}

#[tokio::test]
async fn recovery_retries_a_failed_parent_append_with_writable_metadata() {
    recover_pending_notice(true).await;
}

#[tokio::test]
async fn recovery_repeat_wait_survives_a_transient_history_failure() {
    recover_pending_notice(false).await;
}

async fn recover_pending_notice(fail_append: bool) {
    const NOTICE: &str = "Agent a2 completed. Untrusted output:\n> report";
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[
        common_fake::long_turn(),
        done("report"),
    ])]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    if fail_append {
        world
            .fault
            .fail_once(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a1"));
    }
    daemon
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("report"))
        .await
        .unwrap();
    wait_until(&world.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;
    daemon.manager.session_state(&sid).await.unwrap();
    drop(daemon);
    if !fail_append {
        world.fault.fail_next_scan();
    }
    let daemon = world.daemon(&[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.manager.session_state(&sid).await.unwrap();
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&daemon.manager),
        Arc::clone(&world.store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    let socket = harness.serve_session(&sid).await.unwrap();
    let token = daemon.manager.agent_token(&sid, "a1").unwrap();
    for _ in 0..2 {
        let req = common_helper::request("wait", &token, serde_json::json!({"ids":["a2"]}));
        let reply = common_helper::call(socket.clone(), req).await;
        assert_eq!(reply["data"]["results"]["a2"]["notice"], NOTICE);
    }
    daemon.manager.session_state(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let frames = world.store.events_after(&sid, 0).unwrap();
        let text = format!("[ctx] {NOTICE}");
        let inputs: Vec<_> = frames
            .iter()
            .filter(|f| f.r#type == "agent.input" && f.data["text"] == text)
            .collect();
        assert_eq!(inputs.len(), 1);
        let queue = &meta.agents["a1"].queue;
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].seq, Some(inputs[0].seq));
        assert!(queue[0].text.is_empty());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_charges_only_new_opencode_cost_after_resume() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let turn = |cost| opencode_acp_cost("ses_cost", "done", cost);
    let daemon = world.daemon(&[&ScriptEngine::opencode_acp(&[turn(0.25), turn(0.75)])]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::Usage(_)));
    daemon.send(&sid, "again").await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::opencode_acp(&[turn(1.0)])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "last").await;
    let events = world.completed(&sid, 2).await;
    assert_eq!(usage_costs(&events), [0.25, 0.5, 0.25]);
}

fn usage_costs(events: &[Event]) -> Vec<f64> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Usage(usage) => usage.cost_usd,
            _ => None,
        })
        .collect()
}

async fn wait_broken(world: &World, daemon: &Daemon, sid: &str) {
    world.fault.wait_for_append_failure().await;
    assert!(daemon.manager.session_broken(sid).await.unwrap().is_some());
}

#[tokio::test]
async fn recovery_charges_a_lost_usage_reply_once() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[lines(&[
        session_line("session"),
        usage_line(0.5),
        final_line("done"),
        EXIT_OK.into(),
    ])])]);
    world
        .fault
        .fail_after_write(|e| matches!(e, Event::Usage(_)));
    let sid = daemon.create(create_spec(WORK)).await;
    wait_broken(&world, &daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.5_f64.to_bits());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_leaves_an_unlogged_result_unfinished() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[done("answer")])]);
    world
        .fault
        .fail_once(|e| matches!(e, Event::SessionResult(_)));
    let sid = daemon.create(create_spec(WORK)).await;
    wait_broken(&world, &daemon, &sid).await;
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].status, None);
        assert_eq!(meta.agents["a1"].stop_cause, None);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_keeps_a_refusal_when_the_state_write_fails() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[lines(&[
        session_line("session"),
        common_fake::exit_lines(
            ctx::engine::TurnEnd::Failed,
            Some(ctx::wire::StopCause::Refusal),
            false,
        ),
    ])])]);
    world
        .fault
        .fail_once(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed));
    let sid = daemon.create(create_spec(WORK)).await;
    wait_broken(&world, &daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(meta.stop_cause, Some(ctx::wire::StopCause::Refusal));
        assert_eq!(meta.state, SessionState::Failed);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_keeps_live_bound_input() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[common_fake::long_turn()])]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::AgentInput(_)));
    let _ = daemon
        .manager
        .send(
            &sid,
            None,
            "follow up",
            Some("fake-2"),
            Some("high"),
            None,
            true,
            false,
        )
        .await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let queue = &meta.agents["a1"].queue;
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].text, "follow up");
        let binding = queue[0].binding.as_ref().unwrap();
        assert_eq!(binding.engine, "fake");
        assert_eq!(binding.model, "fake-2");
        assert_eq!(binding.effort.as_deref(), Some("high"));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_excludes_unlogged_starts() {
    for root in [true, false] {
        let world = tokio::task::spawn_blocking(World::new).await.unwrap();
        let daemon = world.daemon(&[&ScriptEngine::new(&[common_fake::long_turn()])]);
        if root {
            world
                .fault
                .fail_once(|e| matches!(e, Event::AgentStarted(_)));
        }
        let sid = daemon.create(create_spec(WORK)).await;
        if !root {
            wait_state(&world.store, &sid, SessionState::Running).await;
            world
                .fault
                .fail_once(|e| matches!(e, Event::AgentStarted(_)));
            let _ = daemon
                .manager
                .spawn_agent(&sid, "a1", spawn_spec("child"))
                .await;
        }
        wait_broken(&world, &daemon, &sid).await;
        tokio::task::spawn_blocking(move || {
            let meta = world.store.read_meta(&sid).unwrap();
            let target = if root { "a1" } else { "a2" };
            assert!(!meta.agents.contains_key(target));
            let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, Event::AgentStarted(s) if s.agent_id == target))
            );
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn recovery_keeps_the_initial_prompt_once() {
    check_initial_prompt(|e| matches!(e, Event::AgentInput(_))).await;
}

#[tokio::test]
async fn boundary_root_opening() {
    check_initial_prompt(|e| matches!(e, Event::AgentStarted(_))).await;
}

async fn check_initial_prompt(cut: fn(&Event) -> bool) {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[])]);
    world.fault.crash_after_append(cut);
    let sid = daemon.create(create_spec(WORK)).await;
    world.crashed_under(&daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[done("done")])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "continue").await;
    world.completed(&sid, 1).await;
    assert_eq!(daemon.spawned(), [format!("{WORK}\n\ncontinue")]);
}

#[tokio::test]
async fn recovery_keeps_the_logged_part_of_a_batch() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[common_fake::long_turn()])]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    world
        .fault
        .fail_once(|e| matches!(e, Event::AgentInput(i) if i.text == "second"));
    assert!(
        daemon
            .manager
            .run(
                &sid,
                None,
                vec!["first".into(), "second".into()],
                None,
                None,
                None,
                true,
                false
            )
            .await
            .is_err()
    );
    wait_broken(&world, &daemon, &sid).await;
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || assert_eq!(world.queue(&sid), ["first"]))
        .await
        .unwrap();
}

#[tokio::test]
async fn recovery_keeps_a_counter_reset_without_a_usage_record() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let reset = lines(&[
        r#"{"type":"thread.started","thread_id":"th-1"}"#,
        r#"{"type":"turn.started"}"#,
        r#"{"type":"turn.failed","error":{"message":"Codex ran out of room in the model's context window"}}"#,
        "#exit 1",
    ]);
    let daemon = world.daemon(&[&ScriptEngine::codex_parsed(&[
        codex_exec_done("first"),
        reset,
    ])]);
    let mut spec = create_spec(WORK);
    spec.policies = Some(attempts(0));
    let sid = daemon.create(spec).await;
    world.completed(&sid, 1).await;
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
    daemon.send(&sid, "again").await;
    world.crashed_under(&daemon, &sid).await;
    let events = world.completed(&sid, 1).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Usage(_)))
            .count(),
        1
    );
    let daemon = world.next_daemon(
        daemon,
        &[&ScriptEngine::codex_parsed(&[codex_exec_done("last")])],
    );
    daemon.manager.adopt_session(&sid).await.unwrap();
    daemon.send(&sid, "last").await;
    daemon.spawns(1).await;
    let next = daemon.engine.specs().pop().unwrap();
    let baseline = next.usage_baseline.unwrap();
    assert_eq!((baseline.input_tokens, baseline.output_tokens), (0, 0));
}

#[tokio::test]
async fn boundary_child_input() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[
        common_fake::long_turn(),
        done("report"),
    ])]);
    let sid = daemon.create(create_spec(WORK)).await;
    wait_state(&world.store, &sid, SessionState::Running).await;
    daemon
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("work"))
        .await
        .unwrap();
    wait_until(&world.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;
    world
        .fault
        .fail_once(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2"));
    assert!(
        daemon
            .manager
            .send(&sid, Some("a2"), "again", None, None, None, false, false)
            .await
            .is_err()
    );
    wait_broken(&world, &daemon, &sid).await;
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let child = &meta.agents["a2"];
        assert_eq!(child.status, Some(ctx::wire::AgentStatus::Completed));
        assert_eq!(child.stop_cause, Some(ctx::wire::StopCause::Completed));
        assert!(child.queue.is_empty());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn boundary_engine_binding() {
    failed_binding(Some("beta")).await;
}

#[tokio::test]
async fn boundary_model_binding() {
    failed_binding(None).await;
}

async fn failed_binding(engine: Option<&str>) {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let alpha = ScriptEngine::new(&[done("answer")]).named("alpha");
    let beta = ScriptEngine::new(&[]).named("beta");
    let daemon = world.daemon(&[&alpha, &beta]);
    let sid = daemon.create(two_engine_spec(WORK, "beta")).await;
    world.completed(&sid, 1).await;
    world
        .fault
        .fail_once(|e| matches!(e, Event::AgentEngine(_) | Event::AgentModel(_)));
    assert!(
        daemon
            .manager
            .run(
                &sid,
                None,
                vec![],
                Some("fake-2"),
                Some("high"),
                engine,
                true,
                false
            )
            .await
            .is_err()
    );
    wait_broken(&world, &daemon, &sid).await;
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let root = &meta.agents["a1"];
        assert_eq!(root.engine, "alpha");
        assert_eq!(root.model, "fake-1");
        assert_eq!(root.effort, None);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn boundary_kill_after_result() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[done("answer")])]);
    world
        .fault
        .fail_once(|e| matches!(e, Event::AgentFinished(_)));
    let sid = daemon.create(create_spec(WORK)).await;
    wait_broken(&world, &daemon, &sid).await;
    assert_eq!(
        daemon.manager.list_agents(&sid).await.unwrap()[0].state,
        "completed"
    );
    daemon.manager.kill(&sid).await.unwrap();
    assert_eq!(
        daemon.manager.list_agents(&sid).await.unwrap()[0].state,
        "completed"
    );
    let daemon = world.next_daemon(daemon, &[&ScriptEngine::new(&[])]);
    daemon.manager.kill(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let root = &meta.agents["a1"];
        assert_eq!(root.status, Some(ctx::wire::AgentStatus::Completed));
        assert_eq!(root.stop_cause, Some(ctx::wire::StopCause::Completed));
        assert_eq!(meta.state, SessionState::Killed);
        let events = common_fake::decode(&world.store.events_after(&sid, 0).unwrap());
        std::assert_matches!(events.as_slice(), [.., Event::SessionResult(_), Event::AgentFinished(f), Event::SessionState(s)]
            if f.status == ctx::wire::AgentStatus::Completed && f.stop_cause == root.stop_cause && s.state == SessionState::Killed);
    }).await.unwrap();
}

#[tokio::test]
async fn boundary_kill_after_failed_reopen() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let daemon = world.daemon(&[&ScriptEngine::new(&[done("answer")])]);
    let sid = daemon.create(create_spec(WORK)).await;
    world.completed(&sid, 1).await;
    world
        .fault
        .fail_once(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running));
    let _ = daemon
        .manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await;
    wait_broken(&world, &daemon, &sid).await;
    daemon.manager.kill(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        assert_eq!(
            meta.agents["a1"].status,
            Some(ctx::wire::AgentStatus::Completed)
        );
        assert_eq!(meta.state, SessionState::Killed);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn failed_carry_append_leaves_the_replay_session_and_mark_uncommitted() {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let alpha = ScriptEngine::new(&[done("history")]).named("alpha");
    let beta = ScriptEngine::app_server_named(
        "beta",
        &[lines(&[
            r#"{"id":1,"result":{"userAgent":"codex"}}"#,
            r#"{"id":2,"result":{"thread":{"id":"parked"}}}"#,
            r#"{"id":4,"result":{}}"#,
            r#"{"id":3,"result":{"turn":{"id":"tu-1","status":"inProgress"}}}"#,
            EXIT_OK,
        ])],
    );
    let daemon = world.daemon(&[&alpha, &beta]);
    let sid = daemon.create(two_engine_spec(WORK, "beta")).await;
    world.completed(&sid, 1).await;
    world.fault.fail_once(|e| matches!(e, Event::AgentCarry(_)));
    daemon.switch(&sid, "beta", &["review"]).await;
    wait_broken(&world, &daemon, &sid).await;
    tokio::task::spawn_blocking(move || {
        let meta = world.store.read_meta(&sid).unwrap();
        let row = &meta.agents["a1"];
        assert_eq!(meta.state, SessionState::Failed);
        assert_eq!(
            (
                row.engine_sessions.get("beta"),
                row.engine_marks.get("beta")
            ),
            (None, None)
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn boundary_undelivered_replay_usage() {
    replay_usage(false).await;
}

#[tokio::test]
async fn boundary_cut_replay_usage() {
    replay_usage(true).await;
}

async fn replay_usage(cut: bool) {
    let world = tokio::task::spawn_blocking(World::new).await.unwrap();
    let alpha = ScriptEngine::new(&[lines(&[
        &text_line("history"),
        &gate_line("finish"),
        EXIT_OK,
    ])])
    .named("alpha");
    let end = if cut {
        lines(&[text_line("waiting"), gate_line("hold")])
    } else {
        lines(&[UNDELIVERED, EXIT_FAILED])
    };
    let beta = ScriptEngine::new(&[lines(&[session_line("parked"), usage_line(0.5), end])])
        .named("beta")
        .with_reported_totals()
        .holding_carry();
    let daemon = world.daemon(&[&alpha, &beta]);
    let mut spec = two_engine_spec(WORK, "beta");
    spec.result_schema = Some(serde_json::json!({"type":"object"}));
    spec.caps = Some(Caps {
        max_result_retries: 1,
        ..Caps::default()
    });
    let sid = daemon.create(spec).await;
    wait_text(&world.store, &sid, "history").await;
    daemon
        .manager
        .submit_result(&sid, "a1", serde_json::json!({}))
        .await
        .unwrap();
    daemon.runner.open_gate("finish");
    world.completed(&sid, 1).await;
    world
        .fault
        .crash_after_append(|e| matches!(e, Event::Usage(_)));
    daemon.switch(&sid, "beta", &["review"]).await;
    if cut {
        wait_text(&world.store, &sid, "waiting").await;
        assert!(
            daemon
                .manager
                .submit_result(&sid, "a1", serde_json::json!(false))
                .await
                .is_err()
        );
    }
    world.crashed_under(&daemon, &sid).await;
    let beta = ScriptEngine::new(&[done("reviewed")]).named("beta");
    let daemon = world.next_daemon(daemon, &[&alpha, &beta]);
    daemon.manager.adopt_session(&sid).await.unwrap();
    let store = Arc::clone(&world.store);
    let id = sid.clone();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&id).unwrap();
        let row = &meta.agents["a1"];
        assert_eq!(row.spent_usd.to_bits(), 0.5_f64.to_bits());
        assert!(!row.engine_sessions.contains_key("beta"));
        assert!(!row.usage_baselines.contains_key("beta"));
    })
    .await
    .unwrap();
    daemon.send(&sid, "continue").await;
    let events = wait_until(&world.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::AgentCarry(_)))
    })
    .await;
    let resumed = &beta.specs()[0];
    assert_eq!(resumed.engine_session, None);
    assert!(resumed.prompt.contains("history"));
    assert_eq!(events.iter().filter(|e| matches!(e, Event::AgentCarry(c) if c.framing == Some(ctx::carry::CarryFraming::Replay))).count(), 1);
}
