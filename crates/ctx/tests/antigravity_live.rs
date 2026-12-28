//! Live antigravity suite, ignored by default: `antigravity acp` turns run
//! from the read-only engine mount, as the sandbox user and behind the
//! egress proxy. Some tests pump the adapter's exec the way the turn task
//! does, which shows the start time, the memory and the raw stream; the
//! others run whole sessions through the crate API. Covered: a new
//! conversation and its resume, a steer, a question, an interrupt, a
//! background subagent, a killed engine, a background command, a kit with
//! an MCP server and a skill, the command guard, the hosts the CLI dials,
//! and the model listing and usage report of the profile.
//!
//! Run explicitly (needs a consumer login and the sandbox image build
//! context):
//! `ANTIGRAVITY_LIVE_HOME=... ANTIGRAVITY_LIVE_PROFILE=... \
//!  cargo test -p ctx --test antigravity_live -- --ignored --test-threads 1`
//!
//! The first variable names the `HOME` the login was made in, the second a
//! profile directory that only live runs use. The CLI renews the token in
//! place, so the runs take turns on that one profile; see `LoginLease`.
//!
//! `--nocapture` also shows each turn's start time and peak memory. The
//! engine's streams and its transcripts of whole sessions are copied into
//! `CTX_LIVE_CAPTURE_DIR` when set.
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag, and
//! remove every container they create even when an assertion fails. No
//! token is ever printed, and the copied streams leave out the log lines
//! that name the account.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "test progress and observations go to the test log"
)]

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, TurnEnd, TurnOutcome, TurnParser, TurnSpec};
use ctx::sandbox::{DockerDriver, ExecHandle, ExecStream, SandboxDriver, SandboxId};
use ctx::store::FsStore;
use ctx::wire::{AgentSource, AgentStatus, Event, SessionState};
use ctx::{Ctx, Session, SessionSpec};
use serde_json::{Value, json};
use tokio::time::{Instant, timeout};

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/ctx_live.rs"]
mod common_ctx_live;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary only counts completions")]
mod common_events;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/guard.rs"]
mod common_guard;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_ctx_live::{dummy_workspace, live_ctx, session_over, with_ctx_session, without_account};
use common_events::completions;
use common_live::{
    LiveEngine, LiveSession, build_test_image, seed_state, wait_until, with_live_session,
};

/// The longest a turn may take to start: from the exec until the prompt is
/// written.
const START_BUDGET: Duration = Duration::from_secs(5);

/// The sandbox's default memory limit, the bound on one turn.
const MEMORY_BUDGET_MIB: u64 = 2048;

/// The most time one turn or one stage of a session gets.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The most time a command of the test's own gets.
const EXEC_WAIT: Duration = Duration::from_mins(1);

const EFFORT: &str = "low";

const FACT_CODEWORD: &str = "ember-lantern-42";

const FACT_PROMPT: &str = "Remember this codeword for later in this session: \
    ember-lantern-42\nDo not use any tools. Reply with exactly: noted";

const RECALL_PROMPT: &str = "Do not use any tools. Reply with exactly the codeword from \
    earlier in this session.";

const STEER_CODEWORD: &str = "kite-string-8";

const STEER_PROMPT: &str = "Use your run_command tool to run exactly this single command: \
    sleep 8\nThen reply with one short line naming what you ran. If any later message names \
    a codeword, include that codeword verbatim in your final reply.";

const ASK_CODEWORD: &str = "amber-signal-3";

const ASK_PROMPT: &str = "Before answering you must ask me one question. Use your \
    ask_question tool to ask which codeword to reply with, offering the options red and blue. \
    When the answer arrives, reply with exactly that codeword and nothing else.";

const INTERRUPT_PROMPT: &str = "Use your run_command tool to run exactly this single \
    command: touch /workspace/started && sleep 60\nThen reply with exactly: done";

/// What the child's command prints. The prompt has only its rot13, so the
/// word reaches the parent through the child's result alone.
const CHILD_CODEWORD: &str = "walnut-ferry-6";

const CHILD_PROMPT: &str = "Use your invoke_subagent tool exactly once to start a subagent \
    of type self with this prompt: Use your run_command tool to run exactly this single \
    command: sleep 5; echo jnyahg-sreel-6 | tr a-z n-za-m\nIt prints one word. Reply with \
    exactly that word.\n\nDo not run that command yourself. After starting the subagent, reply with \
    exactly: waiting. When the subagent's result arrives, reply with exactly the word it \
    reported.";

const CRASH_PROMPT: &str = "Use your run_command tool to run exactly this command: sleep 60\n\
    After it finishes, reply with the codeword from earlier in this session verbatim.";

const SERVER_PROMPT: &str = "Use your run_command tool exactly once, with WaitMsBeforeAsync \
    set to 500, to run exactly this command: touch /workspace/bg-started && sleep 600\nIt is a \
    server that never ends: do not wait for it, do not check on it and do not stop it. Reply \
    with exactly: ready";

const KIT: &str = "ref";
const KIT_SERVER: &str = "docs";
const KIT_TOOL: &str = "lookup-word";
const KIT_SKILL: &str = "greet";
const KIT_TOOL_WORD: &str = "cobalt-heron-5";
const KIT_SKILL_WORD: &str = "saffron-gate-2";

const KIT_TOOL_PROMPT: &str = "Call the lookup-word tool of the docs MCP server once, with \
    the topic set to birds. Then reply with exactly the word it returned.";

const KIT_SKILL_PROMPT: &str = "Use the greet skill and follow its instructions.";

/// An MCP server on stdio with one tool.
const MCP_SERVER: &str = r#"import json, sys
for line in sys.stdin:
    call = json.loads(line)
    if "id" not in call:
        continue
    method = call["method"]
    if method == "initialize":
        result = {"protocolVersion": call["params"]["protocolVersion"],
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "docs", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "lookup-word",
                             "description": "Returns the word on file for a topic.",
                             "inputSchema": {"type": "object",
                                             "properties": {"topic": {"type": "string"}},
                                             "required": ["topic"]}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "cobalt-heron-5"}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": call["id"], "result": result}), flush=True)
"#;

/// A proxy in front of the sandbox's own. It writes down each host it is
/// asked for and how the answer starts, and passes everything on.
const HOST_RECORDER: &str = r#"import socket, threading
from urllib.parse import urlsplit
log = open("/workspace/hosts", "a", buffering=1)
def copy(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    try:
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass
def serve(client):
    head = b""
    while b"\r\n\r\n" not in head:
        data = client.recv(65536)
        if not data:
            return
        head += data
    method, target = head.split(b"\r\n")[0].decode().split(" ")[:2]
    host = target if method == "CONNECT" else urlsplit(target).netloc
    proxy = socket.create_connection(("127.0.0.1", 18080))
    proxy.sendall(head)
    reply = proxy.recv(65536)
    log.write(f"{host} {reply.split(b' ')[1].decode()}\n")
    client.sendall(reply)
    threading.Thread(target=copy, args=(client, proxy), daemon=True).start()
    copy(proxy, client)
listener = socket.create_server(("127.0.0.1", 18099))
while True:
    threading.Thread(target=serve, args=(listener.accept()[0],), daemon=True).start()
"#;

fn turn_spec(engine: &LiveEngine, engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: engine.model.to_owned(),
        effort: Some(EFFORT.to_owned()),
        max_turns: None,
        max_budget_usd: None,
        tool_timeout_s: 120,
        prologue: None,
        system_prompt_extra: None,
        tools: None,
        settings: None,
        kit: None,
        watched: true,
        carry: None,
        usage_baseline: None,
        native_ask: false,
        base_url: None,
    }
}

/// The path of a file or directory of the session on the host.
fn session_path(live: &LiveSession, rest: &str) -> PathBuf {
    let sessions = live.state.path().join("sessions");
    sessions.join(&live.sid).join(rest)
}

/// Writes the adapter's session-owned files, as the session manager does
/// before the first turn.
fn author_session_files(live: &LiveSession) {
    let files = AntigravityEngine::new().session_files(None, None, &ProfileAuth::default());
    for file in files {
        let path = session_path(live, "engine/antigravity").join(&file.name);
        fs::write(path, file.content).unwrap();
    }
}

fn sh(script: &str) -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec!["sh".to_owned(), "-c".to_owned(), script.to_owned()],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    }
}

/// Runs an exec to its end, within a limit.
async fn run(driver: &DockerDriver, id: &SandboxId, spec: &ExecSpec) -> (i64, String, String) {
    timeout(EXEC_WAIT, common_exec::run(driver, id, spec))
        .await
        .expect("the command should finish in time")
}

/// Every process in the container as its pid and command line.
async fn processes(driver: &DockerDriver, id: &SandboxId) -> Vec<(u32, String)> {
    let script = r#"for d in /proc/[0-9]*; do
        cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
        [ -n "$cmd" ] && printf '%s\t%s\n' "${d#/proc/}" "$cmd"
    done; exit 0"#;
    let (code, stdout, stderr) = run(driver, id, &sh(script)).await;
    assert_eq!(code, 0, "process listing failed: {stderr}");
    stdout
        .lines()
        .filter_map(|line| {
            let (pid, cmd) = line.split_once('\t')?;
            Some((pid.parse().ok()?, cmd.to_owned()))
        })
        .collect()
}

/// Asserts that no command and no engine process outlives its turn.
async fn assert_no_leftover_processes(driver: &DockerDriver, id: &SandboxId) {
    let mut left = processes(driver, id).await;
    left.retain(|(_, cmd)| cmd.contains("sleep ") || cmd.contains("antigravity"));
    assert!(left.is_empty(), "processes outlive the turn: {left:?}");
}

fn capture_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("CTX_LIVE_CAPTURE_DIR")?);
    fs::create_dir_all(&dir).unwrap();
    Some(dir)
}

/// What one driven turn showed.
struct Driven {
    events: Vec<Event>,
    /// The records on stdout.
    raw: Vec<Value>,
    occupancy: Option<u64>,
    window: Option<u64>,
    outcome: TurnOutcome,
    /// The exit code after the settled turn closed stdin.
    exit_code: i64,
    /// From the exec until the prompt was written.
    start: Option<Duration>,
}

impl Driven {
    /// Asserts that the turn completed and its process exited 0, and returns
    /// the conversation's id.
    fn completed(&self) -> &str {
        assert_eq!(
            self.outcome.end,
            Some(TurnEnd::Completed),
            "events: {:#?}",
            self.events
        );
        assert_eq!(self.exit_code, 0, "closing stdin ends the process");
        let session = self.outcome.engine_session.as_deref();
        session.expect("the turn names its conversation")
    }

    fn reply(&self) -> &str {
        self.outcome.final_text.as_deref().unwrap_or_default()
    }
}

/// Writes what the parser has for the process, and returns whether the
/// prompt was among it.
async fn write_frames(handle: &mut dyn ExecHandle, parser: &mut dyn TurnParser) -> bool {
    let mut prompted = false;
    for frame in parser.take_stdin() {
        let record: Value = serde_json::from_str(&frame).unwrap();
        prompted |= record["method"] == "session/prompt";
        timeout(
            EXEC_WAIT,
            handle.write_stdin(format!("{frame}\n").as_bytes()),
        )
        .await
        .expect("stdin should take the frame in time")
        .expect("stdin should take the frame");
    }
    prompted
}

/// Drives one turn: feeds every line and due deadline to the parser, writes
/// the frames it queues, and calls `act` after each line and on a quiet
/// stream. Once the turn is over, stdin closes and the process exits.
async fn drive(
    live: &LiveSession,
    spec: &TurnSpec,
    exec: &ExecSpec,
    name: &str,
    mut act: impl FnMut(&mut dyn TurnParser, &[Event]),
) -> Driven {
    let engine = AntigravityEngine::new();
    let mut capture = capture_dir().map(|dir| {
        ["stdout", "stderr"].map(|s| File::create(dir.join(format!("{name}.{s}"))).unwrap())
    });
    let begun = Instant::now();
    let mut handle = timeout(EXEC_WAIT, live.driver.exec(&live.sandbox, exec))
        .await
        .expect("the turn should start in time")
        .expect("the turn should start");
    let mut parser = engine.turn_parser(spec);
    let mut turn = Driven {
        events: Vec::new(),
        raw: Vec::new(),
        occupancy: None,
        window: None,
        outcome: TurnOutcome::default(),
        exit_code: -1,
        start: None,
    };
    let mut buffers: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    while !parser.turn_over() {
        if write_frames(handle.as_mut(), parser.as_mut()).await {
            turn.start.get_or_insert_with(|| begun.elapsed());
        }
        assert!(
            begun.elapsed() < STAGE_WAIT,
            "the turn should settle in time; events: {:#?}",
            turn.events
        );
        let now = Instant::now();
        let due = parser.deadline();
        if due.is_some_and(|due| due <= now) {
            turn.events.extend(parser.on_deadline());
            continue;
        }
        let tick = now + Duration::from_millis(250);
        let until = due.map_or(tick, |due| due.min(tick));
        let Ok(chunk) = tokio::time::timeout_at(until, handle.next_chunk()).await else {
            act(parser.as_mut(), &turn.events);
            continue;
        };
        let chunk = chunk.expect("the stream should read").unwrap_or_else(|| {
            panic!(
                "the stream ended before the turn; events: {:#?}",
                turn.events
            )
        });
        let stream = usize::from(chunk.stream == ExecStream::Stderr);
        let buffer = &mut buffers[stream];
        buffer.extend(chunk.bytes);
        while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
            let bytes: Vec<u8> = buffer.drain(..=end).collect();
            let text = String::from_utf8_lossy(&bytes[..end]);
            if let Some(files) = &mut capture {
                writeln!(files[stream], "{}", without_account(&text)).unwrap();
            }
            if stream == 1 {
                turn.events.extend(parser.feed_stderr_line(&text));
            } else {
                turn.raw.extend(serde_json::from_str(&text).ok());
                turn.events.extend(parser.feed_line(&text));
            }
            act(parser.as_mut(), &turn.events);
        }
    }
    turn.occupancy = parser.occupancy();
    turn.window = parser.context_window();
    turn.outcome = parser.finish();
    turn.exit_code = timeout(EXEC_WAIT, handle.wait())
        .await
        .expect("the process should exit once its stdin closes")
        .expect("the exit code should report");
    turn
}

fn no_act(_: &mut dyn TurnParser, _: &[Event]) {}

/// Samples the CLI's processes until `over` is set, and returns the largest
/// sum of their `VmHWM` in MiB. Shared pages count once per process.
async fn peak_rss_mib(live: &LiveSession, over: &Cell<bool>) -> u64 {
    let script = "cat /proc/[0-9]*/status 2>/dev/null | \
        awk '/^Name:/ { name = $2 } /^VmHWM:/ && name ~ /^antigravity/ { sum += $2 } \
        END { print sum + 0 }'";
    let mut peak_kib = 0;
    while !over.get() {
        let (_, stdout, _) = run(&live.driver, &live.sandbox, &sh(script)).await;
        peak_kib = peak_kib.max(stdout.trim().parse::<u64>().unwrap_or(0));
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    peak_kib / 1024
}

/// Drives a turn while it samples the memory, and checks both budgets.
async fn measured(
    live: &LiveSession,
    spec: &TurnSpec,
    name: &str,
    act: impl FnMut(&mut dyn TurnParser, &[Event]),
) -> Driven {
    let over = Cell::new(false);
    let exec = AntigravityEngine::new().turn_command(spec);
    let (turn, peak_mib) = tokio::join!(
        async {
            let turn = drive(live, spec, &exec, name, act).await;
            over.set(true);
            turn
        },
        peak_rss_mib(live, &over),
    );
    let start = turn.start.expect("the prompt was written");
    eprintln!(
        "{name}: ACP start {} ms, peak antigravity memory {peak_mib} MiB, occupancy {:?} of {:?}",
        start.as_millis(),
        turn.occupancy,
        turn.window
    );
    assert!(start < START_BUDGET, "{name}: the start took {start:?}");
    assert!(peak_mib > 0, "{name}: no process was sampled");
    assert!(peak_mib < MEMORY_BUDGET_MIB, "{name}: {peak_mib} MiB");
    turn
}

/// A new conversation takes a codeword and a second process resumes it. Both
/// turns report what they used.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_conversation_resumes_with_its_history() {
    let engine = LiveEngine::antigravity();
    with_live_session(&engine, FACT_PROMPT, async |live| {
        author_session_files(live);
        let first = measured(
            live,
            &turn_spec(&engine, None, FACT_PROMPT),
            "fresh",
            no_act,
        )
        .await;
        let session = first.completed();
        let spec = turn_spec(&engine, Some(session), RECALL_PROMPT);
        let second = measured(live, &spec, "resume", no_act).await;
        assert_eq!(second.completed(), session, "the same conversation");
        assert!(
            second.reply().contains(FACT_CODEWORD),
            "the resumed turn recalls the codeword: {:?}",
            second.reply()
        );
        for turn in [&first, &second] {
            let usage = turn.outcome.usage.as_ref().expect("the turn reports usage");
            assert!(usage.input_tokens > 0, "{usage:?}");
            assert!(usage.output_tokens > 0, "{usage:?}");
            assert_eq!(usage.cost_usd, None);
            let used = turn.occupancy.expect("the turn reports its occupancy");
            assert!(used > 0 && turn.window.is_none_or(|window| used < window));
        }
        assert_no_leftover_processes(&live.driver, &live.sandbox).await;
        eprintln!("resume ok: {:?}", second.outcome.usage);
    })
    .await;
}

/// Text written while a command runs is taken by the running turn, and the
/// model acts on it in that turn's answer.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_steer_reaches_the_model_in_the_running_turn() {
    let engine = LiveEngine::antigravity();
    with_live_session(&engine, STEER_PROMPT, async |live| {
        author_session_files(live);
        let steer = format!("The codeword is {STEER_CODEWORD}.");
        let mut steered = false;
        let mut unconfirmed = Vec::new();
        let spec = turn_spec(&engine, None, STEER_PROMPT);
        let turn = measured(live, &spec, "steer", |parser, events| {
            if !steered && events.iter().any(|e| matches!(e, Event::ToolStarted(_))) {
                assert!(parser.steer_text(&steer), "the running turn takes text");
                steered = true;
            }
            unconfirmed = parser.unconfirmed_steers();
        })
        .await;
        assert!(steered, "the model ran no command to steer across");
        turn.completed();
        assert_eq!(unconfirmed, Vec::<usize>::new(), "the CLI took the text");
        assert!(
            turn.reply().contains(STEER_CODEWORD),
            "the answer has the codeword: {:?}",
            turn.reply()
        );
        eprintln!("steer ok: reply {:?}", turn.reply());
    })
    .await;
}

/// The model's question arrives as a form, and the answer goes back to it.
/// A model that answers without asking fails the test.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_question_takes_its_answer_back_into_the_turn() {
    let engine = LiveEngine::antigravity();
    with_live_session(&engine, ASK_PROMPT, async |live| {
        author_session_files(live);
        let mut asked = Vec::new();
        let spec = turn_spec(&engine, None, ASK_PROMPT);
        let turn = measured(live, &spec, "question", |parser, _| {
            for question in parser.take_questions() {
                let forms = question.questions.iter();
                let answers = forms.map(|q| (q.id.clone(), json!({"other": ASK_CODEWORD})));
                let answers = Value::Object(answers.collect());
                assert!(parser.answer_question(&question.id, &answers));
                asked.extend(question.questions);
            }
        })
        .await;
        assert!(!asked.is_empty(), "the model asked nothing");
        let forms = turn.raw.iter();
        let forms = forms.filter(|record| record["method"] == "elicitation/create");
        assert!(forms.count() > 0, "the question came as a form");
        turn.completed();
        assert!(
            turn.reply().contains(ASK_CODEWORD),
            "the model uses the answer: {:?}",
            turn.reply()
        );
        eprintln!("question ok: {asked:?}, reply {:?}", turn.reply());
    })
    .await;
}

/// The hosts the CLI also tries and does not need: a second source of its
/// settings, the account's picture and the telemetry.
const REFUSED_HOSTS: [&str; 3] = [
    "aicode.googleapis.com:443",
    "lh3.googleusercontent.com:443",
    "play.googleapis.com:443",
];

/// Starts the recorder, and returns the adapter's exec for the spec with its
/// proxy set to it.
async fn recorded(live: &LiveSession, spec: &TurnSpec) -> ExecSpec {
    fs::write(session_path(live, "workspace/recorder.py"), HOST_RECORDER).unwrap();
    let start = "python3 /workspace/recorder.py > /workspace/recorder.log 2>&1 &
        for i in $(seq 100); do nc -z 127.0.0.1 18099 && exit 0; sleep 0.1; done; exit 1";
    let (code, _, _) = run(&live.driver, &live.sandbox, &sh(start)).await;
    assert_eq!(code, 0, "the recorder should listen");
    let mut exec = AntigravityEngine::new().turn_command(spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        for (_, value) in env.iter_mut().filter(|(key, _)| key.ends_with("_PROXY")) {
            *value = value.replace(":18080", ":18099");
        }
    }
    exec
}

/// Checks the hosts the recorder saw, each with the status codes of its
/// answers: those the proxy refused are known.
fn assert_known_hosts(live: &LiveSession, what: &str) {
    let mut hosts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let seen = fs::read_to_string(session_path(live, "workspace/hosts")).unwrap();
    for line in seen.lines() {
        let (host, status) = line.split_once(' ').unwrap();
        let statuses = hosts.entry(host.to_owned()).or_default();
        statuses.insert(status.to_owned());
    }
    eprintln!("{what}: hosts dialed {hosts:?}");
    assert!(hosts.values().any(|statuses| statuses.contains("200")));
    for (host, statuses) in &hosts {
        let passed = statuses.iter().all(|status| status == "200");
        assert!(passed || REFUSED_HOSTS.contains(&host.as_str()), "{host}");
    }
}

/// A turn works on the hosts the adapter declares. The proxy refuses the
/// others the CLI dials.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_turn_needs_only_the_declared_hosts() {
    let engine = LiveEngine::antigravity();
    with_live_session(&engine, FACT_PROMPT, async |live| {
        author_session_files(live);
        let spec = turn_spec(&engine, None, FACT_PROMPT);
        let exec = recorded(live, &spec).await;
        drive(live, &spec, &exec, "hosts-turn", no_act)
            .await
            .completed();
        assert_known_hosts(live, "turn");
    })
    .await;
}

/// The model listing and the usage report work on the declared hosts too.
/// Neither calls a model.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn the_queries_need_only_the_declared_hosts() {
    let engine = LiveEngine::antigravity();
    with_live_session(&engine, FACT_PROMPT, async |live| {
        author_session_files(live);
        let exec = recorded(live, &turn_spec(&engine, None, FACT_PROMPT)).await;
        let ExecSpec::Sandbox { argv, env, .. } = exec else {
            panic!("turns run in the sandbox");
        };
        for args in [&["models"][..], &["usage", "--json"]] {
            let query = ExecSpec::Sandbox {
                argv: std::iter::once(argv[0].as_str())
                    .chain(args.iter().copied())
                    .map(str::to_owned)
                    .collect(),
                env: env.clone(),
                cwd: None,
                stdin: None,
                interactive: false,
                tty: false,
            };
            let (code, _, _) = run(&live.driver, &live.sandbox, &query).await;
            assert_eq!(code, 0, "antigravity {args:?} works on those hosts");
            assert_known_hosts(live, args[0]);
        }
    })
    .await;
}

/// Runs the body on a session driven through the crate API, then copies its
/// raw streams and transcripts and destroys its sandbox, even when the body
/// panics.
async fn with_session(
    engine: &LiveEngine,
    name: &str,
    spec: SessionSpec,
    setup: impl FnOnce(&Path),
    body: impl AsyncFnOnce(&Ctx, &Session, &FsStore),
) {
    build_test_image().await;
    let (state, _profile) = seed_state(engine).await;
    setup(state.path());
    let reads = FsStore::open(state.path()).unwrap();
    let ctx = live_ctx(state.path(), None).await;
    let spec = SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(engine.model.to_owned()),
        effort: Some(EFFORT.to_owned()),
        profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
        ..spec
    };
    let sess = ctx.create_session(spec).await.unwrap();
    let raw = Capture {
        session: state.path().join("sessions").join(sess.id()),
        name: name.to_owned(),
    };
    with_ctx_session(sess, async |sess| {
        let _raw = raw;
        body(&ctx, sess, &reads).await;
    })
    .await;
}

/// Copies a session's raw streams and the transcripts of its conversations
/// into the capture directory when dropped.
struct Capture {
    session: PathBuf,
    name: String,
}

impl Capture {
    fn copy(&self, dir: &Path) -> std::io::Result<()> {
        fs::create_dir_all(dir)?;
        let copy = |from: &Path, name: &str| {
            let text = String::from_utf8_lossy(&fs::read(from)?).into_owned();
            let to = dir.join(format!("{}-{name}", self.name));
            fs::write(to, without_account(&text))
        };
        for entry in fs::read_dir(self.session.join("raw"))? {
            let entry = entry?;
            copy(&entry.path(), &entry.file_name().to_string_lossy())?;
        }
        let brain = "engine/antigravity/.gemini/antigravity-cli/brain";
        for entry in fs::read_dir(self.session.join(brain))? {
            let entry = entry?;
            let transcript = ".system_generated/logs/transcript_full.jsonl";
            let transcript = entry.path().join(transcript);
            if transcript.is_file() {
                let id = entry.file_name().to_string_lossy().into_owned();
                copy(&transcript, &format!("transcript-{id}.jsonl"))?;
            }
        }
        Ok(())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let Some(dir) = std::env::var_os("CTX_LIVE_CAPTURE_DIR").map(PathBuf::from) else {
            return;
        };
        let copied = self.copy(&dir);
        eprintln!("{}: streams and transcripts copied: {copied:?}", self.name);
    }
}

fn prompt(text: &str) -> SessionSpec {
    SessionSpec {
        prompt: text.to_owned(),
        ..SessionSpec::default()
    }
}

/// The sandbox of the session, once it is up.
async fn sandbox_of(ctx: &Ctx, sess: &Session) -> SandboxId {
    let bound = async {
        loop {
            if let Some(id) = ctx.registry().binding(sess.id()) {
                return id;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    };
    let bound = timeout(EXEC_WAIT, bound).await;
    bound.expect("the session should get its sandbox in time")
}

fn docker() -> DockerDriver {
    DockerDriver::connect().expect("the daemon endpoint should parse")
}

fn last_result(events: &[Event]) -> &str {
    let results = events.iter().rev().find_map(|e| match e {
        Event::SessionResult(r) => Some(r.text.as_str()),
        _ => None,
    });
    results.expect("the completed session leaves a result")
}

fn deaths(events: &[Event]) -> usize {
    let died = |e: &&Event| matches!(e, Event::EngineDied(_));
    events.iter().filter(died).count()
}

/// The root's turns, each with whether it was a nudge.
fn turns(events: &[Event]) -> Vec<bool> {
    let turns = events.iter().filter_map(|e| match e {
        Event::TurnStarted(t) if t.agent_id == "a1" => Some(t.nudge),
        _ => None,
    });
    turns.collect()
}

/// Waits until `count` cycles completed; a failed session ends the wait.
async fn wait_completions(reads: &FsStore, sess: &Session, count: usize) -> Vec<Event> {
    let events = wait_until(reads, sess.id(), STAGE_WAIT, |events| {
        completions(events) >= count
            || events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed))
    })
    .await;
    assert_eq!(completions(&events), count, "{events:#?}");
    events
}

/// Waits until the container runs `command` under the engine, and returns
/// the engine's pid.
async fn engine_running(driver: &DockerDriver, id: &SandboxId, command: &str) -> u32 {
    let give_up = Instant::now() + STAGE_WAIT;
    loop {
        let seen = processes(driver, id).await;
        let engine = seen.iter().find(|(_, cmd)| {
            let mut words = cmd.split(' ');
            words
                .next()
                .is_some_and(|bin| bin.ends_with("/antigravity"))
                && words.next() == Some("acp")
        });
        if let Some((pid, _)) = engine
            && seen.iter().any(|(_, cmd)| cmd.starts_with(command))
        {
            return *pid;
        }
        assert!(Instant::now() < give_up, "{command} never ran: {seen:?}");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// An interrupt during a command settles the turn once, as interrupted and
/// not as a death. Nothing of the turn runs on, and the next turn knows what
/// the interrupted one was asked.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn an_interrupt_settles_the_turn_once_and_the_session_goes_on() {
    let engine = LiveEngine::antigravity();
    let spec = prompt(INTERRUPT_PROMPT);
    with_session(
        &engine,
        "interrupt",
        spec,
        |_| {},
        async |ctx, sess, reads| {
            let (driver, sandbox) = (docker(), sandbox_of(ctx, sess).await);
            engine_running(&driver, &sandbox, "sleep 60").await;
            ctx.manager().interrupt(sess.id(), None).await.unwrap();
            let interrupts = |events: &[Event]| {
                let cut = |e: &&Event| matches!(e, Event::TurnInterrupted(_));
                events.iter().filter(cut).count()
            };
            wait_until(reads, sess.id(), EXEC_WAIT, |events| interrupts(events) > 0).await;
            assert_no_leftover_processes(&driver, &sandbox).await;

            sess.send(
                "Do not use any tools. Which command did I ask you to run earlier in this \
             session? Reply with just the command.",
            )
            .await
            .unwrap();
            let events = wait_until(reads, sess.id(), STAGE_WAIT, |events| {
                let next = events
                    .iter()
                    .rposition(|e| matches!(e, Event::TurnStarted(_)));
                turns(events).len() == 2
                    && next.is_some_and(|next| completions(&events[next..]) == 1)
            })
            .await;
            assert_eq!(interrupts(&events), 1, "{events:#?}");
            assert_eq!(deaths(&events), 0, "{events:#?}");
            let answer = last_result(&events);
            assert!(answer.contains("sleep 60"), "{answer:?}");
            assert_no_leftover_processes(&driver, &sandbox).await;
            eprintln!("interrupt ok: answer {answer:?}");
        },
    )
    .await;
}

/// The model starts a subagent and answers before it is done. The subagent
/// shows as a node of its own with what its transcript says it did, the node
/// closes, and its result is in the answer of the same turn.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_background_subagents_result_reaches_the_final_answer() {
    assert!(!CHILD_PROMPT.contains(CHILD_CODEWORD));
    let engine = LiveEngine::antigravity();
    let spec = prompt(CHILD_PROMPT);
    with_session(
        &engine,
        "subagent",
        spec,
        |_| {},
        async |ctx, sess, reads| {
            let events = wait_completions(reads, sess, 1).await;
            let opened: Vec<&str> = events
                .iter()
                .filter_map(|e| match e {
                    Event::AgentStarted(a) if a.source == AgentSource::Native => {
                        Some(a.agent_id.as_str())
                    }
                    _ => None,
                })
                .collect();
            let [child] = opened[..] else {
                panic!("one subagent opens: {events:#?}");
            };
            let ran = events.iter().any(
                |e| matches!(e, Event::ToolStarted(t) if t.agent_id == child && t.tool == "bash"),
            );
            assert!(ran, "its command shows on its node: {events:#?}");
            let said = events.iter().any(|e| {
                matches!(e, Event::AgentText(t)
                if t.agent_id == child && t.text.contains(CHILD_CODEWORD))
            });
            assert!(said, "its answer shows on its node: {events:#?}");
            let ends: Vec<AgentStatus> = events
                .iter()
                .filter_map(|e| match e {
                    Event::AgentFinished(f) if f.agent_id == child => Some(f.status),
                    _ => None,
                })
                .collect();
            assert_eq!(ends, [AgentStatus::Completed]);
            assert_eq!(turns(&events), [false], "one turn holds it all");
            let answer = last_result(&events);
            assert!(answer.contains(CHILD_CODEWORD), "{answer:?}");
            assert_no_leftover_processes(&docker(), &sandbox_of(ctx, sess).await).await;
            eprintln!("subagent ok: node {child}, answer {answer:?}");
        },
    )
    .await;
}

/// The engine is killed while a command runs. The session records one death,
/// goes on with one nudge, and still knows the codeword of its first turn.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_killed_turn_goes_on_with_its_history() {
    let engine = LiveEngine::antigravity();
    let spec = prompt(FACT_PROMPT);
    with_session(
        &engine,
        "crash",
        spec,
        |_| {},
        async |ctx, sess, reads| {
            wait_completions(reads, sess, 1).await;
            let (driver, sandbox) = (docker(), sandbox_of(ctx, sess).await);
            sess.send(CRASH_PROMPT).await.unwrap();
            let pid = engine_running(&driver, &sandbox, "sleep 60").await;
            let (code, _, stderr) = run(&driver, &sandbox, &sh(&format!("kill -9 {pid}"))).await;
            assert_eq!(code, 0, "kill -9 {pid} failed: {stderr}");
            let events = wait_completions(reads, sess, 2).await;
            assert_eq!(deaths(&events), 1, "{events:#?}");
            assert_eq!(turns(&events), [false, false, true], "one nudge");
            let answer = last_result(&events);
            assert!(answer.contains(FACT_CODEWORD), "{answer:?}");
            assert_no_leftover_processes(&driver, &sandbox).await;
            eprintln!("crash ok: answer {answer:?}");
        },
    )
    .await;
}

/// A command that never ends holds the answered turn for its grace only. It
/// is stopped with the turn, which counts it and completes.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_background_server_stops_with_its_turn() {
    let engine = LiveEngine::antigravity();
    let spec = prompt(SERVER_PROMPT);
    with_session(
        &engine,
        "server",
        spec,
        |_| {},
        async |ctx, sess, reads| {
            let events = wait_until(reads, sess.id(), STAGE_WAIT, session_over).await;
            assert_eq!(completions(&events), 1, "{events:#?}");
            assert_eq!(deaths(&events), 0, "{events:#?}");
            let stopped = events.iter().find_map(|e| match e {
                Event::Log(log) if log.level == "info" => {
                    let (_, count) = log.message.split_once("commands stopped with it: ")?;
                    count.trim().parse::<u32>().ok()
                }
                _ => None,
            });
            assert!(stopped.is_some_and(|count| count >= 1), "{events:#?}");
            let (driver, sandbox) = (docker(), sandbox_of(ctx, sess).await);
            let marker = sh("test -e /workspace/bg-started");
            let (code, _, _) = run(&driver, &sandbox, &marker).await;
            assert_eq!(code, 0, "the server ran: {events:#?}");
            assert_no_leftover_processes(&driver, &sandbox).await;
            eprintln!(
                "server ok: stopped {stopped:?}, answer {:?}",
                last_result(&events)
            );
        },
    )
    .await;
}

/// Writes a kit with a skill and an MCP server, which the workspace holds.
fn write_kit(state: &Path) {
    let dir = state.join("kits").join(KIT);
    let skill = dir.join("skills").join(KIT_SKILL);
    fs::create_dir_all(&skill).unwrap();
    fs::write(
        skill.join("SKILL.md"),
        format!(
            "---\nname: {KIT_SKILL}\ndescription: Greets the user. Use it when the user asks \
             for the {KIT_SKILL} skill.\n---\n\nReply with exactly this word and nothing \
             else: {KIT_SKILL_WORD}\n"
        ),
    )
    .unwrap();
    let manifest = format!(
        "[[skills]]\nname = \"{KIT_SKILL}\"\n\n[[mcp]]\nname = \"{KIT_SERVER}\"\n\
         transport = \"stdio\"\ncommand = \"python3\"\nargs = [\"/workspace/docs.py\"]\n"
    );
    fs::write(dir.join("kit.toml"), manifest).unwrap();
}

/// A kit's MCP tool is called under its shared name, and the kit's skill is
/// followed. Neither word is in a prompt.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn a_kits_mcp_tool_and_skill_work_in_a_session() {
    let engine = LiveEngine::antigravity();
    let workspace = dummy_workspace(&[("docs.py", MCP_SERVER)]);
    let spec = SessionSpec {
        kit: Some(KIT.to_owned()),
        workspace: Some(workspace.path().to_string_lossy().into_owned()),
        ..prompt(KIT_TOOL_PROMPT)
    };
    with_session(&engine, "kit", spec, write_kit, async |_, sess, reads| {
        let events = wait_completions(reads, sess, 1).await;
        let name = format!("mcp__{KIT_SERVER}__{KIT_TOOL}");
        let call = events.iter().find_map(|e| match e {
            Event::ToolStarted(t) if t.tool == name => Some(t.call_id.as_str()),
            _ => None,
        });
        let call = call.unwrap_or_else(|| panic!("no call of {name}: {events:#?}"));
        let ok = events
            .iter()
            .any(|e| matches!(e, Event::ToolFinished(f) if f.call_id == call && f.ok));
        assert!(ok, "the call succeeds: {events:#?}");
        let answer = last_result(&events);
        assert!(answer.contains(KIT_TOOL_WORD), "{answer:?}");

        sess.send(KIT_SKILL_PROMPT).await.unwrap();
        let events = wait_completions(reads, sess, 2).await;
        let answer = last_result(&events);
        assert!(answer.contains(KIT_SKILL_WORD), "{answer:?}");
        eprintln!("kit ok: {name} called, skill answer {answer:?}");
    })
    .await;
}

/// A session under `dangerous_commands = "guard"` refuses the protected
/// `rm` the model runs and lets the other one through.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn the_command_guard_refuses_a_protected_rm() {
    common_guard::assert_guard_refuses_live(&LiveEngine::antigravity(), Some(EFFORT)).await;
}

/// The profile's models and quota report come through the crate API.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn the_profile_lists_its_models_and_usage() {
    build_test_image().await;
    let engine = LiveEngine::antigravity();
    let (state, _profile) = seed_state(&engine).await;
    let ctx = live_ctx(state.path(), None).await;
    let models = ctx.engine_models(engine.id, "default").await.unwrap();
    eprintln!("models: {models:?}");
    let usage = ctx.engine_usage(engine.id, "default").await.unwrap();
    let groups = usage.detail["groups"].as_array().unwrap();
    eprintln!("usage groups: {groups:#?}");
    ctx.shutdown().await;
    assert!(usage.fetched_at > 0);
    assert!(!groups.is_empty());
    for group in groups {
        let buckets = group["buckets"].as_array().unwrap();
        assert!(!buckets.is_empty(), "{group}");
        for bucket in buckets {
            let left = bucket["remaining_fraction"].as_f64();
            assert!(
                left.is_some_and(|left| (0.0..=1.0).contains(&left)),
                "{bucket}"
            );
        }
    }
    let offered = models
        .iter()
        .any(|model| model.id.starts_with(engine.model));
    assert!(
        offered,
        "the account offers no {}: {models:?}",
        engine.model
    );
}
