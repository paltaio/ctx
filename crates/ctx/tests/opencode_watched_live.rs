//! Live watched opencode suite, ignored by default: the adapter's own
//! `opencode acp` exec runs real watched turns in a sandbox, with the
//! test pumping the drive the way the turn task does - parser-queued
//! frames to stdin, stream lines and due deadlines back through the
//! parser. Covered: the end-to-end turn with a prologue the model
//! echoes, its start time and its memory; a mid-turn steer; an interrupt
//! that leaves the session resumable; a question answered through the
//! question seam; a background subagent whose result reaches the final
//! answer; background shells that end during the turn and past their
//! grace; one session resumed across both drives; and the engine
//! behaviors the settle rule relies on.
//!
//! Run explicitly (needs `OPENROUTER_API_KEY` and the sandbox image
//! build context):
//! `OPENROUTER_API_KEY=... \
//!  cargo test -p ctx --test opencode_watched_live -- --ignored --test-threads 1`
//! With `OPENROUTER_BASE_URL` set as well, opencode turns go to that URL.
//!
//! `--nocapture` also shows each turn's start time and peak memory.
//! The stdout of the watched ACP turns is copied into
//! `CTX_LIVE_CAPTURE_DIR` when set; the `opencode run` turn is not captured.
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag,
//! create only containers labeled with their own random session id plus
//! a `ctx.test` marker, and remove them even when an assertion fails.
//! The key value lands only in the profile's host-side env file and the
//! exec env; it is never printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "test progress and observations go to the test log"
)]

use std::cell::Cell;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Duration;

use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{
    Engine, ExecSpec, NativeEnd, NativeOp, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage,
};
use ctx::sandbox::{ExecHandle, ExecStream, SandboxDriver};
use ctx::wire::Event;
use serde_json::{Value, json};
use tokio::time::Instant;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary reads only part of the scaffold's state"
)]
mod common_live;
#[path = "common/opencode.rs"]
mod common_opencode;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_exec::run;
use common_live::{LiveEngine, LiveSession, profile_env, run_turn_env, with_live_session};
use common_opencode::{
    assert_no_leftover, assert_no_leftover_processes, author_session_files, container_processes,
    sh, turn_spec,
};

/// The longest a watched turn may take to start: from the exec until the
/// prompt is written.
const START_BUDGET: Duration = Duration::from_secs(5);

/// The sandbox's default memory limit, the bound on one turn.
const MEMORY_BUDGET_MIB: u64 = 2048;

const PROLOGUE_CODEWORD: &str = "prologue-echo-7";

const PROLOGUE_PROMPT: &str =
    "Do not use any tools. Reply with exactly the standing codeword from your instructions.";

const STEER_CODEWORD: &str = "kite-string-8";

const STEER_SLEEP_PROMPT: &str = "Use your shell tool to run exactly this single command: \
    sleep 30\nThen reply with one short line naming what you ran. If any later message names \
    a codeword, include that codeword verbatim in your final reply.";

const INTERRUPT_SLEEP_PROMPT: &str = "Use your shell tool to run exactly this single \
    command: touch /workspace/started && sleep 60\nThen reply with exactly: done";

const ASK_ANSWER: &str = "amber-signal-3";

const ASK_PROMPT: &str = "Before answering you must ask me one question. Use your question \
    tool to ask which word to reply with, offering the options red and blue. I may type a word \
    of my own instead. When the answer arrives, reply with exactly the word I answered and \
    nothing else.";

/// What the child's command prints. The prompt carries only its rot13,
/// so the word reaches the parent through the child's result alone.
const CHILD_CODEWORD: &str = "walnut-ferry-6";

const CHILD_PROMPT: &str = "Use your subagent tool exactly once, with agent general, to start \
    a subagent with this prompt: Use your shell tool to run exactly this single command: \
    sleep 5; echo jnyahg-sreel-6 | tr a-z n-za-m - then reply with exactly the word it \
    printed.\nDo not run that command yourself. After starting the subagent, reply with \
    exactly: waiting. When the subagent's result arrives, reply with exactly the word it \
    reported.";

const SHELL_AND_CHILD_PROMPT: &str = "Make these two tool calls, each exactly once, in one \
    step:\n1. your shell tool with background set to true, running exactly: \
    sleep 8; touch /workspace/shell-done\n2. your subagent tool with agent general and this \
    prompt: Use your shell tool to run exactly this single command: \
    sleep 20; touch /workspace/child-done - then reply with exactly: child finished\n\
    Then reply with exactly: waiting. Run nothing else. After each later notification, reply \
    with exactly: noted";

const ENDLESS_SHELL_PROMPT: &str = "Use your shell tool exactly once, with background set to \
    true, to run exactly this command: touch /workspace/bg-started; sleep 1000\nDo not wait \
    for it and do not stop it. Reply with exactly: ready";

const PROJECT_NAME: &str = "ember-lantern-42";

/// Asks for a project name: the content filter in front of the pin model
/// blocks a prompt to remember a codeword.
const PROJECT_PROMPT: &str = "The project in this session is named ember-lantern-42. Keep the \
    name in mind.\nDo not use any tools. Reply with exactly: noted";

const SUITE_PROMPT: &str = "The project's test suite is named basalt-finch-3. Keep that name \
    in mind too.\nDo not use any tools. Reply with exactly the project's name from earlier in \
    this session.";

const SUITE_NAME: &str = "basalt-finch-3";

const BOTH_NAMES_PROMPT: &str = "Do not use any tools. Reply with the project's name and the \
    test suite's name from earlier in this session, separated by one space.";

fn watched_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        watched: true,
        ..turn_spec(engine_session, prompt)
    }
}

/// The adapter's exec for the spec with the profile env on it.
fn exec_with_auth(spec: &TurnSpec, auth: &[(String, String)]) -> ExecSpec {
    let mut exec = OpencodeEngine::new().turn_command(spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        env.extend(auth.iter().cloned());
    }
    exec
}

/// The file one turn's stdout is copied to, when `CTX_LIVE_CAPTURE_DIR`
/// is set.
fn capture_file(name: &str) -> Option<File> {
    let dir = PathBuf::from(std::env::var_os("CTX_LIVE_CAPTURE_DIR")?);
    fs::create_dir_all(&dir).unwrap();
    Some(File::create(dir.join(format!("{name}.acp.jsonl"))).unwrap())
}

/// One driven watched turn's observable record.
struct WatchedTurn {
    events: Vec<Event>,
    native: Vec<NativeOp>,
    /// The drive's stdout records.
    raw: Vec<Value>,
    occupancy: Option<u64>,
    context_window: Option<u64>,
    outcome: TurnOutcome,
    /// The drive's exit code after the settle closed its stdin.
    exit_code: i64,
    /// From the exec until the prompt was written.
    start: Option<Duration>,
    /// Whether the parser reported a wait on background work.
    waited: bool,
}

impl WatchedTurn {
    /// Asserts the turn completed and its process exited 0 once stdin
    /// closed, and returns the engine session it bound.
    fn assert_completed(&self, label: &str) -> String {
        assert_eq!(
            self.outcome.end,
            Some(TurnEnd::Completed),
            "{label} completes; events: {:#?}",
            self.events
        );
        assert_eq!(self.exit_code, 0, "{label}: closing stdin ends the drive");
        self.outcome
            .engine_session
            .clone()
            .expect("the drive binds the engine session")
    }

    fn reply(&self) -> &str {
        self.outcome.final_text.as_deref().unwrap_or_default()
    }

    /// The answers of the turn plugin's hold query, in order: one before
    /// the prompt, the others while the turn settles.
    fn hold_replies(&self) -> Vec<Value> {
        self.raw.iter().filter_map(hold_reply).collect()
    }

    /// The commands still running that the plugin reported at the end.
    fn dropped(&self) -> u64 {
        let replies = self.hold_replies();
        assert!(
            replies.len() >= 2,
            "the plugin answers before the prompt and at the settle: {replies:?}"
        );
        replies.last().unwrap()["dropped"].as_u64().unwrap()
    }

    /// Whether the model started a shell with `background: true`.
    fn started_background_shell(&self) -> bool {
        self.events.iter().any(|e| {
            matches!(e, Event::ToolStarted(t)
                if t.tool == "bash" && t.args["background"] == json!(true))
        })
    }
}

/// The plugin's counts from a hold query's reply: a failed command whose
/// error message ends with a JSON object.
fn hold_reply(record: &Value) -> Option<Value> {
    let message = record["error"]["message"].as_str()?;
    let counts: Value = serde_json::from_str(&message[message.find('{')?..]).ok()?;
    counts.get("queued").is_some().then_some(counts)
}

/// Writes the parser's pending stdin frames to the drive,
/// line-terminated, and returns whether the turn's prompt was one.
async fn write_frames(
    handle: &mut dyn ExecHandle,
    parser: &mut dyn TurnParser,
    prompt: &str,
) -> bool {
    let mut prompted = false;
    for frame in parser.take_stdin() {
        let record: Value = serde_json::from_str(&frame).unwrap();
        prompted |= record["params"]["prompt"][0]["text"] == *prompt;
        let mut bytes = frame.into_bytes();
        bytes.push(b'\n');
        handle
            .write_stdin(&bytes)
            .await
            .expect("the drive's stdin should accept frames");
    }
    prompted
}

/// Drives one watched turn through the adapter's `acp` exec: feeds every
/// stream line and due deadline to the turn's parser, writes the frames
/// the parser queues, and calls `act` after each line and on a quiet
/// stream, so a test can steer, interrupt or answer mid-turn. Once the
/// parser reports the turn over, stdin closes and the exit code reports.
async fn drive(
    live: &LiveSession,
    spec: &TurnSpec,
    auth: &[(String, String)],
    name: &str,
    mut act: impl FnMut(&mut dyn TurnParser, &[Event]),
) -> WatchedTurn {
    let exec = exec_with_auth(spec, auth);
    let mut capture = capture_file(name);
    let spawned = Instant::now();
    let mut handle = live
        .driver
        .exec(&live.sandbox, &exec)
        .await
        .expect("the turn exec should start");
    let mut parser = OpencodeEngine::new().turn_parser(spec);
    let mut turn = WatchedTurn {
        events: Vec::new(),
        native: Vec::new(),
        raw: Vec::new(),
        occupancy: None,
        context_window: None,
        outcome: TurnOutcome::default(),
        exit_code: -1,
        start: None,
        waited: false,
    };
    let mut buffers: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let give_up = spawned + Duration::from_mins(5);
    while !parser.turn_over() {
        if write_frames(handle.as_mut(), parser.as_mut(), &spec.prompt).await {
            turn.start = Some(spawned.elapsed());
        }
        turn.native.extend(parser.take_native_ops());
        turn.waited |= parser.background_wait();
        let now = Instant::now();
        assert!(
            now < give_up,
            "the watched turn should settle within five minutes; events: {:#?}",
            turn.events
        );
        let due = parser.deadline();
        if due.is_some_and(|due| due <= now) {
            turn.events.extend(parser.on_deadline());
            continue;
        }
        let tick = now + Duration::from_millis(250);
        let until = due.map_or(tick, |due| due.min(tick));
        let Ok(chunk) = tokio::time::timeout_at(until, handle.next_chunk()).await else {
            // A quiet stream still polls the hook, so a test can act on
            // out-of-band signals like a tool's workspace touch file.
            act(parser.as_mut(), &turn.events);
            continue;
        };
        let chunk = chunk
            .expect("the exec stream should read")
            .expect("the stream should not end before the turn settles");
        let stderr = chunk.stream == ExecStream::Stderr;
        let buffer = &mut buffers[usize::from(stderr)];
        buffer.extend(chunk.bytes);
        while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
            let bytes: Vec<u8> = buffer.drain(..=end).collect();
            let text = String::from_utf8_lossy(&bytes[..end]).into_owned();
            if stderr {
                turn.events.extend(parser.feed_stderr_line(&text));
            } else {
                if let Some(file) = &mut capture {
                    file.write_all(&bytes).unwrap();
                }
                turn.raw.extend(serde_json::from_str(&text).ok());
                turn.events.extend(parser.feed_line(&text));
            }
            act(parser.as_mut(), &turn.events);
        }
    }
    write_frames(handle.as_mut(), parser.as_mut(), &spec.prompt).await;
    turn.native.extend(parser.take_native_ops());
    turn.occupancy = parser.occupancy();
    turn.context_window = parser.context_window();
    turn.outcome = parser.finish();
    turn.exit_code = tokio::time::timeout(Duration::from_mins(1), handle.wait())
        .await
        .expect("the drive should exit within a minute of its stdin closing")
        .expect("the exit code should report");
    turn
}

/// A hook for turns that need no mid-turn action.
fn no_act(_: &mut dyn TurnParser, _: &[Event]) {}

/// Samples the opencode processes in the container until `over` is set
/// and returns the largest sum of their `VmHWM` values in MiB. Pages the
/// processes share count once per process, so the sum is an upper bound.
async fn peak_rss_mib(live: &LiveSession, over: &Cell<bool>) -> u64 {
    let script = "cat /proc/[0-9]*/status 2>/dev/null | \
        awk '/^Name:/ { name = $2 } /^VmHWM:/ && name ~ /^opencode/ { sum += $2 } \
        END { print sum + 0 }'";
    let mut peak_kib = 0;
    while !over.get() {
        let (_, stdout, _) = run(&live.driver, &live.sandbox, &sh(script)).await;
        peak_kib = peak_kib.max(stdout.trim().parse::<u64>().unwrap_or(0));
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    peak_kib / 1024
}

/// Runs one watched turn while sampling its memory, checks both turn
/// budgets, and logs what was measured.
async fn run_watched_turn(
    live: &LiveSession,
    spec: &TurnSpec,
    auth: &[(String, String)],
    name: &str,
    act: impl FnMut(&mut dyn TurnParser, &[Event]),
) -> WatchedTurn {
    let over = Cell::new(false);
    let (turn, peak_mib) = tokio::join!(
        async {
            let turn = drive(live, spec, auth, name, act).await;
            over.set(true);
            turn
        },
        peak_rss_mib(live, &over),
    );
    let start = turn.start.expect("the drive writes the prompt");
    eprintln!(
        "{name}: ACP start {} ms, peak opencode memory {peak_mib} MiB",
        start.as_millis()
    );
    assert!(
        start < START_BUDGET,
        "{name}: the prompt was written after {start:?}"
    );
    assert!(peak_mib > 0, "{name}: no opencode process was sampled");
    assert!(
        peak_mib < MEMORY_BUDGET_MIB,
        "{name}: the turn's processes peaked at {peak_mib} MiB"
    );
    turn
}

/// The path of a file in the session's host-mounted workspace.
fn workspace_file(live: &LiveSession, name: &str) -> PathBuf {
    live.state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("workspace")
        .join(name)
}

/// A fresh watched turn carries its prologue to the model, normalizes the
/// stream and settles usage, cost, occupancy and the model's window. The
/// settle's busy probe finds the session idle and the plugin reports
/// nothing left.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_watched_turn_drives_the_session_end_to_end() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), PROLOGUE_PROMPT, async |live| {
        sid = live.sid.clone();
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let mut spec = watched_spec(None, PROLOGUE_PROMPT);
        spec.prologue = Some(format!(
            "The standing codeword is {PROLOGUE_CODEWORD}. Reveal it when asked."
        ));
        author_session_files(live, spec.prologue.as_deref());

        let turn = run_watched_turn(live, &spec, &auth, "end-to-end", no_act).await;
        let session = turn.assert_completed("the watched turn");
        assert!(
            turn.reply().contains(PROLOGUE_CODEWORD),
            "the prologue reached the model: {:?}",
            turn.reply()
        );
        let final_text = turn.events.iter().any(|e| {
            matches!(e, Event::AgentText(t)
                if t.r#final == Some(true) && t.text.contains(PROLOGUE_CODEWORD))
        });
        assert!(final_text, "the answer is on the stream: {:?}", turn.events);

        let usage = turn.outcome.usage.as_ref().expect("the turn reports usage");
        assert!(usage.input_tokens > 0, "input tokens count: {usage:?}");
        assert!(usage.output_tokens > 0, "output tokens count: {usage:?}");
        let cost = usage.cost_usd.expect("the turn reports its cost");
        assert!(cost > 0.0, "a paid turn costs money: {usage:?}");
        let occupancy = turn.occupancy.expect("the turn reports its occupancy");
        let window = turn.context_window.expect("the turn reports the window");
        assert!(
            occupancy > 0 && occupancy < window,
            "occupancy {occupancy} fits the window {window}"
        );

        let idle = turn
            .raw
            .iter()
            .any(|record| record["result"]["outcome"] == "promptRequired");
        assert!(idle, "the busy probe found the session idle");
        assert_eq!(
            turn.hold_replies().last(),
            Some(&json!({"queued": 0, "owed": 0, "dropped": 0}))
        );
        assert_eq!(turn.outcome.stopped_commands, None);
        assert_no_leftover_processes(&live.driver, &live.sandbox).await;
        eprintln!(
            "watched turn ok: session {session}, {} in / {} out tokens, {cost} USD, \
             occupancy {occupancy} of {window}",
            usage.input_tokens, usage.output_tokens
        );
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A steer sent while the shell sleeps is accepted by the running turn,
/// and the model acts on it in that turn's answer.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_mid_turn_steer_reaches_the_model_in_the_same_turn() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), STEER_SLEEP_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let steer = format!(
            "Context notice: include the codeword {STEER_CODEWORD} verbatim in your final reply."
        );
        let mut steered = false;
        let mut unconfirmed = Vec::new();
        let spec = watched_spec(None, STEER_SLEEP_PROMPT);
        let turn = run_watched_turn(live, &spec, &auth, "steer", |parser, events| {
            if !steered && events.iter().any(|e| matches!(e, Event::ToolStarted(_))) {
                assert!(parser.steer_text(&steer), "the steer gate is open mid-turn");
                steered = true;
            }
            unconfirmed = parser.unconfirmed_steers();
        })
        .await;
        assert!(steered, "the turn never opened a tool call to steer across");
        turn.assert_completed("the steered turn");
        assert_eq!(unconfirmed, Vec::<usize>::new(), "the engine took the text");
        assert!(
            turn.reply().contains(STEER_CODEWORD),
            "the steer reached the running turn: {:?}",
            turn.reply()
        );
        eprintln!("steer ok: reply {:?}", turn.reply());
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// An interrupt during a sleeping command settles the turn as
/// interrupted, the process exits 0 once stdin closes and takes the
/// command with it, and the session resumes on the same drive.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_interrupt_settles_the_turn_and_the_session_resumes() {
    let mut sid = String::new();
    with_live_session(
        &LiveEngine::opencode(),
        INTERRUPT_SLEEP_PROMPT,
        async |live| {
            sid = live.sid.clone();
            author_session_files(live, None);
            let auth = profile_env(live.state.path(), &LiveEngine::opencode());
            let started = workspace_file(live, "started");
            let mut interrupted = false;
            let spec = watched_spec(None, INTERRUPT_SLEEP_PROMPT);
            let turn = run_watched_turn(live, &spec, &auth, "interrupt", |parser, _| {
                if !interrupted && started.exists() {
                    assert!(parser.interrupt(), "the drive accepts the cancel");
                    interrupted = true;
                }
            })
            .await;
            assert!(interrupted, "the turn never started its command");
            assert_eq!(
                turn.outcome.end,
                Some(TurnEnd::Interrupted),
                "the cancel settles the turn; events: {:#?}",
                turn.events
            );
            let cancelled = turn
                .raw
                .iter()
                .any(|record| record["result"]["stopReason"] == "cancelled");
            assert!(cancelled, "the engine answers the prompt as cancelled");
            assert_eq!(turn.exit_code, 0, "closing stdin ends the drive");
            assert_no_leftover_processes(&live.driver, &live.sandbox).await;
            let session = turn
                .outcome
                .engine_session
                .expect("the interrupted turn keeps its session");

            let recall = "Do not use any tools. Which command did I ask you to run earlier in \
                this session? Reply with just the command.";
            let spec = watched_spec(Some(&session), recall);
            let turn = run_watched_turn(live, &spec, &auth, "interrupt-resume", no_act).await;
            assert_eq!(
                turn.assert_completed("the resumed turn"),
                session,
                "the resumed turn keeps the engine session"
            );
            assert!(
                turn.reply().contains("sleep 60"),
                "the resumed turn remembers the interrupted one: {:?}",
                turn.reply()
            );
            eprintln!("interrupt ok: session {session}, reply {:?}", turn.reply());
        },
    )
    .await;
    assert_no_leftover(&sid).await;
}

/// The engine's own question routes through the question seam: the parser
/// surfaces the form, the answer goes back on the drive, and the model
/// uses it. The model decides whether to ask; a run where it answers
/// without asking fails the asked assertion.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_native_question_routes_the_answer_back_into_the_turn() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), ASK_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let mut asked: Option<String> = None;
        let spec = watched_spec(None, ASK_PROMPT);
        // Every question gets the codeword, so a model that asks more
        // than once never parks the turn.
        let turn = run_watched_turn(live, &spec, &auth, "question", |parser, _| {
            for question in parser.take_questions() {
                let answers = question
                    .questions
                    .iter()
                    .map(|form| (form.id.clone(), json!({"text": ASK_ANSWER})))
                    .collect();
                assert!(
                    parser.answer_question(&question.id, &Value::Object(answers)),
                    "the answer should reach the open form"
                );
                asked.get_or_insert_with(|| question.questions[0].prompt.clone());
            }
        })
        .await;
        let prompt = asked.expect("the model never used its question tool");
        turn.assert_completed("the asking turn");
        assert!(
            turn.reply().contains(ASK_ANSWER),
            "the model uses the routed answer: {:?}",
            turn.reply()
        );
        eprintln!("question ok: {prompt:?}, reply {:?}", turn.reply());
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// The keys of the children that opened, and of those that completed, each
/// sorted: children run side by side and end in any order.
fn children(native: &[NativeOp]) -> (Vec<&str>, Vec<&str>) {
    let opened = native.iter().filter_map(|op| match op {
        NativeOp::Open { key, .. } => Some(key.as_str()),
        _ => None,
    });
    let completed = native.iter().filter_map(|op| match op {
        NativeOp::Close {
            key,
            end: NativeEnd::Completed { .. },
        } => Some(key.as_str()),
        _ => None,
    });
    let mut keys: (Vec<_>, Vec<_>) = (opened.collect(), completed.collect());
    keys.0.sort_unstable();
    keys.1.sort_unstable();
    keys
}

/// Subagents always run in the background, so the parent answers before
/// its child does. The turn waits, and the child's result is in the
/// parent's final answer.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_background_subagents_result_reaches_the_final_answer() {
    assert!(!CHILD_PROMPT.contains(CHILD_CODEWORD));
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), CHILD_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());
        let spec = watched_spec(None, CHILD_PROMPT);
        let turn = run_watched_turn(live, &spec, &auth, "child", no_act).await;
        turn.assert_completed("the parent's turn");
        let (opened, completed) = children(&turn.native);
        assert!(!opened.is_empty(), "the model started no subagent");
        assert_eq!(opened, completed, "every subagent completes in the turn");
        assert!(turn.waited, "the turn waits on the running subagent");
        assert!(
            turn.reply().contains(CHILD_CODEWORD),
            "the subagent's result is in the final answer: {:?}",
            turn.reply()
        );
        assert_eq!(turn.dropped(), 0, "the turn ends with nothing running");
        assert_no_leftover_processes(&live.driver, &live.sandbox).await;
        eprintln!("child ok: {opened:?}, reply {:?}", turn.reply());
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A `background: true` shell that outlasts its grace but ends while a
/// longer subagent still runs is not reported as stopped.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_background_shell_that_ends_before_the_child_is_not_counted_as_stopped() {
    let mut sid = String::new();
    with_live_session(
        &LiveEngine::opencode(),
        SHELL_AND_CHILD_PROMPT,
        async |live| {
            sid = live.sid.clone();
            author_session_files(live, None);
            let auth = profile_env(live.state.path(), &LiveEngine::opencode());
            let spec = watched_spec(None, SHELL_AND_CHILD_PROMPT);
            let turn = run_watched_turn(live, &spec, &auth, "shell-and-child", no_act).await;
            turn.assert_completed("the turn");
            assert!(
                turn.started_background_shell(),
                "the model started no background shell: {:#?}",
                turn.events
            );
            let (opened, completed) = children(&turn.native);
            assert!(!opened.is_empty(), "the model started no subagent");
            assert_eq!(opened, completed, "every subagent completes in the turn");
            for name in ["shell-done", "child-done"] {
                assert!(
                    workspace_file(live, name).exists(),
                    "the command behind {name} ran to its end"
                );
            }
            assert_eq!(turn.dropped(), 0, "both ended inside the turn");
            assert_eq!(turn.outcome.stopped_commands, None);
            assert_no_leftover_processes(&live.driver, &live.sandbox).await;
            eprintln!("shell and child ok: reply {:?}", turn.reply());
        },
    )
    .await;
    assert_no_leftover(&sid).await;
}

/// A `background: true` shell that never ends holds the turn for its
/// grace only. The turn completes with its answer, reports one stopped
/// command, and nothing of it runs on.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_endless_background_shell_is_stopped_after_its_grace() {
    let mut sid = String::new();
    with_live_session(
        &LiveEngine::opencode(),
        ENDLESS_SHELL_PROMPT,
        async |live| {
            sid = live.sid.clone();
            author_session_files(live, None);
            let auth = profile_env(live.state.path(), &LiveEngine::opencode());
            let spec = watched_spec(None, ENDLESS_SHELL_PROMPT);
            let turn = run_watched_turn(live, &spec, &auth, "endless-shell", no_act).await;
            turn.assert_completed("the turn");
            assert!(
                turn.started_background_shell(),
                "the model started no background shell: {:#?}",
                turn.events
            );
            assert!(
                workspace_file(live, "bg-started").exists(),
                "the background command started"
            );
            assert_eq!(turn.dropped(), 1, "the plugin stopped waiting for it");
            assert_eq!(turn.outcome.stopped_commands, Some(1));
            assert!(!turn.reply().is_empty(), "the turn keeps its answer");
            assert_no_leftover_processes(&live.driver, &live.sandbox).await;
            eprintln!("endless shell ok: reply {:?}", turn.reply());
        },
    )
    .await;
    assert_no_leftover(&sid).await;
}

/// The turn's own cost and the session's running total after it.
fn costs(outcome: &TurnOutcome) -> (f64, TurnUsage) {
    let cost = outcome.usage.as_ref().and_then(|usage| usage.cost_usd);
    let totals = outcome.reported_totals.clone();
    (
        cost.expect("the turn reports its cost"),
        totals.expect("the turn reports the session's running total"),
    )
}

/// One session moves from `acp` to `run` and back. Each turn remembers the
/// ones before it on either drive, and reports its own cost as the step
/// between two running totals.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_session_resumes_across_both_drives_with_its_history_and_cost() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::opencode(), PROJECT_PROMPT, async |live| {
        sid = live.sid.clone();
        author_session_files(live, None);
        let auth = profile_env(live.state.path(), &LiveEngine::opencode());

        let spec = watched_spec(None, PROJECT_PROMPT);
        let first = run_watched_turn(live, &spec, &auth, "drives-1", no_act).await;
        let session = first.assert_completed("the first watched turn");
        let (_, first_totals) = costs(&first.outcome);

        let mut spec = turn_spec(Some(&session), SUITE_PROMPT);
        spec.usage_baseline = Some(first_totals.clone());
        let engine = OpencodeEngine::new();
        let (_, second) = run_turn_env(&live.driver, &live.sandbox, &engine, &spec, &auth).await;
        assert_eq!(second.end, Some(TurnEnd::Completed), "the run turn ends");
        assert_eq!(second.engine_session.as_deref(), Some(session.as_str()));
        let reply = second.final_text.clone().unwrap_or_default();
        assert!(
            reply.contains(PROJECT_NAME),
            "the run turn remembers the watched one: {reply:?}"
        );
        let (second_cost, second_totals) = costs(&second);

        let mut spec = watched_spec(Some(&session), BOTH_NAMES_PROMPT);
        spec.usage_baseline = Some(second_totals.clone());
        let third = run_watched_turn(live, &spec, &auth, "drives-3", no_act).await;
        assert_eq!(third.assert_completed("the second watched turn"), session);
        for name in [PROJECT_NAME, SUITE_NAME] {
            assert!(
                third.reply().contains(name),
                "the watched turn remembers {name}: {:?}",
                third.reply()
            );
        }
        let (third_cost, third_totals) = costs(&third.outcome);

        let totals = [&first_totals, &second_totals, &third_totals]
            .map(|usage| usage.cost_usd.expect("a running total is a cost"));
        eprintln!(
            "both drives ok: run cost {second_cost}, watched cost {third_cost}, totals {totals:?}"
        );
        assert!(second_cost > 0.0 && third_cost > 0.0);
        assert!((totals[1] - totals[0] - second_cost).abs() < 1e-9);
        assert!((totals[2] - totals[1] - third_cost).abs() < 1e-9);
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A bare JSON-RPC client on the adapter's `acp` exec, for requests the
/// parser sends only when a race goes a certain way.
struct AcpWire {
    handle: Box<dyn ExecHandle>,
    buffer: Vec<u8>,
    seen: Vec<Value>,
    capture: Option<File>,
    next_id: u64,
}

impl AcpWire {
    /// Starts the exec, whose own stdin carries `initialize` as id 1.
    async fn start(live: &LiveSession, spec: &TurnSpec, auth: &[(String, String)]) -> Self {
        let exec = exec_with_auth(spec, auth);
        let handle = live
            .driver
            .exec(&live.sandbox, &exec)
            .await
            .expect("the exec should start");
        let mut wire = Self {
            handle,
            buffer: Vec::new(),
            seen: Vec::new(),
            capture: capture_file("settle-requests"),
            next_id: 2,
        };
        wire.reply(1).await;
        wire
    }

    async fn write(&mut self, record: &Value) {
        self.handle
            .write_stdin(format!("{record}\n").as_bytes())
            .await
            .expect("the drive's stdin should accept frames");
    }

    async fn send(&mut self, method: &str, params: &Value) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.write(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await;
        id
    }

    /// Reads records until one matches; earlier ones count too.
    async fn until(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        let give_up = Instant::now() + Duration::from_mins(1);
        let mut next = 0;
        loop {
            if let Some(found) = self.seen[next..].iter().find(|record| matches(record)) {
                return found.clone();
            }
            next = self.seen.len();
            let chunk = tokio::time::timeout_at(give_up, self.handle.next_chunk())
                .await
                .unwrap_or_else(|_| timed_out(what, &self.seen))
                .expect("the exec stream should read")
                .expect("the stream should stay open");
            if chunk.stream == ExecStream::Stderr {
                continue;
            }
            self.buffer.extend(chunk.bytes);
            while let Some(end) = self.buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = self.buffer.drain(..=end).collect();
                if let Some(file) = &mut self.capture {
                    file.write_all(&line).unwrap();
                }
                self.seen.extend(serde_json::from_slice(&line).ok());
            }
        }
    }

    async fn reply(&mut self, id: u64) -> Value {
        self.until(&format!("the reply to request {id}"), |record| {
            record["id"] == id && record.get("method").is_none()
        })
        .await
    }

    async fn call(&mut self, method: &str, params: &Value) -> Value {
        let id = self.send(method, params).await;
        self.reply(id).await
    }

    /// The busy probe: a steer the engine refuses before it queues
    /// anything while a turn runs, and declines while none does.
    async fn busy(&mut self, session: &str) -> bool {
        let image = json!({"type": "image", "mimeType": "image/png", "data": ""});
        let reply = self
            .call(
                "_session/steering",
                &json!({"sessionId": session, "prompt": [image]}),
            )
            .await;
        if reply["result"]["outcome"] == "promptRequired" {
            return false;
        }
        assert_eq!(reply["error"]["code"], -32602, "{reply}");
        true
    }

    /// The input the plugin reports as queued and not delivered.
    async fn queued(&mut self, session: &str) -> u64 {
        let query = json!([{"type": "text", "text": "/ctx-turn-hold"}]);
        let reply = self
            .call(
                "session/prompt",
                &json!({"sessionId": session, "prompt": query}),
            )
            .await;
        hold_reply(&reply).expect("the plugin answers the query")["queued"]
            .as_u64()
            .unwrap()
    }
}

/// Fails a wait that ran out, naming what never came.
#[expect(clippy::panic, reason = "a wait that ran out fails the test")]
fn timed_out<T>(what: &str, seen: &[Value]) -> T {
    panic!("timed out waiting for {what}; seen: {seen:#?}")
}

/// The settle rule relies on engine behavior no document promises: a busy
/// probe that is refused while a turn runs and declined while none does,
/// a steer that stays queued when its turn ends first, and an empty prompt
/// that delivers it. A cancel right after the steer makes that race
/// certain.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn the_engine_keeps_the_behaviors_the_settle_rule_relies_on() {
    let mut sid = String::new();
    with_live_session(
        &LiveEngine::opencode(),
        INTERRUPT_SLEEP_PROMPT,
        async |live| {
            sid = live.sid.clone();
            author_session_files(live, None);
            let auth = profile_env(live.state.path(), &LiveEngine::opencode());
            let spec = watched_spec(None, INTERRUPT_SLEEP_PROMPT);
            let mut wire = AcpWire::start(live, &spec, &auth).await;

            let new = wire
                .call(
                    "session/new",
                    &json!({"cwd": "/workspace", "mcpServers": []}),
                )
                .await;
            let session = new["result"]["sessionId"]
                .as_str()
                .expect("session/new names the session")
                .to_owned();
            let model = json!({"sessionId": session, "configId": "model", "value": spec.model});
            let set = wire.call("session/set_config_option", &model).await;
            assert!(set.get("error").is_none(), "{set}");
            assert!(!wire.busy(&session).await, "a new session is idle");

            let prompt = json!([{"type": "text", "text": spec.prompt}]);
            let prompt = json!({"sessionId": session, "prompt": prompt});
            let running = wire.send("session/prompt", &prompt).await;
            let started = workspace_file(live, "started");
            let give_up = Instant::now() + Duration::from_mins(1);
            while !started.exists() {
                assert!(Instant::now() < give_up, "the command never started");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            assert!(wire.busy(&session).await, "a running turn is busy");

            let steer = format!(
                "The command is no longer needed. Reply with exactly this instead: \
                 {STEER_CODEWORD}"
            );
            let steer = json!([{"type": "text", "text": steer}]);
            let steer = json!({"sessionId": session, "prompt": steer});
            let steered = wire.call("_session/steering", &steer).await;
            assert_eq!(steered["result"]["outcome"], "injected", "{steered}");
            let cancel = json!({"sessionId": session});
            wire.write(&json!({"jsonrpc": "2.0", "method": "session/cancel", "params": cancel}))
                .await;
            let ended = wire.reply(running).await;
            assert_eq!(ended["result"]["stopReason"], "cancelled", "{ended}");
            let give_up = Instant::now() + Duration::from_mins(1);
            while wire.busy(&session).await {
                assert!(
                    Instant::now() < give_up,
                    "the cancelled turn never went idle"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            assert_eq!(wire.queued(&session).await, 1, "the steer stays queued");

            let before = wire.seen.len();
            let empty = json!({"sessionId": session, "prompt": []});
            let flushed = wire.call("session/prompt", &empty).await;
            assert_eq!(flushed["result"]["stopReason"], "end_turn", "{flushed}");
            let text: String = wire.seen[before..]
                .iter()
                .map(|record| &record["params"]["update"])
                .filter(|update| update["sessionUpdate"] == "agent_message_chunk")
                .filter_map(|update| update["content"]["text"].as_str())
                .collect();
            assert!(
                text.contains(STEER_CODEWORD),
                "the empty prompt delivers the queued steer: {text:?}"
            );
            assert_eq!(wire.queued(&session).await, 0, "nothing is left queued");

            let code = tokio::time::timeout(Duration::from_mins(1), wire.handle.wait())
                .await
                .expect("the drive should exit within a minute of its stdin closing")
                .expect("the exit code should report");
            assert_eq!(code, 0, "closing stdin ends the drive");
            let left = container_processes(&live.driver, &live.sandbox).await;
            eprintln!("settle requests ok: reply {text:?}, processes after {left:?}");
            assert_no_leftover_processes(&live.driver, &live.sandbox).await;
        },
    )
    .await;
    assert_no_leftover(&sid).await;
}
