//! Live watched grok suite, ignored by default: the adapter's own
//! `grok agent stdio` exec runs real watched turns in a sandbox on the
//! locked composed agent argv, with the test pumping the drive the way
//! the turn task does - parser-queued frames to stdin, stream lines
//! back through the parser. Covered: the end-to-end handshake with a
//! `session/new._meta.rules` prologue the model echoes, tool events with the
//! lock-observer field, watched resumes demoting to the exec path, a
//! mid-turn steer over `_x.ai/interject`, an interrupt over
//! `session/cancel` that leaves the process alive and the session
//! resumable, a drive-created session resuming under exec `-r`, an
//! env-kind twin settling cost, and a native ask answered through the
//! question seam.
//!
//! Run explicitly (needs `XAI_API_KEY` and the sandbox image build
//! context):
//! `XAI_API_KEY=... \
//!  cargo test -p ctx --test grok_watched_live -- --ignored --test-threads 1`
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag,
//! create only containers labeled with their own random session id plus
//! a `ctx.test` marker, and remove them even when an assertion fails.
//! Credentials move as opaque bytes and are never read or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "test progress and observations go to the test log"
)]

use std::time::{Duration, Instant};

use ctx::engine::claude::is_uuid;
use ctx::engine::grok::GrokEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd, TurnOutcome, TurnParser, TurnSpec};
use ctx::sandbox::{ExecHandle, ExecStream, SandboxDriver};
use ctx::wire::Event;
use serde_json::{Value, json};

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/grok.rs"]
mod common_grok;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary reads only part of the scaffold's state"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_exec::run;
use common_grok::{
    MARKER_PROMPT, assert_config_inoculated, assert_marker_landed, assert_no_leftover,
    author_session_files, run_grok_turn, turn_spec, write_turn_files,
};
use common_live::{LiveEngine, LiveSession, RECALL_PROMPT, profile_env, with_live_session};

const RULES_CODEWORD: &str = "rules-echo-7";

const RULES_PROMPT: &str =
    "Do not use any tools. Reply with exactly the standing codeword from your rules.";

const STEER_CODEWORD: &str = "kite-string-8";

const STEER_SLEEP_PROMPT: &str = "Use your terminal tool to run exactly this single command: \
    sleep 30\nThen reply with one short line naming what you ran. If any later message names \
    a codeword, include that codeword verbatim in your final reply.";

const INTERRUPT_SLEEP_PROMPT: &str = "Use your terminal tool to run exactly this single \
    command: touch /workspace/started && sleep 60\nThen reply with exactly: done";

const ASK_CODEWORD: &str = "amber-signal-3";

const ASK_PROMPT: &str = "Before answering you must ask me one question. Use your \
    ask_user_question tool to ask which codeword to reply with. When the answer arrives, \
    reply with exactly that codeword and nothing else.";

const NO_TOOLS_OK: &str = "Do not use any tools. Reply with exactly: ok";

fn watched_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        watched: true,
        ..turn_spec(engine_session, prompt)
    }
}

/// One driven watched turn's observable record.
struct WatchedTurn {
    events: Vec<Event>,
    occupancy: Option<u64>,
    outcome: TurnOutcome,
    /// The drive's exit code after the settle closed its stdin.
    exit_code: i64,
    /// Whether the handshake bound the engine session before any typed
    /// stream event arrived.
    bound_pre_turn: bool,
    /// Elapsed milliseconds from exec spawn until the handshake bound
    /// the engine session.
    handshake_ms: Option<u128>,
}

/// The stream events that are not diagnostics.
fn typed_count(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| !matches!(e, Event::Log(_)))
        .count()
}

/// The warn-level log messages containing the needle.
fn warn_logs<'a>(events: &'a [Event], needle: &str) -> Vec<&'a str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) if l.level == "warn" && l.message.contains(needle) => {
                Some(l.message.as_str())
            }
            _ => None,
        })
        .collect()
}

/// Writes the parser's pending stdin frames to the drive,
/// line-terminated, as the turn task does.
async fn write_frames(handle: &mut dyn ExecHandle, parser: &mut dyn TurnParser) {
    for frame in parser.take_stdin() {
        let mut bytes = frame.into_bytes();
        bytes.push(b'\n');
        handle
            .write_stdin(&bytes)
            .await
            .expect("the drive's stdin should accept frames");
    }
}

/// Drives one watched turn through the adapter's agent exec: spawns it
/// with `initialize` on stdin, feeds every stream line
/// through the turn's parser, writes the frames the parser queues back
/// to stdin, and calls `act` after each fed line and on a quiet-stream
/// poll tick, so a test can steer, interrupt, or answer questions
/// mid-turn. Once the parser reports the turn over, closing stdin shuts
/// the drive down and the exit code reports.
async fn run_watched_turn(
    live: &LiveSession,
    engine: &GrokEngine,
    spec: &TurnSpec,
    extra_env: &[(String, String)],
    mut act: impl FnMut(&mut dyn TurnParser, &[Event]),
) -> WatchedTurn {
    assert!(
        spec.engine_session.is_none(),
        "a resume runs the exec path; drive it with run_grok_turn"
    );
    write_turn_files(live, engine, spec);
    let mut exec = engine.turn_command(spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        env.extend(extra_env.iter().cloned());
    }
    let started_at = Instant::now();
    let mut handle = live
        .driver
        .exec(&live.sandbox, &exec)
        .await
        .expect("the turn exec should start");
    let mut parser = engine.turn_parser(spec);
    let mut turn = WatchedTurn {
        events: Vec::new(),
        occupancy: None,
        outcome: TurnOutcome::default(),
        exit_code: -1,
        bound_pre_turn: false,
        handshake_ms: None,
    };
    let mut bound = false;
    let mut buffers: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let deadline = tokio::time::Instant::now() + Duration::from_mins(5);
    while !parser.turn_over() {
        write_frames(handle.as_mut(), parser.as_mut()).await;
        assert!(
            tokio::time::Instant::now() < deadline,
            "the watched turn should settle within five minutes; events: {:#?}",
            turn.events
        );
        let Ok(chunk) = tokio::time::timeout(Duration::from_millis(250), handle.next_chunk()).await
        else {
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
            let frame = String::from_utf8_lossy(&bytes[..end]).into_owned();
            let events = if stderr {
                parser.feed_stderr_line(&frame)
            } else {
                parser.feed_line(&frame)
            };
            if !bound && parser.engine_session().is_some() {
                bound = true;
                let elapsed_ms = started_at.elapsed().as_millis();
                turn.handshake_ms = Some(elapsed_ms);
                eprintln!("grok ACP handshake bound session in {elapsed_ms} ms");
                turn.bound_pre_turn = typed_count(&turn.events) == 0 && typed_count(&events) == 0;
            }
            turn.events.extend(events);
            act(parser.as_mut(), &turn.events);
            write_frames(handle.as_mut(), parser.as_mut()).await;
        }
    }
    write_frames(handle.as_mut(), parser.as_mut()).await;
    turn.occupancy = parser.occupancy();
    turn.outcome = parser.finish();
    turn.exit_code = tokio::time::timeout(Duration::from_mins(1), handle.wait())
        .await
        .expect("the drive should exit within a minute of its stdin closing")
        .expect("the exit code should report");
    turn
}

/// A hook for turns that need no mid-turn action.
fn no_act(_: &mut dyn TurnParser, _: &[Event]) {}

/// Asserts a resume demotes to the exec path: the prompt-file argv on
/// `-r` of the stored session with the spec's prologue on `--rules`,
/// never the agent subcommand.
fn assert_demoted(engine: &GrokEngine, spec: &TurnSpec, session: &str) {
    let exec = engine.turn_command(spec);
    let argv: &[String] = if let ExecSpec::Sandbox { argv, .. } = &exec {
        argv
    } else {
        &[]
    };
    let grok_argv = if argv.first().map(String::as_str) == Some("sh") {
        argv.get(6..).unwrap_or(&[])
    } else {
        argv
    };
    assert_eq!(
        grok_argv.get(1).map(String::as_str),
        Some("--prompt-file"),
        "the resume runs the exec path: {argv:?}"
    );
    let resumed = grok_argv
        .array_windows()
        .any(|[flag, value]| flag == "-r" && value == session);
    assert!(resumed, "the exec resumes the stored session: {argv:?}");
    let rules = grok_argv
        .array_windows()
        .find_map(|[flag, value]| (flag == "--rules").then_some(value.as_str()));
    assert_eq!(
        rules,
        spec.prologue.as_deref(),
        "the prologue rides --rules: {argv:?}"
    );
}

/// Every process command line in the session's container.
async fn cmdlines(live: &LiveSession) -> String {
    let spec = ExecSpec::Sandbox {
        argv: vec![
            "sh".to_owned(),
            "-c".to_owned(),
            r#"for f in /proc/[0-9]*/cmdline; do tr '\0' ' ' < "$f" 2>/dev/null; echo; done"#
                .to_owned(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let (code, stdout, stderr) = run(&live.driver, &live.sandbox, &spec).await;
    assert_eq!(code, 0, "process listing failed: {stderr}");
    stdout
}

/// Asserts a completed watched turn's settle shape: the result settled
/// the end, the drive exited 0 once stdin closed, and the engine
/// session is bound.
fn assert_settled(turn: &WatchedTurn, label: &str) -> String {
    assert_eq!(
        turn.outcome.end,
        Some(TurnEnd::Completed),
        "{label} settles from the result; events: {:#?}",
        turn.events
    );
    assert_eq!(turn.exit_code, 0, "{label}: closing stdin ends the drive");
    turn.outcome
        .engine_session
        .clone()
        .expect("the drive binds the engine session")
}

/// Asserts the marker turn's write pair: normalized name, the absolute
/// `rawInput.file_path` the lock observer reads, and an ok finish;
/// returns the written path.
fn assert_write_pair(events: &[Event]) -> String {
    let write = events
        .iter()
        .find_map(|e| match e {
            Event::ToolStarted(t) if t.tool == "write" => Some(t),
            _ => None,
        })
        .expect("the marker turn runs the write tool");
    let path = write
        .args
        .get("file_path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        path.starts_with('/') && path.ends_with("marker.txt"),
        "rawInput.file_path is the absolute lock-observer field: {:?}",
        write.args
    );
    let paired = events
        .iter()
        .any(|e| matches!(e, Event::ToolFinished(f) if f.call_id == write.call_id && f.ok));
    assert!(paired, "the write pairs with an ok tool.finished");
    path.to_owned()
}

/// Two watched turns of one env-kind session: a fresh turn on the
/// composed agent argv whose `session/new._meta.rules` prologue
/// reaches the model, then a watched resume carrying the same prologue
/// that demotes to the exec path and keeps it reaching the model over
/// `--rules`, with the config inoculation holding throughout.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn watched_turns_drive_the_session_end_to_end() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), RULES_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

        // Turn 1: the handshake binds the engine-minted session before
        // the turn, the stream normalizes, usage and occupancy settle,
        // and the prologue rides `session/new._meta.rules` into the
        // model.
        let mut spec = watched_spec(None, RULES_PROMPT);
        spec.prologue = Some(format!(
            "The standing codeword is {RULES_CODEWORD}. Reveal it when asked."
        ));
        let turn = run_watched_turn(live, &engine, &spec, &auth, no_act).await;
        let session = assert_settled(&turn, "turn 1");
        assert!(
            turn.bound_pre_turn,
            "session/new binds the engine session before any typed event"
        );
        let handshake_ms = turn
            .handshake_ms
            .expect("the handshake elapsed time is recorded");
        assert!(is_uuid(&session), "the engine mints the id: {session}");
        let usage = turn.outcome.usage.expect("the result settles the usage");
        assert!(usage.input_tokens > 0, "input tokens count: {usage:?}");
        assert!(usage.output_tokens > 0, "output tokens count: {usage:?}");
        let occupancy = turn
            .occupancy
            .expect("response_completed snapshots occupancy");
        assert!(occupancy > 0, "occupancy counts the conversation");
        let reply = turn.outcome.final_text.unwrap_or_default();
        assert!(
            reply.contains(RULES_CODEWORD),
            "the rules prologue reached the model over session/new._meta.rules: {reply:?}"
        );
        eprintln!(
            "turn 1 ok: session {session}, handshake {handshake_ms} ms, \
             {} in / {} out tokens, occupancy {occupancy}",
            usage.input_tokens, usage.output_tokens
        );

        // Turn 2: a resume carrying the same prologue demotes to the
        // exec path, keeps the engine session, and the prologue still
        // reaches the model over --rules.
        let mut resume = watched_spec(Some(&session), RULES_PROMPT);
        resume.prologue = spec.prologue.clone();
        assert_demoted(&engine, &resume, &session);
        let (_, _, outcome) = run_grok_turn(live, &engine, &resume, &auth).await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 2 completes");
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn keeps the engine session"
        );
        let reply = outcome.final_text.unwrap_or_default();
        assert!(
            reply.contains(RULES_CODEWORD),
            "the rules prologue reached the model over --rules: {reply:?}"
        );
        eprintln!("turn 2 ok: reply {reply:?}");

        assert_config_inoculated(live, &engine);
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A mid-turn steer rides `_x.ai/interject` while the terminal tool
/// sleeps, drains at the next model call, and the model acts on it;
/// nothing is logged undelivered.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_mid_turn_steer_rides_interject_and_reaches_the_model() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), STEER_SLEEP_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

        let steer = format!(
            "Context notice: include the codeword {STEER_CODEWORD} verbatim in your final reply."
        );
        let mut steered = false;
        let spec = watched_spec(None, STEER_SLEEP_PROMPT);
        let turn = run_watched_turn(live, &engine, &spec, &auth, |parser, events| {
            if !steered && events.iter().any(|e| matches!(e, Event::ToolStarted(_))) {
                assert!(parser.steer_text(&steer), "the steer gate is open mid-turn");
                steered = true;
            }
        })
        .await;
        assert!(steered, "the turn never opened a tool call to steer across");
        assert_settled(&turn, "the steered turn");
        let reply = turn.outcome.final_text.unwrap_or_default();
        assert!(
            reply.contains(STEER_CODEWORD),
            "the interjected text reached the running turn: {reply:?}"
        );
        assert_eq!(
            warn_logs(&turn.events, "undelivered"),
            Vec::<&str>::new(),
            "the steer drained at a model call instead of logging undelivered"
        );
        eprintln!("steer ok: reply {reply:?}");
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// `session/cancel` interrupts a sleeping tool turn: the turn settles
/// interrupted off the `MidTurnAbort` result, the drive exits 0 on stdin
/// close because the cancel left the process alive, the cancel reaps
/// the tool subtree, and the session resumes on the next turn, which
/// demotes to the exec path, with no kill anywhere.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn an_interrupt_settles_the_turn_and_the_session_resumes_without_kill() {
    let mut sid = String::new();
    with_live_session(
        &LiveEngine::grok_env(),
        INTERRUPT_SLEEP_PROMPT,
        async |live| {
            sid = live.sid.clone();
            let engine = GrokEngine::new();
            author_session_files(live, &engine);
            let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

            // The command's own touch in the host-mounted workspace proves
            // the cancel lands while the sleep runs.
            let started = live
                .state
                .path()
                .join("sessions")
                .join(&live.sid)
                .join("workspace/started");
            let mut interrupted = false;
            let spec = watched_spec(None, INTERRUPT_SLEEP_PROMPT);
            let turn = run_watched_turn(live, &engine, &spec, &auth, |parser, _| {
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
                "the MidTurnAbort result settles the turn interrupted; events: {:#?}",
                turn.events
            );
            assert_eq!(
                turn.exit_code, 0,
                "the cancel leaves the process alive; stdin close ends it clean"
            );
            let session = turn
                .outcome
                .engine_session
                .expect("the interrupted turn keeps its bound session");

            // The cancel reaps the tool subtree, where a kill would orphan
            // it to pid 1 still running.
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            loop {
                let processes = cmdlines(live).await;
                if !processes.contains("sleep 60") {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "the cancel should reap the tool subtree: {processes}"
                );
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            eprintln!("interrupt ok: session {session} settled interrupted, tool subtree reaped");

            // The engine session resumes on the next watched turn, which
            // runs the exec path.
            let spec = watched_spec(Some(&session), NO_TOOLS_OK);
            assert_demoted(&engine, &spec, &session);
            let (_, _, outcome) = run_grok_turn(live, &engine, &spec, &auth).await;
            assert_eq!(
                outcome.end,
                Some(TurnEnd::Completed),
                "the resumed turn completes"
            );
            assert_eq!(
                outcome.engine_session.as_deref(),
                Some(session.as_str()),
                "the resumed turn keeps the engine session"
            );
            eprintln!(
                "resume after interrupt ok: answer {:?}",
                outcome.final_text.unwrap_or_default()
            );
        },
    )
    .await;
    assert_no_leftover(&sid).await;
}

/// Exec and watched turns interoperate on one engine session within
/// one home: a drive tool turn carries the lock-observer field, and the
/// drive-created session resumes under exec `-r`, recall proving the
/// crossing.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn exec_and_watched_turns_interoperate_on_one_engine_session() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), MARKER_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

        let turn = run_watched_turn(
            live,
            &engine,
            &watched_spec(None, MARKER_PROMPT),
            &auth,
            no_act,
        )
        .await;
        let session = assert_settled(&turn, "the watched first turn");
        assert_marker_landed(live, &turn.events);
        let path = assert_write_pair(&turn.events);
        eprintln!("watched tool turn ok: write at {path}");

        // The drive-created session resumes under exec -r.
        let recall = format!("{RECALL_PROMPT} Do not use any tools.");
        let (_, _, outcome) =
            run_grok_turn(live, &engine, &turn_spec(Some(&session), &recall), &auth).await;
        assert_eq!(
            outcome.end,
            Some(TurnEnd::Completed),
            "the exec resume completes"
        );
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the exec resume keeps the engine session"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains("marker.txt"),
            "the exec resume recalls across the boundary: {answer}"
        );
        eprintln!("exec resume ok: answer {answer:?}");

        assert_config_inoculated(live, &engine);
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// The env-kind twin: a watched turn authenticates on the API key
/// alone and settles cost from `costUsdTicks`, with occupancy on the
/// wire.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn env_kind_watched_turn_settles_cost_from_ticks() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), NO_TOOLS_OK, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

        let turn = run_watched_turn(
            live,
            &engine,
            &watched_spec(None, NO_TOOLS_OK),
            &auth,
            no_act,
        )
        .await;
        let session = assert_settled(&turn, "the env-kind turn");
        let usage = turn.outcome.usage.expect("the result settles the usage");
        assert!(usage.input_tokens > 0, "input tokens count: {usage:?}");
        assert!(usage.output_tokens > 0, "output tokens count: {usage:?}");
        let cost = usage.cost_usd.expect("grok reports cost on the env kind");
        assert!(cost > 0.0, "a paid turn costs money: {usage:?}");
        assert!(
            turn.occupancy.unwrap_or(0) > 0,
            "response_completed snapshots occupancy"
        );
        eprintln!(
            "env twin ok: session {session}, {} in / {} out tokens, {cost} USD",
            usage.input_tokens, usage.output_tokens
        );
    })
    .await;
    assert_no_leftover(&sid).await;
}

/// A native `_x.ai/ask_user_question` routes through the question
/// seam: the parser surfaces the parked ask, the answer rides back on
/// the drive's own reply channel, and the model uses it. Provocation
/// depends on the model choosing its question tool; a run where it
/// answers without asking fails the asked assertion and wants a retry.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_native_ask_routes_the_answer_back_into_the_turn() {
    let mut sid = String::new();
    with_live_session(&LiveEngine::grok_env(), ASK_PROMPT, async |live| {
        sid = live.sid.clone();
        let engine = GrokEngine::new();
        author_session_files(live, &engine);
        let auth = profile_env(live.state.path(), &LiveEngine::grok_env());

        let mut asked: Option<String> = None;
        let spec = watched_spec(None, ASK_PROMPT);
        // Every surfaced question gets the codeword, so a model that
        // asks more than once never parks the turn.
        let turn = run_watched_turn(live, &engine, &spec, &auth, |parser, _| {
            for question in parser.take_questions() {
                let form = question
                    .questions
                    .first()
                    .expect("a native ask carries a question form");
                let key = form.id.clone();
                let mut answers = serde_json::Map::new();
                answers.insert(key.clone(), json!({"text": ASK_CODEWORD}));
                assert!(
                    parser.answer_question(&question.id, &Value::Object(answers)),
                    "the answer should reach the outstanding ask"
                );
                asked.get_or_insert(key);
            }
        })
        .await;
        let prompt = asked.expect("the model never used its question tool; retry the test");
        assert_settled(&turn, "the asking turn");
        let reply = turn.outcome.final_text.unwrap_or_default();
        assert!(
            reply.contains(ASK_CODEWORD),
            "the model uses the routed answer: {reply:?}"
        );
        eprintln!("ask ok: question {prompt:?}, reply {reply:?}");
    })
    .await;
    assert_no_leftover(&sid).await;
}
