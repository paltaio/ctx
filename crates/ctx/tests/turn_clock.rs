//! What ends a turn while its engine is silent: the parser's deadline, a
//! wait for background work, the limit on silence and the turn ceiling,
//! and what the turn's own transcript can change about them.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{AgentStatus, EngineDeathPolicy, Event, Policies, SessionState};
use futures_util::future::join_all;
use nix::sys::stat::Mode;
use nix::unistd::mkfifo;
use serde_json::{Value, json};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_FAILED, EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, rig_with,
    session_line, sleep_line, text_line, usage_line, wait_state, wait_text, wait_until,
};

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
