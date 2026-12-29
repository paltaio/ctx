//! An engine's cap on one input holds for every text that can reach it,
//! in the unit the engine counts. A caller's text above it is refused and
//! leaves nothing behind, a carry gives way to the send, a batch is split,
//! and text the harness injects is cut with a note while its log row stays
//! whole. Prompts are read from the turns the engine was given.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, ExecSpec, InputCap, SteerAdvert, SteerClass, TurnSpec};
use ctx::harness::HarnessConfig;
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, PendingKind, ProcessRunner, SessionError, SessionManager, SpawnSpec,
};
use ctx::store::Store;
use ctx::wire::{
    AgentDefinition, ApprovalMode, ApprovalPolicy, ApprovalTimeout, ContextBudget,
    ContextBudgetPolicy, ContextStep, Delivery, EngineDeathPolicy, ErrorCode, Event, Policies,
    RateLimitAction, RateLimitPolicy, SessionCreate, SessionState,
};
use serde_json::{Value, json};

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
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;

use common_antigravity as agy;
use common_events::completions;
use common_fake::{
    EXIT_FAILED, EXIT_OK, Rig, ScriptEngine, bin_dir, create_spec, final_line, gate_line,
    held_turn, holding_two_engine_rig, input_seq, interrupts, lines, long_turn, occupancy_line,
    rate_limit_line, rig_with, root_turns, seq_log, session_line, spawn_spec, text_line,
    two_engine_rig, two_engine_spec, unix_now, wait_root_row, wait_state, wait_text, wait_until,
};
use common_helper::{call, request};

const LIMIT: u64 = 4096;
const CAPS: [InputCap; 2] = [InputCap::Bytes(LIMIT), InputCap::Chars(LIMIT)];
const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const REPLAY_END: &str = "=== end inherited context ===\n\n";
const UNDELIVERED: &str = r#"{"input_undelivered":true}"#;
const INJECTED: SteerAdvert = SteerAdvert {
    main: Some(SteerClass::Injected),
    native: None,
};

/// A text of `size` units that opens with `mark` and goes on in two-byte
/// characters.
fn sized(cap: InputCap, mark: &str, size: u64) -> String {
    let rest = usize::try_from(size).unwrap() - mark.len();
    match cap {
        InputCap::Chars(_) => format!("{mark}{}", "\u{e9}".repeat(rest)),
        InputCap::Bytes(_) => {
            format!(
                "{mark}{}{}",
                "x".repeat(rest % 2),
                "\u{e9}".repeat(rest / 2)
            )
        }
    }
}

fn done(session: &str) -> String {
    lines(&[&session_line(session), EXIT_OK])
}

/// A turn that says `up` and then waits for the gate `go`.
fn gated(session: &str) -> String {
    lines(&[
        session_line(session),
        text_line("up"),
        gate_line("go"),
        EXIT_OK.to_owned(),
    ])
}

fn fake(id: &str, scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::configured(id, &[], scripts)
}

fn single(engine: Arc<ScriptEngine>) -> Rig {
    rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
}

fn pair(alpha: &Arc<ScriptEngine>, beta: &Arc<ScriptEngine>) -> Rig {
    two_engine_rig(
        alpha,
        beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

fn prompts(engine: &ScriptEngine) -> Vec<String> {
    engine.specs().into_iter().map(|spec| spec.prompt).collect()
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(tokio::time::Instant::now() < deadline, "never: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A send to the root, or to `agent`, bound to `engine` when it names one.
async fn send(
    rig: &Rig,
    sid: &str,
    agent: Option<&str>,
    text: &str,
    engine: Option<&str>,
) -> Result<bool, SessionError> {
    let model = engine.map(|_| "fake-1");
    rig.manager
        .send(sid, agent, text, model, None, engine, true, false)
        .await
}

/// Everything a refused text must leave alone: the log and the stored row
/// of the session.
async fn trace(rig: &Rig, sid: &str) -> (u64, Value) {
    rig.manager.session_state(sid).await.unwrap();
    let meta = rig.store.read_meta(sid).unwrap();
    (
        rig.store.last_seq(sid).unwrap(),
        serde_json::to_value(meta).unwrap(),
    )
}

fn names(message: &str, cap: InputCap, size: u64) {
    for part in [size.to_string(), LIMIT.to_string(), cap.unit().to_owned()] {
        assert!(message.contains(&part), "{part} is missing from {message}");
    }
}

fn refused<T: std::fmt::Debug>(result: Result<T, SessionError>, cap: InputCap) {
    let error = result.unwrap_err();
    assert_eq!(error.wire_code(), ErrorCode::Invalid, "{error}");
    names(&error.to_string(), cap, LIMIT + 1);
}

/// Checks that `prompt` is as much of `whole` as the cap leaves room for,
/// then the note with its size and its log row. Returns the command in the
/// note.
fn assert_cut(cap: InputCap, prompt: &str, whole: &str, seq: u64) -> String {
    assert_cut_to(cap, LIMIT, prompt, whole, seq)
}

/// Does what [`assert_cut`] does for an input that had `limit` units.
fn assert_cut_to(cap: InputCap, limit: u64, prompt: &str, whole: &str, seq: u64) -> String {
    let command = format!(
        "ctx history --after {} --through {seq} --max-bytes 262144",
        seq - 1
    );
    let note = format!(
        "\n[ctx] The text above was cut; it has {} {}. Show more of it with: {command}",
        cap.measure(whole),
        cap.unit()
    );
    let Some(head) = prompt.strip_suffix(&note) else {
        let end: String = prompt.chars().rev().take(200).collect();
        let end: String = end.chars().rev().collect();
        unreachable!("{} units, ending {end:?}", cap.measure(prompt));
    };
    assert!(whole.starts_with(head));
    let size = cap.measure(prompt);
    assert!((limit - 1..=limit).contains(&size), "{size}");
    command
}

fn worker(engine: Option<&str>, extra: &str) -> BTreeMap<String, AgentDefinition> {
    let definition = AgentDefinition {
        engine: engine.map(str::to_owned),
        model: Some("fake-1".to_owned()),
        effort: None,
        max_turns: None,
        system_prompt_extra: Some(extra.to_owned()),
        tools: None,
    };
    BTreeMap::from([("worker".to_owned(), definition)])
}

fn worker_spawn(engine: Option<&str>, prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: engine.map(str::to_owned),
        agent: Some("worker".to_owned()),
        ..spawn_spec(prompt)
    }
}

#[tokio::test]
async fn input_cap_never_cuts_the_send_text() {
    for cap in CAPS {
        let extra = sized(cap, "extra", 600);
        let free = LIMIT - 602;
        for (size, carried) in [(10, true), (2000, true), (free - 100, false), (free, false)] {
            // The first prompt to beta never arrives, so it is sent twice.
            let alpha = fake("alpha", &[long_turn(), done("alpha-1")]);
            let beta = fake(
                "beta",
                &[lines(&[UNDELIVERED, EXIT_FAILED]), done("beta-1")],
            )
            .with_input_cap(cap)
            .with_extra_in_prompt();
            let rig = pair(&alpha, &beta);
            let mut spec = two_engine_spec("orchestrate", "beta");
            spec.agents = Some(worker(Some("alpha"), &extra));
            let sid = rig.manager.create_session(spec).await.unwrap();
            until("the root turn", || alpha.specs().len() == 1).await;
            let history = worker_spawn(None, &sized(cap, "history", 6000));
            rig.manager.spawn_agent(&sid, "a1", history).await.unwrap();
            wait_until(&rig.store, &sid, |events| {
                events.iter().any(|e| matches!(e, Event::AgentFinished(_)))
            })
            .await;

            let text = sized(cap, "send", size);
            send(&rig, &sid, Some("a2"), &text, Some("beta"))
                .await
                .unwrap();
            until("the retry", || beta.specs().len() == 2).await;
            for prompt in prompts(&beta) {
                let whole = format!("{extra}\n\n{prompt}");
                assert!(cap.holds(&whole), "{} at {size}", cap.measure(&whole));
                if carried {
                    assert!(prompt.starts_with(REPLAY_BEGIN));
                    assert!(prompt.ends_with(&format!("\n\n{text}")));
                } else {
                    assert_eq!(prompt, text);
                }
            }
            let skips = seq_log(&rig.store, &sid)
                .iter()
                .filter(
                    |(_, e)| matches!(e, Event::Log(log) if log.message.contains("carry skipped")),
                )
                .count();
            assert_eq!(skips, if carried { 0 } else { 2 }, "{cap:?} at {size}");
        }
    }
    antigravity_never_cuts_the_send_text().await;
    antigravity_cuts_a_long_child_answer_itself().await;
}

/// The most text the antigravity CLI takes without a silent cut, once it
/// has wrapped it in 413 bytes of its own.
const ANTIGRAVITY_TEXT_MAX: usize = 192_000 - 413;

/// The frames with that method in what the engine read on stdin.
fn requests(record: &Path, method: &str) -> Vec<Value> {
    std::fs::read_to_string(record)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|frame| frame["method"] == method)
        .collect()
}

fn prompt_text(frame: &Value) -> &str {
    frame["params"]["prompt"][0]["text"].as_str().unwrap()
}

/// A carry, a definition's extra and a send of up to the whole cap: what
/// reaches the CLI's stdin fits its message and ends with the send text.
async fn antigravity_never_cuts_the_send_text() {
    let cap = AntigravityEngine::new().input_cap().unwrap();
    assert_eq!(cap, InputCap::Bytes(188_000));
    let extra = sized(cap, "extra", 600);
    for (size, carried) in [(20, true), (100_000, true), (188_000, false)] {
        let dir = tempfile::tempdir().unwrap();
        let record = dir.path().join("stdin");
        let recorded = |script: String| format!("#record {}\n{script}", record.display());
        // The first try dies before its prompt, so the text goes twice.
        let refused = lines(&[agy::initialized(), agy::error(2, -32603, "not now")]);
        let alpha = fake("alpha", &[long_turn(), done("alpha-1")]);
        let beta = ScriptEngine::antigravity_acp(&[refused, recorded(agy::done("taken"))])
            .named("beta")
            .with_input_cap(cap);
        let rig = pair(&alpha, &beta);
        let mut spec = two_engine_spec("orchestrate", "beta");
        spec.agents = Some(worker(Some("alpha"), &extra));
        let sid = rig.manager.create_session(spec).await.unwrap();
        until("the root turn", || alpha.specs().len() == 1).await;
        let history = worker_spawn(None, &sized(cap, "history", 6000));
        rig.manager.spawn_agent(&sid, "a1", history).await.unwrap();
        let finished = |count: usize| {
            move |events: &[Event]| {
                let done = events
                    .iter()
                    .filter(|e| matches!(e, Event::AgentFinished(_)));
                done.count() == count
            }
        };
        wait_until(&rig.store, &sid, finished(1)).await;

        let over = sized(cap, "over", 188_001);
        let refused = send(&rig, &sid, Some("a2"), &over, Some("beta")).await;
        let refused = refused.unwrap_err();
        assert_eq!(refused.wire_code(), ErrorCode::Invalid, "{refused}");
        assert!(refused.to_string().contains("at most 188000"), "{refused}");

        let text = sized(cap, "/usage and /goal ", size);
        send(&rig, &sid, Some("a2"), &text, Some("beta"))
            .await
            .unwrap();
        wait_until(&rig.store, &sid, finished(2)).await;
        let prompts = prompts(&beta);
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[0], prompts[1]);
        assert_eq!(prompts[0].starts_with(REPLAY_BEGIN), carried, "at {size}");

        let frames = requests(&record, "session/prompt");
        assert_eq!(frames.len(), 1);
        let sent = prompt_text(&frames[0]);
        assert!(
            sent.len() <= ANTIGRAVITY_TEXT_MAX,
            "{} at {size}",
            sent.len()
        );
        assert!(!sent.contains(" /goal") && !sent.starts_with('/'));
        assert!(sent.replace('\u{200b}', "").ends_with(&text), "at {size}");
        let opened = requests(&record, "session/resume");
        let append = &opened[0]["params"]["_meta"]["antigravity"]["systemPrompt"]["append"];
        assert!(append.as_str().unwrap().ends_with(&extra), "at {size}");
    }
}

/// A child's answer above the cap reaches its parent cut by ctx, with the
/// call that shows the rest.
async fn antigravity_cuts_a_long_child_answer_itself() {
    let cap = AntigravityEngine::new().input_cap().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (long, record) = (dir.path().join("long"), dir.path().join("stdin"));
    let answer = sized(cap, "child", 250_001);
    std::fs::write(&long, agy::text(1, &answer) + "\n").unwrap();
    let mut root = agy::handshake();
    root.extend(agy::answer(1, "up"));
    root.extend([gate_line("go"), agy::ended("end_turn"), "#drain".to_owned()]);
    let mut child = agy::handshake();
    child.extend([
        format!("#replay {}", long.display()),
        agy::count(600, 400, 50),
        agy::ended("end_turn"),
        "#drain".to_owned(),
    ]);
    let told = format!(
        "#record {}\n{}",
        record.display(),
        agy::resumed_done("read")
    );
    let engine = ScriptEngine::antigravity_acp(&[lines(&root), lines(&child), told]);
    let rig = single(engine.with_input_cap(cap));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "up").await;
    let help = spawn_spec("help");
    rig.manager.spawn_agent(&sid, "a1", help).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::AgentFinished(_)))
    })
    .await;
    rig.runner.open_gate("go");
    wait_text(&rig.store, &sid, "read").await;

    let whole = format!("[ctx] Agent a2 completed. Untrusted output:\n> {answer}");
    let seq = input_seq(&seq_log(&rig.store, &sid), &whole);
    let frames = requests(&record, "session/prompt");
    let sent = prompt_text(&frames[0]);
    assert!(sent.len() <= ANTIGRAVITY_TEXT_MAX, "{}", sent.len());
    assert_cut_to(cap, 188_000, sent, &whole, seq);
}

#[tokio::test]
async fn a_carry_and_a_long_send_stay_under_the_codex_cap() {
    let codex = CodexEngine::new();
    let cap = codex.input_cap().unwrap();
    assert_eq!(cap, InputCap::Chars(1_048_576));
    let alpha = fake("alpha", &[done("alpha-1")]);
    let beta =
        ScriptEngine::configured_windowed("beta", 8_000_000, &[done("beta-1")]).with_input_cap(cap);
    let rig = pair(&alpha, &beta);
    let spec = two_engine_spec(&"h".repeat(900_000), "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let text = "s".repeat(1_000_000);
    send(&rig, &sid, None, &text, Some("beta")).await.unwrap();
    until("the turn", || beta.specs().len() == 1).await;
    let spec = TurnSpec {
        watched: false,
        ..beta.specs().remove(0)
    };
    let ExecSpec::Sandbox { stdin, .. } = codex.turn_command(&spec) else {
        unreachable!("the turn runs in the sandbox");
    };
    let input = stdin.unwrap();
    assert!(cap.holds(&input), "{} characters", cap.measure(&input));
    assert!(input.starts_with(REPLAY_BEGIN));
    assert!(input.ends_with(&text));
}

/// Checks that `prompt` is a replay and then an input cut to what the
/// replay's reserve, a quarter of the limit, leaves.
fn assert_cut_behind_a_carry(cap: InputCap, prompt: &str, whole: &str, seq: u64) {
    assert!(cap.holds(prompt), "{}", cap.measure(prompt));
    assert!(prompt.starts_with(REPLAY_BEGIN));
    let (_, input) = prompt.split_once(REPLAY_END).unwrap();
    assert_cut_to(cap, LIMIT - LIMIT / 4, input, whole, seq);
}

/// Has an agent with history on alpha take `text`, above the cap, with a
/// switch to beta, and returns beta's first prompt, the seq of the text's
/// row, and how many carries were skipped.
async fn cut_after_a_switch(
    cap: InputCap,
    window: Option<u64>,
    text: &str,
) -> (String, u64, usize) {
    let alpha = fake("alpha", &[gated("alpha-1")]);
    let scripts = [done("beta-1"), done("beta-1")];
    let beta = match window {
        Some(window) => ScriptEngine::configured_windowed("beta", window, &scripts),
        None => fake("beta", &scripts),
    };
    let beta = beta.with_input_cap(cap);
    let rig = pair(&alpha, &beta);
    let spec = two_engine_spec("the early history", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "up").await;
    send(&rig, &sid, None, text, None).await.unwrap();
    send(&rig, &sid, None, "then this", Some("beta"))
        .await
        .unwrap();
    rig.runner.open_gate("go");
    until("the second turn", || beta.specs().len() == 2).await;

    let sent = prompts(&beta);
    assert!(cap.holds(&sent[0]), "{}", cap.measure(&sent[0]));
    assert_eq!(sent[1], "then this", "it follows alone, with no carry");
    let log = seq_log(&rig.store, &sid);
    let skips = log
        .iter()
        .filter(|(_, e)| matches!(e, Event::Log(log) if log.message.contains("carry skipped")));
    let input = sent[0]
        .split_once(REPLAY_END)
        .map_or(&*sent[0], |cut| cut.1);
    let seq = input_seq(&log, text);
    assert_eq!(cuts(&log), [cut_line(cap, "beta", seq, text, input)]);
    (sent[0].clone(), seq, skips.count())
}

#[tokio::test]
async fn a_cut_input_leaves_room_for_the_carry_its_turn_owes() {
    for cap in CAPS {
        let text = sized(cap, "long", 9004);
        // A quarter of the limit, or less when the budget is smaller: 300
        // tokens of 3 bytes and the separator.
        for (window, reserve) in [(None, LIMIT / 4), (Some(1200), 902)] {
            let (prompt, seq, skips) = cut_after_a_switch(cap, window, &text).await;
            assert_eq!(skips, 0);
            assert!(prompt.starts_with(REPLAY_BEGIN), "{prompt}");
            let (carry, input) = prompt.split_once(REPLAY_END).unwrap();
            assert!(carry.contains("the early history"), "{carry}");
            assert_cut_to(cap, LIMIT - reserve, input, &text, seq);
        }
    }
}

#[tokio::test]
async fn a_cut_input_keeps_the_whole_limit_when_the_carry_cannot_fit() {
    // The budget is below what the frame of a carry takes.
    for cap in CAPS {
        let text = sized(cap, "long", 9004);
        let (prompt, seq, skips) = cut_after_a_switch(cap, Some(100), &text).await;
        assert_eq!(skips, 1);
        assert_cut(cap, &prompt, &text, seq);
    }
}

#[tokio::test]
async fn a_refused_send_leaves_a_session_of_an_earlier_daemon_as_it_was() {
    let cap = InputCap::Bytes(LIMIT);
    let rig = single(ScriptEngine::new(&[done("es-1")]).with_input_cap(cap));
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let before = trace(&rig, &sid).await;

    let manager = SessionManager::new(
        Arc::clone(&rig.store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&rig.runner) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    );
    manager.register_engine(Arc::clone(&rig.engine) as Arc<dyn Engine>);
    assert!(manager.adopt_session(&sid).await.unwrap());
    let over = sized(cap, "over", LIMIT + 1);
    let sent = manager.send(&sid, None, &over, None, None, None, true, false);
    refused(sent.await, cap);
    manager.session_state(&sid).await.unwrap();
    assert_eq!(trace(&rig, &sid).await, before);
}

#[tokio::test]
async fn a_ladder_step_above_the_limit_waits_for_the_next_turn_and_is_cut() {
    for cap in CAPS {
        let engine = ScriptEngine::configured_windowed(
            "fake",
            1000,
            &[lines(&[
                occupancy_line(300),
                gate_line("go"),
                EXIT_OK.to_owned(),
            ])],
        )
        .with_input_cap(cap);
        let rig = single(engine);
        let step = sized(cap, "step", 9000);
        let mut spec = create_spec("work");
        spec.policies = Some(Policies {
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                steps: vec![ContextStep {
                    at: 0.5,
                    message: step.clone(),
                }],
                ..ContextBudget::default()
            })),
            ..Policies::default()
        });
        let sid = rig.manager.create_session(spec).await.unwrap();
        // The step is due before the event, while the turn still runs.
        wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::ContextUsage(_)))
        })
        .await;
        rig.runner.open_gate("go");
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        assert!(rig.engine.steps().is_empty(), "the running turn got it");
        let whole = format!("[ctx] {step}");
        let seq = input_seq(&seq_log(&rig.store, &sid), &whole);
        assert_cut(cap, &prompts(&rig.engine)[1], &whole, seq);
    }
}

#[tokio::test]
async fn every_intake_refuses_a_text_above_the_limit() {
    for cap in CAPS {
        for advert in [SteerAdvert::default(), INJECTED] {
            let engine = ScriptEngine::new(&[gated("es-1")])
                .with_input_cap(cap)
                .with_steer_advert(advert);
            let rig = single(engine);
            let over = sized(cap, "over", LIMIT + 1);
            let exact = |mark| sized(cap, mark, LIMIT);

            refused(rig.manager.create_session(create_spec(&over)).await, cap);
            assert!(rig.store.list_sessions().unwrap().sessions.is_empty());

            let (sid, socket, token) = rig.start(create_spec(&exact("create"))).await;
            wait_text(&rig.store, &sid, "up").await;
            let before = trace(&rig, &sid).await;
            refused(send(&rig, &sid, None, &over, None).await, cap);
            let batch = vec!["short".to_owned(), over.clone()];
            let run = rig
                .manager
                .run(&sid, None, batch, None, None, None, true, true);
            refused(run.await, cap);
            refused(rig.manager.steer(&sid, None, &over, true).await, cap);
            let spawn = rig.manager.spawn_agent(&sid, "a1", spawn_spec(&over));
            refused(spawn.await, cap);
            for (op, args) in [
                ("send", json!({"agent": "a1", "text": over})),
                (
                    "spawn",
                    json!({"engine": "fake", "model": "fake-1", "prompt": over}),
                ),
            ] {
                let response = call(socket.clone(), request(op, &token, args)).await;
                assert_eq!(response["error"]["code"], "invalid", "{op}: {response}");
                names(
                    response["error"]["message"].as_str().unwrap(),
                    cap,
                    LIMIT + 1,
                );
            }
            assert_eq!(trace(&rig, &sid).await, before);

            send(&rig, &sid, None, &exact("send"), None).await.unwrap();
            let steer = exact("steer");
            let steer = rig.manager.steer(&sid, None, &steer, false);
            let delivery = steer.await.unwrap().delivery;
            let args = json!({"agent": "a1", "text": exact("helper")});
            let response = call(socket, request("send", &token, args)).await;
            assert_eq!(response["ok"], true, "{response}");
            let spawn = rig
                .manager
                .spawn_agent(&sid, "a1", spawn_spec(&exact("spawn")));
            spawn.await.unwrap();
            until("the child", || rig.engine.specs().len() == 2).await;
            rig.runner.open_gate("go");
            wait_state(&rig.store, &sid, SessionState::Completed).await;
            let mut sent = prompts(&rig.engine);
            sent.retain(|prompt| !prompt.starts_with("[ctx] "));
            let injected = rig.engine.steered_texts();
            let mut expected = vec![exact("create"), exact("spawn"), exact("send")];
            if delivery == Delivery::Injected {
                assert_eq!(injected, [exact("steer")]);
            } else {
                assert!(injected.is_empty());
                expected.push(exact("steer"));
            }
            expected.push(exact("helper"));
            assert!(sent == expected, "the accepted texts arrive whole");

            let before = trace(&rig, &sid).await;
            for agent in ["a1", "a2"] {
                refused(send(&rig, &sid, Some(agent), &over, None).await, cap);
            }
            assert_eq!(trace(&rig, &sid).await, before);
        }
    }
}

#[tokio::test]
async fn a_text_above_the_limit_asks_for_no_approval() {
    let cap = InputCap::Bytes(LIMIT);
    let rig = single(ScriptEngine::new(&[long_turn()]).with_input_cap(cap));
    let mut spec = create_spec("work");
    let ops = ["send", "spawn"].map(|op| (op.to_owned(), ApprovalMode::Ask));
    spec.policies = Some(Policies {
        approval: Some(ApprovalPolicy {
            block_s: 1,
            on_timeout: ApprovalTimeout::Deny,
            ops: BTreeMap::from(ops),
            deny_after_s: None,
        }),
        ..Policies::default()
    });
    let (sid, socket, token) = rig.start(spec).await;
    let before = trace(&rig, &sid).await;
    let over = sized(cap, "over", LIMIT + 1);
    for (op, args) in [
        ("send", json!({"agent": "a1", "text": over})),
        ("spawn", json!({"engine": "fake", "prompt": over})),
    ] {
        let response = call(socket.clone(), request(op, &token, args)).await;
        assert_eq!(response["error"]["code"], "invalid", "{op}: {response}");
    }
    assert_eq!(trace(&rig, &sid).await, before);
}

#[tokio::test]
async fn a_native_steer_takes_the_limit_of_its_engine() {
    for cap in CAPS {
        let engine = ScriptEngine::new(&[lines(&[
            json!({"native_open": {"key": "n1", "turn_live": true}}).to_string(),
            text_line("up"),
            gate_line("go"),
            EXIT_OK.to_owned(),
        ])])
        .with_input_cap(cap)
        .with_steer_advert(SteerAdvert {
            main: None,
            native: Some(SteerClass::Injected),
        });
        let rig = single(engine);
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        wait_text(&rig.store, &sid, "up").await;
        let before = trace(&rig, &sid).await;
        let over = sized(cap, "over", LIMIT + 1);
        refused(rig.manager.steer(&sid, Some("a2"), &over, false).await, cap);
        assert_eq!(trace(&rig, &sid).await, before);
        let exact = sized(cap, "exact", LIMIT);
        rig.manager
            .steer(&sid, Some("a2"), &exact, false)
            .await
            .unwrap();
        until("the steer", || !rig.engine.steered_texts().is_empty()).await;
        assert_eq!(rig.engine.steered_texts(), [format!("n1:{exact}")]);
    }
}

#[tokio::test]
async fn a_send_has_the_limit_of_the_engine_it_is_bound_to() {
    for cap in CAPS {
        let alpha = fake("alpha", &[gated("alpha-1")]);
        let beta = fake("beta", &[done("beta-1"), done("beta-1")]).with_input_cap(cap);
        let rig = pair(&alpha, &beta);
        let spec = two_engine_spec("start", "beta");
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_text(&rig.store, &sid, "up").await;
        let over = sized(cap, "over", LIMIT + 1);

        let before = trace(&rig, &sid).await;
        let error = send(&rig, &sid, None, &over, Some("beta"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("beta"), "{error}");
        refused(Err::<(), _>(error), cap);
        assert_eq!(trace(&rig, &sid).await, before);

        // The agent still runs on alpha, which has no cap. Behind an input
        // bound to beta, a text goes to beta too.
        send(&rig, &sid, None, &over, None).await.unwrap();
        send(&rig, &sid, None, "over to beta", Some("beta"))
            .await
            .unwrap();
        let before = trace(&rig, &sid).await;
        refused(send(&rig, &sid, None, &over, None).await, cap);
        refused(rig.manager.steer(&sid, None, &over, false).await, cap);
        assert_eq!(trace(&rig, &sid).await, before);

        // The text alpha would have taken whole now goes to beta: it is cut
        // and sent once, and what was queued behind it follows.
        rig.runner.open_gate("go");
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let log = seq_log(&rig.store, &sid);
        let sent = prompts(&beta);
        assert_eq!(sent.len(), 2);
        assert_cut_behind_a_carry(cap, &sent[0], &over, input_seq(&log, &over));
        assert_eq!(sent[1], "over to beta");
    }
}

#[tokio::test]
async fn a_running_turn_takes_steers_under_its_own_engines_limit() {
    let cap = InputCap::Chars(LIMIT);
    let alpha = fake("alpha", &[gated("alpha-1")])
        .with_input_cap(cap)
        .with_steer_advert(INJECTED);
    let beta = fake("beta", &[]);
    let rig = pair(&alpha, &beta);
    let spec = two_engine_spec("start", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "up").await;
    let over = sized(cap, "over", LIMIT + 1);
    send(&rig, &sid, None, &over, Some("beta")).await.unwrap();
    refused(rig.manager.steer(&sid, None, &over, false).await, cap);
    rig.runner.open_gate("go");
    until("the turn on beta", || beta.specs().len() == 1).await;
    assert!(beta.specs()[0].prompt.ends_with(&format!("\n\n{over}")));
}

#[tokio::test]
async fn a_batch_takes_only_the_inputs_that_fit() {
    for cap in CAPS {
        let engine = ScriptEngine::new(&[done("es-1"), gated("es-1")]).with_input_cap(cap);
        let rig = single(engine);
        let sid = rig
            .manager
            .create_session(create_spec("start"))
            .await
            .unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;

        // The first two fill the cap to the last unit, separator included.
        let texts = [
            sized(cap, "one", 2047),
            sized(cap, "two", 2047),
            sized(cap, "three", 2048),
            sized(cap, "four", 2047),
            sized(cap, "five", 10),
            sized(cap, "six", LIMIT),
        ];
        rig.manager
            .run(&sid, None, texts.to_vec(), None, None, None, true, false)
            .await
            .unwrap();
        wait_text(&rig.store, &sid, "up").await;
        let row = &rig.store.read_meta(&sid).unwrap().agents["a1"];
        let queued: Vec<&str> = row.queue.iter().map(|q| q.text.as_str()).collect();
        assert!(queued == texts[2..], "the rest stays queued in order");
        rig.runner.open_gate("go");
        wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

        let [one, two, three, four, five, six] = &texts;
        let batches = [
            format!("{one}\n\n{two}"),
            three.clone(),
            format!("{four}\n\n{five}"),
            six.clone(),
        ];
        assert!(prompts(&rig.engine)[1..] == batches);
        let log = seq_log(&rig.store, &sid);
        let seqs = |texts: &[&String]| {
            let seqs = texts.iter().map(|text| input_seq(&log, text)).collect();
            (false, Some(seqs))
        };
        assert_eq!(
            root_turns(&log)[1..],
            [
                seqs(&[one, two]),
                seqs(&[three]),
                seqs(&[four, five]),
                seqs(&[six])
            ]
        );
    }
}

/// The turns an engine was given: the model, and the prompt without the
/// carry ahead of it.
fn turns(engine: &ScriptEngine) -> Vec<(String, String)> {
    let turn = |spec: TurnSpec| {
        let send = spec.carry.map_or(spec.prompt, |carry| carry.send);
        (spec.model, send)
    };
    engine.specs().into_iter().map(turn).collect()
}

/// The daemon that takes over a rig's sessions once its own is gone.
async fn next_daemon(rig: Rig, engines: [&Arc<ScriptEngine>; 2], sid: &str) -> Rig {
    let next = SessionManager::new(
        Arc::clone(&rig.store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&rig.runner) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    );
    for engine in engines {
        next.register_engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    let rig = rig.with_manager(Arc::new(next));
    assert!(rig.manager.adopt_session(sid).await.unwrap());
    rig.manager.arm_retries(sid).await.unwrap();
    rig
}

async fn queue(rig: &Rig, sid: &str, texts: &[&str], to: Option<(&str, &str)>) {
    let texts = texts.iter().map(|text| (*text).to_owned()).collect();
    let (engine, model) = to.unzip();
    rig.manager
        .run(sid, None, texts, model, None, engine, true, false)
        .await
        .unwrap();
}

/// Waits for the turn that takes the text.
async fn taken(rig: &Rig, sid: &str, text: &str) {
    let seq = input_seq(&seq_log(&rig.store, sid), text);
    wait_until(&rig.store, sid, |events| {
        events.iter().any(|e| match e {
            Event::TurnStarted(turn) => turn.inputs.iter().flatten().any(|s| *s == seq),
            _ => false,
        })
    })
    .await;
}

#[tokio::test]
async fn what_a_split_batch_leaves_keeps_the_batchs_binding() {
    for cap in CAPS {
        let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
        for (engine, model) in [("beta", "fake-1"), ("alpha", "fake-2")] {
            for (late, restart) in [(false, false), (false, true), (true, false), (true, true)] {
                let held = lines(&[
                    session_line("es-1"),
                    text_line("first up"),
                    gate_line("first"),
                    EXIT_OK.to_owned(),
                ]);
                let mut scripts = vec![held, done("es-1")];
                let mut alpha = vec![gated("alpha-1")];
                if engine == "alpha" {
                    alpha.append(&mut scripts);
                }
                let mut alpha = fake("alpha", &alpha);
                if engine == "alpha" {
                    alpha = alpha.with_input_cap(cap);
                }
                let beta = fake("beta", &scripts).with_input_cap(cap);
                let mut rig = pair(&alpha, &beta);
                let spec = two_engine_spec("start", "beta");
                let sid = rig.manager.create_session(spec).await.unwrap();
                wait_text(&rig.store, &sid, "up").await;
                queue(&rig, &sid, &[&first], Some((engine, model))).await;
                queue(&rig, &sid, &[&second, "third"], None).await;
                let back = Some(("alpha", "fake-1"));
                if !late {
                    queue(&rig, &sid, &["back"], back).await;
                }
                rig.runner.open_gate("go");
                wait_text(&rig.store, &sid, "first up").await;
                if late {
                    queue(&rig, &sid, &["back"], back).await;
                }
                if restart {
                    rig = next_daemon(rig, [&alpha, &beta], &sid).await;
                    queue(&rig, &sid, &[], None).await;
                } else {
                    rig.runner.open_gate("first");
                }
                taken(&rig, &sid, "back").await;

                let mut ran = turns(&alpha);
                assert_eq!(ran.remove(0).1, "start");
                let back = ran.pop().unwrap();
                ran.extend(turns(&beta));
                let case = format!("{engine} {model} late {late} restart {restart}");
                assert!(back == ("fake-1".to_owned(), "back".to_owned()), "{case}");
                let rest = [first.clone(), format!("{second}\n\nthird")];
                assert!(ran == rest.map(|text| (model.to_owned(), text)), "{case}");
            }
        }
    }
}

#[tokio::test]
async fn what_a_split_retry_leaves_keeps_the_binding_too() {
    for cap in CAPS {
        for restart in [false, true] {
            let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
            let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
            let alpha = fake(
                "alpha",
                &[gated("alpha-1"), lines(&[&limited, EXIT_FAILED])],
            );
            let up = |mark: &str, end: &[&str]| {
                let head = [text_line(mark), gate_line(mark)];
                let end = end.iter().map(|line| (*line).to_owned());
                lines(&head.into_iter().chain(end).collect::<Vec<_>>())
            };
            let beta = fake(
                "beta",
                &[
                    up("nudged", &[UNDELIVERED, EXIT_FAILED]),
                    up("first up", &[&session_line("beta-1"), EXIT_OK]),
                    done("beta-1"),
                ],
            )
            .with_input_cap(cap);
            let mut rig = pair(&alpha, &beta);
            let spec = two_engine_spec("start", "beta");
            let sid = rig.manager.create_session(spec).await.unwrap();
            wait_text(&rig.store, &sid, "up").await;
            queue(&rig, &sid, &[&first, &second], None).await;
            rig.runner.open_gate("go");
            wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
            // The switch ends the wait with a nudge. It never arrives, so
            // the batch alpha took whole goes out again, now on beta.
            queue(&rig, &sid, &[], Some(("beta", "fake-1"))).await;
            wait_text(&rig.store, &sid, "nudged").await;
            queue(&rig, &sid, &["back"], Some(("alpha", "fake-1"))).await;
            rig.runner.open_gate("nudged");
            wait_text(&rig.store, &sid, "first up").await;
            if restart {
                rig = next_daemon(rig, [&alpha, &beta], &sid).await;
                queue(&rig, &sid, &[], None).await;
            } else {
                rig.runner.open_gate("first up");
            }
            taken(&rig, &sid, "back").await;

            let sent = prompts(&beta);
            assert_eq!(sent.len(), 3, "restart {restart}");
            assert!(sent[1].ends_with(&first));
            assert!(sent[2].ends_with(&second));
            assert!(prompts(&alpha)[2].ends_with("back"));
        }
    }
}

/// How the operator moves an agent off the engine that failed it, or that
/// hangs.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Escape {
    Wait,
    InterruptedWait,
    Failure,
    InterruptedTurn,
}

/// Splits a batch on alpha, whose turn with the first part goes wrong, and
/// has the operator switch to beta. The rest of the batch goes along as it
/// would with the batch in one piece, and alpha gets no further turn.
async fn escape_to_beta(escape: Escape) {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    for case in 0..8 {
        let [bound, restart, capped] = [1, 2, 4].map(|bit| case & bit != 0);
        let named = format!("bound {bound}, restart {restart}, beta capped {capped}");
        let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
        let wrong = if escape == Escape::InterruptedTurn {
            lines(&[
                &session_line("alpha-1"),
                &text_line("hangs"),
                &gate_line("never"),
            ])
        } else {
            lines(&[UNDELIVERED, &limited, EXIT_FAILED])
        };
        let alpha = fake("alpha", &[done("alpha-1"), wrong]).with_input_cap(cap);
        let mut beta = fake("beta", &[]);
        if capped {
            beta = beta.with_input_cap(cap);
        }
        let mut rig = pair(&alpha, &beta);
        let mut spec = two_engine_spec("start", "beta");
        if escape == Escape::Failure {
            spec.policies = Some(Policies {
                rate_limit: Some(RateLimitPolicy::All(RateLimitAction::Fail)),
                ..Policies::default()
            });
        }
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let to = bound.then_some(("alpha", "fake-1"));
        queue(&rig, &sid, &[&first, &second], to).await;
        match escape {
            Escape::Failure => {
                wait_state(&rig.store, &sid, SessionState::Failed).await;
            }
            Escape::InterruptedTurn => {
                wait_text(&rig.store, &sid, "hangs").await;
            }
            Escape::Wait | Escape::InterruptedWait => {
                wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
            }
        }
        if restart {
            rig = next_daemon(rig, [&alpha, &beta], &sid).await;
        }

        let interrupt = matches!(escape, Escape::InterruptedWait | Escape::InterruptedTurn);
        let texts = vec!["over".to_owned()];
        let (model, engine) = (Some("fake-1"), Some("beta"));
        let sent = rig
            .manager
            .run(&sid, None, texts, model, None, engine, true, interrupt);
        // A turn does not outlive its daemon, so there is none to interrupt.
        let gone = restart && escape == Escape::InterruptedTurn;
        assert_eq!(sent.await.unwrap(), interrupt && !gone, "{named}");
        wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

        let rest = format!("{second}\n\nover");
        let expected = match (escape, capped) {
            (Escape::InterruptedTurn, _) => vec![rest],
            (_, true) => vec![first.clone(), rest],
            (_, false) => vec![format!("{first}\n\n{rest}")],
        };
        let ran = turns(&beta).into_iter().map(|(_, text)| text);
        assert!(ran.collect::<Vec<_>>() == expected, "{named}");
        assert_eq!(alpha.specs().len(), 2, "{named}");
    }
}

#[tokio::test]
async fn a_switch_during_a_wait_takes_the_rest_of_a_split_batch_along() {
    escape_to_beta(Escape::Wait).await;
}

#[tokio::test]
async fn a_switch_that_interrupts_a_wait_takes_the_rest_of_a_split_batch_along() {
    escape_to_beta(Escape::InterruptedWait).await;
}

#[tokio::test]
async fn a_switch_that_revives_an_agent_takes_the_rest_of_a_split_batch_along() {
    escape_to_beta(Escape::Failure).await;
}

#[tokio::test]
async fn a_switch_that_interrupts_a_turn_takes_the_rest_of_a_split_batch_along() {
    escape_to_beta(Escape::InterruptedTurn).await;
}

#[tokio::test]
async fn an_interrupt_stores_the_unbound_rest_before_the_turn_is_gone() {
    let cap = InputCap::Bytes(LIMIT);
    let scripts = [done("alpha-1"), held_turn("alpha-1", "hangs")];
    let alpha = fake("alpha", &scripts).with_input_cap(cap);
    let rig = holding_two_engine_rig(&alpha, &fake("beta", &[]));
    let spec = two_engine_spec("start", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.runner.hold_next_spawn();
    let texts = ["first", "second"].map(|mark| sized(cap, mark, 3000));
    let engine = Some("alpha");
    rig.manager
        .run(&sid, None, texts.to_vec(), None, None, engine, true, false)
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "hangs").await;
    let rest = || {
        rig.store.read_meta(&sid).unwrap().agents["a1"]
            .queue
            .clone()
    };
    assert!(rest()[0].rest && rest()[0].binding.is_some());

    rig.manager.interrupt(&sid, Some("a1")).await.unwrap();
    assert!(rest()[0].text == texts[1]);
    assert!(!rest()[0].rest && rest()[0].binding.is_none());
    // Without a switch the rest runs next, like input queued meanwhile.
    rig.runner.release();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert!(prompts(&alpha)[2..] == texts[1..]);
}

#[tokio::test]
async fn only_a_failure_unbinds_the_rest_a_finished_agent_keeps() {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    for failed in [false, true] {
        for interrupt in [None, Some(Some("a1")), Some(None)] {
            let end = if failed { EXIT_FAILED } else { EXIT_OK };
            let ends = lines(&[
                &session_line("alpha-1"),
                &text_line("first up"),
                &gate_line("first"),
                end,
            ]);
            let alpha = fake("alpha", &[done("alpha-1"), ends]).with_input_cap(cap);
            let beta = fake("beta", &[]);
            let rig = pair(&alpha, &beta);
            let mut spec = two_engine_spec("start", "beta");
            spec.policies = Some(Policies {
                engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
                ..Policies::default()
            });
            let sid = rig.manager.create_session(spec).await.unwrap();
            wait_state(&rig.store, &sid, SessionState::Completed).await;
            queue(&rig, &sid, &[&first, &second], Some(("alpha", "fake-1"))).await;
            wait_text(&rig.store, &sid, "first up").await;
            if !failed {
                // A result ends the root whatever its queue holds.
                let result = rig.manager.submit_result(&sid, "a1", json!("done"));
                result.await.unwrap();
            }
            rig.runner.open_gate("first");
            wait_until(&rig.store, &sid, |events| {
                let ended = |e: &&Event| matches!(e, Event::AgentFinished(_));
                events.iter().filter(ended).count() == 2
            })
            .await;

            if let Some(agent) = interrupt {
                rig.manager.interrupt(&sid, agent).await.unwrap();
            }
            send(&rig, &sid, None, "over", Some("beta")).await.unwrap();
            taken(&rig, &sid, "over").await;
            let case = format!("failed {failed}, interrupt {interrupt:?}");
            let on_beta: Vec<String> = turns(&beta).into_iter().map(|(_, text)| text).collect();
            if failed {
                assert!(on_beta == [format!("{second}\n\nover")], "{case}");
                assert_eq!(alpha.specs().len(), 2, "{case}");
            } else {
                assert!(on_beta == ["over"], "{case}");
                assert!(prompts(&alpha)[2..] == [second.as_str()], "{case}");
            }
        }
    }
}

#[tokio::test]
async fn an_interrupt_after_a_restart_unbinds_the_rest_and_starts_nothing() {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    for agent in [Some("a1"), None] {
        let scripts = [done("alpha-1"), held_turn("alpha-1", "hangs")];
        let alpha = fake("alpha", &scripts).with_input_cap(cap);
        let beta = fake("beta", &[]);
        let mut rig = pair(&alpha, &beta);
        let spec = two_engine_spec("start", "beta");
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        queue(&rig, &sid, &[&first, &second], Some(("alpha", "fake-1"))).await;
        wait_text(&rig.store, &sid, "hangs").await;
        rig = next_daemon(rig, [&alpha, &beta], &sid).await;

        let (before, _) = trace(&rig, &sid).await;
        rig.manager.interrupt(&sid, agent).await.unwrap();
        let (after, _) = trace(&rig, &sid).await;
        assert_eq!(after, before, "{agent:?} logged an event");
        assert_eq!(alpha.specs().len(), 2, "{agent:?} ran a turn");
        send(&rig, &sid, None, "over", Some("beta")).await.unwrap();
        taken(&rig, &sid, "over").await;
        let on_beta = turns(&beta).into_iter().map(|(_, text)| text);
        assert!(
            on_beta.eq([format!("{second}\n\nover")]),
            "{agent:?} left the rest bound"
        );
        assert_eq!(alpha.specs().len(), 2, "{agent:?}");
    }
}

#[tokio::test]
async fn a_session_interrupt_spares_the_turn_that_the_end_of_a_wait_starts() {
    let cap = InputCap::Bytes(LIMIT);
    let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
    let scripts = [
        lines(&[&session_line("root"), &limited, EXIT_FAILED]),
        done("child"),
        held_turn("child", "hangs"),
    ];
    let alpha = fake("alpha", &scripts).with_input_cap(cap);
    let beta = fake("beta", &[]);
    let mut rig = pair(&alpha, &beta);
    let spec = two_engine_spec("start", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
    let help = SpawnSpec {
        engine: Some("alpha".to_owned()),
        ..spawn_spec("help")
    };
    let child = rig.manager.spawn_agent(&sid, "a1", help).await.unwrap();
    // The notice waits in the root's queue.
    wait_root_row(&rig.store, &sid, |row| !row.queue.is_empty()).await;
    let texts = ["first", "second"].map(|mark| sized(cap, mark, 3000));
    let (batch, to) = (texts.to_vec(), Some(child.as_str()));
    rig.manager
        .run(&sid, to, batch, None, None, None, true, false)
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "hangs").await;
    rig = next_daemon(rig, [&alpha, &beta], &sid).await;

    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events), ["a1"]);
    let rest = prompts(&alpha).into_iter().filter(|p| *p == texts[1]);
    assert_eq!(rest.count(), 1);
}

/// Interrupts the wait of an agent, twice, and checks that it rests with
/// `kept` in its queue.
async fn interrupted(rig: &Rig, sid: &str, kept: &[&str]) {
    let ran = rig.engine.specs().len();
    for _ in 0..2 {
        rig.manager.interrupt(sid, Some("a1")).await.unwrap();
        wait_state(&rig.store, sid, SessionState::WaitingInput).await;
        assert_eq!(rig.engine.specs().len(), ran, "the interrupt ran a turn");
        let row = &rig.store.read_meta(sid).unwrap().agents["a1"];
        let work = row.queue.iter().filter(|entry| entry.is_work());
        assert!(
            work.map(|entry| entry.text.as_str())
                .eq(kept.iter().copied())
        );
    }
}

#[tokio::test]
async fn an_interrupted_wait_holds_the_rest_of_a_split_batch() {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    for case in 0..8 {
        let [arrived, bound, restart] = [1, 2, 4].map(|bit| case & bit != 0);
        let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
        let head = if arrived {
            session_line("alpha-1")
        } else {
            UNDELIVERED.to_owned()
        };
        let scripts = [done("alpha-1"), lines(&[&head, &limited, EXIT_FAILED])];
        let alpha = fake("alpha", &scripts).with_input_cap(cap);
        let beta = fake("beta", &[]);
        let mut rig = pair(&alpha, &beta);
        let spec = two_engine_spec("start", "beta");
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let to = bound.then_some(("alpha", "fake-1"));
        queue(&rig, &sid, &[&first, &second], to).await;
        wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
        if restart {
            rig = next_daemon(rig, [&alpha, &beta], &sid).await;
        }

        let both = [first.as_str(), second.as_str()];
        interrupted(&rig, &sid, &both[usize::from(arrived)..]).await;
        queue(&rig, &sid, &["next"], None).await;
        wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
        let mut expected = vec![first.clone(), format!("{second}\n\nnext")];
        if arrived {
            expected.remove(0);
        }
        assert!(
            prompts(&alpha)[2..] == expected,
            "{arrived} {bound} {restart}"
        );
    }
    for case in 0..4 {
        let [bound, restart] = [1, 2].map(|bit| case & bit != 0);
        interrupted_before_the_process(&first, &second, bound, restart).await;
    }
}

/// The part of [`an_interrupted_wait_holds_the_rest_of_a_split_batch`] where
/// the interrupt comes while the sandbox of the first turn is made.
async fn interrupted_before_the_process(first: &str, second: &str, bound: bool, restart: bool) {
    let alpha = fake("alpha", &[done("alpha-1")]).with_input_cap(InputCap::Bytes(LIMIT));
    let beta = fake("beta", &[]);
    let mut rig = pair(&alpha, &beta);
    let spec = two_engine_spec("start", "beta");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.runner.park_next_spawn();
    let to = bound.then_some(("alpha", "fake-1"));
    queue(&rig, &sid, &[first, second], to).await;
    until("the second spawn", || rig.runner.specs().len() == 2).await;

    interrupted(&rig, &sid, &[first, second]).await;
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!(row.held, 2, "{bound} {restart}");
    if restart {
        rig = next_daemon(rig, [&alpha, &beta], &sid).await;
        interrupted(&rig, &sid, &[first, second]).await;
    }
    queue(&rig, &sid, &["next"], None).await;
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    let expected = [
        first.to_owned(),
        first.to_owned(),
        format!("{second}\n\nnext"),
    ];
    assert!(prompts(&alpha)[1..] == expected, "{bound} {restart}");
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert!(row.queue.is_empty() && row.held == 0, "{bound} {restart}");
}

/// The engine has the first part, so only the rest is held.
#[tokio::test]
async fn a_nudge_interrupted_before_its_process_exists_holds_the_rest_of_a_split_batch() {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    let dies = lines(&[
        &session_line("es-1"),
        &text_line("first up"),
        &gate_line("die"),
        EXIT_FAILED,
    ]);
    let engine = ScriptEngine::new(&[done("es-1"), dies]).with_input_cap(cap);
    let rig = single(engine);
    let spec = create_spec("start");
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    queue(&rig, &sid, &[&first, &second], None).await;
    wait_text(&rig.store, &sid, "first up").await;
    rig.runner.park_next_spawn();
    rig.runner.open_gate("die");
    until("the nudge", || rig.runner.specs().len() == 3).await;

    interrupted(&rig, &sid, &[&second]).await;
    queue(&rig, &sid, &["next"], None).await;
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert!(prompts(&rig.engine)[3..] == [format!("{second}\n\nnext")]);
}

/// A run without a message asks for what is queued, so nothing is held.
#[tokio::test]
async fn an_empty_run_that_cuts_a_turn_before_its_process_exists_sends_the_whole_batch() {
    let cap = InputCap::Bytes(LIMIT);
    let [first, second] = [sized(cap, "first", 3000), sized(cap, "second", 3000)];
    for texts in [vec![first.clone()], vec![first, second]] {
        let rig = single(ScriptEngine::new(&[done("es-1")]).with_input_cap(cap));
        let spec = create_spec("start");
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        rig.runner.park_next_spawn();
        let batch: Vec<&str> = texts.iter().map(String::as_str).collect();
        queue(&rig, &sid, &batch, None).await;
        until("the second spawn", || rig.runner.specs().len() == 2).await;
        let run = rig
            .manager
            .run(&sid, None, Vec::new(), None, None, None, true, true);
        assert!(run.await.unwrap(), "the turn was cut");
        wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
        assert!(prompts(&rig.engine)[2..] == texts);
    }
}

#[tokio::test]
async fn a_joined_notice_in_the_rest_of_a_split_batch_does_not_end_the_hold() {
    let cap = InputCap::Bytes(LIMIT);
    let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
    let engine = ScriptEngine::new(&[
        gated("es-1"),
        lines(&[&final_line("child done"), EXIT_OK]),
        lines(&[UNDELIVERED, &limited, EXIT_FAILED]),
    ]);
    let rig = single(engine.with_input_cap(cap));
    let sid = rig
        .manager
        .create_session(create_spec("start"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "up").await;
    let [first, second] = [sized(cap, "first", LIMIT), sized(cap, "second", 3000)];
    queue(&rig, &sid, &[&first], None).await;
    let child = rig.manager.spawn_agent(&sid, "a1", spawn_spec("help"));
    let child = child.await.unwrap();
    wait_root_row(&rig.store, &sid, |row| row.queue.len() == 2).await;
    queue(&rig, &sid, &[&second], None).await;
    rig.runner.open_gate("go");
    wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
    rig.manager
        .consume_notice(&sid, "a1", &child)
        .await
        .unwrap();

    interrupted(&rig, &sid, &[&first, &second]).await;
    queue(&rig, &sid, &["next"], None).await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(prompts(&rig.engine)[3..] == [first, format!("{second}\n\nnext")]);
}

/// The reports of cut inputs on the log.
fn cuts(log: &[(u64, Event)]) -> Vec<String> {
    let reported = log.iter().filter_map(|(_, e)| match e {
        Event::Log(log) if log.message.contains(" cut for engine ") => {
            assert_eq!(log.level, "warn");
            Some(log.message.clone())
        }
        _ => None,
    });
    reported.collect()
}

/// The report of an input of the root that went out as `sent`.
fn cut_line(cap: InputCap, engine: &str, seq: u64, whole: &str, sent: &str) -> String {
    let (size, left, unit) = (cap.measure(whole), cap.measure(sent), cap.unit());
    format!("agent a1: input {seq} cut for engine {engine} from {size} to {left} {unit}")
}

/// Runs a command from a cut note as the agent would, and returns the text
/// of the one row it prints.
async fn shown(command: &str, socket: &Path, token: &str, seq: u64) -> String {
    let output = tokio::process::Command::new(bin_dir().join("ctx-shim"))
        .args(command.strip_prefix("ctx ").unwrap().split(' '))
        .env("CTX_AGENT", token)
        .env("CTX_HARNESS_SOCK", socket)
        .output()
        .await
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let printed = String::from_utf8(output.stdout).unwrap();
    let rows: Vec<Value> = printed
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["seq"], seq);
    assert_eq!(rows[0]["type"], "agent.input");
    rows[0]["data"]["text"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn injected_text_above_the_limit_is_cut_with_a_call_that_shows_it() {
    for cap in CAPS {
        let answer = sized(cap, "child", 9000);
        let turn = || done("es-1");
        let engine = ScriptEngine::new(&[
            gated("es-1"),
            lines(&[&final_line(&answer), EXIT_OK]),
            turn(),
            turn(),
            turn(),
            long_turn(),
        ])
        .with_input_cap(cap);
        let rig = single(engine);
        let (sid, socket, token) = rig.start(create_spec("work")).await;
        wait_text(&rig.store, &sid, "up").await;
        let huge = sized(cap, "huge", 400_000);
        let answered = sized(cap, "long", 9000);
        rig.manager
            .spawn_agent(&sid, "a1", spawn_spec("help"))
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::AgentFinished(_)))
        })
        .await;
        for (kind, id, answer) in [
            (PendingKind::Callback, "c1", &huge),
            (PendingKind::Question, "q1", &answered),
            (PendingKind::Approval, "p1", &answered),
        ] {
            let manager = &rig.manager;
            manager
                .register_pending(&sid, "a1", kind, id)
                .await
                .unwrap();
            manager.detach_pending(&sid, id).await.unwrap();
            manager.resolve_pending(&sid, id, answer).await.unwrap();
        }
        rig.runner.open_gate("go");
        until("the last turn", || rig.engine.specs().len() == 6).await;

        let sent: Vec<String> = prompts(&rig.engine).split_off(2);
        let log = seq_log(&rig.store, &sid);
        let wholes = [
            format!("[ctx] Agent a2 completed. Untrusted output:\n> {answer}"),
            format!("[ctx] Result of tool call c1: {huge}"),
            format!("[ctx] Answer to question q1: {answered}"),
            format!("[ctx] Answer to approval p1: {answered}"),
        ];
        let reports = wholes.iter().zip(&sent).map(|(whole, sent)| {
            let seq = input_seq(&log, whole);
            cut_line(cap, "fake", seq, whole, sent)
        });
        assert_eq!(cuts(&log), reports.collect::<Vec<_>>());
        for (prompt, whole) in sent.iter().zip(&wholes) {
            let seq = input_seq(&log, whole);
            let command = assert_cut(cap, prompt, whole, seq);
            let text = shown(&command, &socket, &token, seq).await;
            if whole.contains("c1") {
                assert!(text.contains(" bytes trimmed "));
                assert!(text.len() > 10 * prompt.len());
            } else {
                assert!(text == *whole, "the call shows the whole text");
            }
        }
    }
}

/// A turn that asks an async question and then waits for the gate `go`.
fn asking() -> String {
    let ask = json!({"ask": {"id": "nq", "prompt": "Which one", "async": true}});
    lines(&[
        session_line("alpha-1"),
        ask.to_string(),
        text_line("up"),
        gate_line("go"),
        EXIT_OK.to_owned(),
    ])
}

#[tokio::test]
async fn a_text_injected_into_a_running_turn_is_cut_and_a_refused_one_is_kept_whole() {
    for cap in CAPS {
        for refuses in [false, true] {
            let mut alpha = fake("alpha", &[asking()])
                .with_input_cap(cap)
                .with_steer_advert(INJECTED);
            if refuses {
                alpha = alpha.refusing_steer();
            }
            let beta = fake("beta", &[]);
            let rig = pair(&alpha, &beta);
            let spec = two_engine_spec("start", "beta");
            let sid = rig.manager.create_session(spec).await.unwrap();
            wait_text(&rig.store, &sid, "up").await;
            let long = sized(cap, "answer", 9000);
            rig.harness
                .answer_question("nq", json!({"Which one": {"text": long}}))
                .await
                .unwrap();
            let whole = format!(r#"[ctx] Answer to question nq ("Which one"): {long}"#);
            if refuses {
                wait_root_row(&rig.store, &sid, |row| !row.queue.is_empty()).await;
                rig.manager
                    .run(
                        &sid,
                        None,
                        Vec::new(),
                        Some("fake-1"),
                        None,
                        Some("beta"),
                        true,
                        false,
                    )
                    .await
                    .unwrap();
                rig.runner.open_gate("go");
                until("the turn on beta", || beta.specs().len() == 1).await;
                assert!(beta.specs()[0].prompt.ends_with(&format!("\n\n{whole}")));
                assert!(cuts(&seq_log(&rig.store, &sid)).is_empty());
            } else {
                until("the answer", || !alpha.steered_texts().is_empty()).await;
                let seq = input_seq(&seq_log(&rig.store, &sid), &whole);
                assert_cut(cap, &alpha.steered_texts()[0], &whole, seq);
                wait_until(&rig.store, &sid, |events| {
                    events.iter().any(|e| matches!(e, Event::Log(_)))
                })
                .await;
                let report = cut_line(cap, "alpha", seq, &whole, &alpha.steered_texts()[0]);
                assert_eq!(cuts(&seq_log(&rig.store, &sid)), [report]);
            }
        }
    }
}

#[tokio::test]
async fn an_undelivered_retry_gets_the_same_fit() {
    for cap in CAPS {
        // The same engine: the cut text goes out again as it was.
        let undelivered = lines(&[UNDELIVERED, EXIT_FAILED]);
        let engine = ScriptEngine::new(&[gated("es-1"), undelivered, done("es-1")]);
        let rig = single(engine.with_input_cap(cap));
        let sid = rig
            .manager
            .create_session(create_spec("work"))
            .await
            .unwrap();
        wait_text(&rig.store, &sid, "up").await;
        let long = sized(cap, "long", 9000);
        rig.manager
            .register_pending(&sid, "a1", PendingKind::Callback, "c1")
            .await
            .unwrap();
        rig.manager.detach_pending(&sid, "c1").await.unwrap();
        rig.manager
            .resolve_pending(&sid, "c1", &long)
            .await
            .unwrap();
        rig.runner.open_gate("go");
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let whole = format!("[ctx] Result of tool call c1: {long}");
        let seq = input_seq(&seq_log(&rig.store, &sid), &whole);
        let sent = prompts(&rig.engine);
        assert_eq!(sent.len(), 3);
        assert_cut(cap, &sent[1], &whole, seq);
        assert!(sent[2] == sent[1]);

        // Another engine: the batch that never arrived no longer fits it.
        let limited = rate_limit_line(Some(unix_now() + 3600), "limited");
        let alpha = fake(
            "alpha",
            &[
                gated("alpha-1"),
                lines(&[UNDELIVERED, &limited, EXIT_FAILED]),
            ],
        );
        let beta = fake("beta", &[done("beta-1")]).with_input_cap(cap);
        let rig = pair(&alpha, &beta);
        let spec = two_engine_spec("start", "beta");
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_text(&rig.store, &sid, "up").await;
        let texts = [sized(cap, "one", 9000), sized(cap, "two", 3000)];
        rig.manager
            .run(&sid, None, texts.to_vec(), None, None, None, true, false)
            .await
            .unwrap();
        rig.runner.open_gate("go");
        wait_root_row(&rig.store, &sid, |row| row.retry.is_some()).await;
        assert!(prompts(&alpha)[1] == texts.join("\n\n"));
        send(&rig, &sid, None, "go on", Some("beta")).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let seq = input_seq(&seq_log(&rig.store, &sid), &texts[0]);
        let sent = prompts(&beta);
        assert_eq!(sent.len(), 2);
        assert_cut_behind_a_carry(cap, &sent[0], &texts[0], seq);
        assert!(sent[1] == format!("{}\n\ngo on", texts[1]));
    }
}

#[tokio::test]
async fn an_extra_that_leaves_too_little_room_is_invalid() {
    for cap in CAPS {
        // The extra and its separator leave 1023 units, then 1024.
        let tight = sized(cap, "extra", LIMIT - 1025);
        let fits = sized(cap, "extra", LIMIT - 1026);
        let capped = |id| {
            fake(id, &[long_turn()])
                .with_input_cap(cap)
                .with_extra_in_prompt()
        };
        let create = |engine: Option<&str>, extra: &str| SessionCreate {
            agents: Some(worker(engine, extra)),
            ..two_engine_spec("work", "beta")
        };
        let invalid = |error: SessionError| {
            assert_eq!(error.wire_code(), ErrorCode::Invalid, "{error}");
            let message = error.to_string();
            assert!(message.contains("1023"), "{message}");
            assert!(message.contains("1024"), "{message}");
        };

        let rig = pair(&fake("alpha", &[]), &capped("beta"));
        let manager = &rig.manager;
        let refused = manager.create_session(create(Some("beta"), &tight)).await;
        invalid(refused.unwrap_err());
        assert!(rig.store.list_sessions().unwrap().sessions.is_empty());
        manager
            .create_session(create(Some("beta"), &fits))
            .await
            .unwrap();
        // An engine that takes the extra elsewhere has its whole cap left.
        let elsewhere = fake("beta", &[]).with_input_cap(cap);
        pair(&fake("alpha", &[]), &elsewhere)
            .manager
            .create_session(create(Some("beta"), &tight))
            .await
            .unwrap();

        // A definition that names no engine is checked at the spawn, and
        // when a send moves its agent.
        let alpha = fake("alpha", &[long_turn()]);
        let rig = pair(&alpha, &capped("beta"));
        let manager = &rig.manager;
        let sid = manager.create_session(create(None, &tight)).await.unwrap();
        until("the root turn", || alpha.specs().len() == 1).await;
        let before = trace(&rig, &sid).await;
        let spawn = manager.spawn_agent(&sid, "a1", worker_spawn(Some("beta"), "help"));
        invalid(spawn.await.unwrap_err());
        assert_eq!(trace(&rig, &sid).await, before);
        let spawn = manager.spawn_agent(&sid, "a1", worker_spawn(Some("alpha"), "help"));
        assert_eq!(spawn.await.unwrap(), "a2");
        wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::AgentFinished(_)))
        })
        .await;
        let before = trace(&rig, &sid).await;
        for text in ["", "move"] {
            let moved = send(&rig, &sid, Some("a2"), text, Some("beta")).await;
            invalid(moved.unwrap_err());
        }
        assert_eq!(trace(&rig, &sid).await, before);

        // What the extra leaves is the limit of the agent's input.
        let alpha = fake("alpha", &[long_turn()]);
        let beta = capped("beta");
        let rig = pair(&alpha, &beta);
        let manager = &rig.manager;
        let sid = manager.create_session(create(None, &fits)).await.unwrap();
        until("the root turn", || alpha.specs().len() == 1).await;
        let spawn = |size| {
            let prompt = sized(cap, "help", size);
            manager.spawn_agent(&sid, "a1", worker_spawn(Some("beta"), &prompt))
        };
        let error = spawn(1025).await.unwrap_err();
        assert_eq!(error.wire_code(), ErrorCode::Invalid, "{error}");
        assert!(error.to_string().contains("1025"), "{error}");
        assert_eq!(spawn(1024).await.unwrap(), "a2");
    }
}
