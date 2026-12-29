//! The context-budget ladder against the fake engine: threshold
//! escalation, `context.usage` throttling, steer-file delivery with the
//! turn-end fallback, the kill backstop, the model-rebind window
//! re-arm, creation-time validation, and the per-agent engine-settings
//! file riding ladder-less execs.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::assert_matches;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, NativeOp, SteerClass, StopCause, TurnEnd, TurnSpec};
use ctx::harness::HarnessConfig;
use ctx::sandbox::{DeploymentScope, SandboxId, SandboxInfo};
use ctx::server::Server;
use ctx::session::{ManagerConfig, SessionError};
use ctx::store::{AgentMeta, SessionMeta, Store};
use ctx::wire::{
    AgentStatus, CarryElision, ContextBudget, ContextBudgetPolicy, EngineDeathPolicy, Event, Frame,
    FrameCodec, Hello, Policies, ReqFrame, Request, SessionList, SessionListOk, SessionState,
    SessionSummary,
};

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, decode, exit_lines, final_line, gate_line, lines,
    long_turn, occupancy_line, overload_line, rig_fault_with, rig_with, session_line, sleep_line,
    spawn_spec, text_line, wait_state, wait_text, wait_until, with_context_budget,
};
use futures_util::{SinkExt, StreamExt};
use tokio_util::codec::Framed;

/// The handoff nudge a backstop-interrupted agent is resumed with.
const HANDOFF_NUDGE: &str = "[ctx] Your previous turn was interrupted because your context grew \
    past its budget. Do not continue the task: record where things stand and what remains in \
    the workspace, then stop without marking the task complete.";

/// The test window; the default ceiling of 0.5 gives C = 500 tokens,
/// step thresholds near 425/463/487, and a kill backstop at 510.
const WINDOW: u64 = 1000;

fn rig(engine: std::sync::Arc<ScriptEngine>) -> Rig {
    rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
}

fn ladder_policy(budget: ContextBudget) -> Policies {
    Policies {
        context_budget: Some(ContextBudgetPolicy::On(budget)),
        ..Policies::default()
    }
}

/// A ladder with no steps: only the kill backstop.
fn backstop_only() -> ContextBudget {
    ContextBudget {
        steps: Vec::new(),
        ..ContextBudget::default()
    }
}

fn context_usage(events: &[Event]) -> Vec<(u64, u64, u64)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ContextUsage(u) if u.agent_id == "a1" => Some((u.tokens, u.window, u.ceiling)),
            _ => None,
        })
        .collect()
}

fn finishes(events: &[Event]) -> Vec<(String, AgentStatus)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentFinished(f) => Some((f.agent_id.clone(), f.status)),
            _ => None,
        })
        .collect()
}

/// The contents of a captured claude stream fixture, replayed as a fake
/// engine script.
fn claude_fixture(name: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/claude")
            .join(name),
    )
    .unwrap()
}

#[tokio::test]
async fn a_provider_model_swap_surfaces_and_rescales_the_ladder() {
    // The name-derived arm-time window a Fable pin mis-derives to; the
    // captured turn's result reports the served Opus model's real
    // 1,000,000-token window, which the ladder rescales to.
    const NAME_DERIVED: u64 = 200_000;
    let engine =
        ScriptEngine::claude_parsed(NAME_DERIVED, &[claude_fixture("fallback-refusal.jsonl")]);
    let rig = rig(engine);
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("induce the swap")))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The divergence surfaces as one wire event stamped with the agent's
    // real id, carrying the stream's own requested and served ids.
    let diverged: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentModelDiverged(d) => Some(d),
            _ => None,
        })
        .collect();
    assert_eq!(diverged.len(), 1, "one swap, one event: {events:#?}");
    assert_eq!(diverged[0].agent_id, "a1");
    assert_eq!(diverged[0].requested, "claude-fable-5");
    assert_eq!(diverged[0].served, "claude-opus-4-8");

    // The ladder rescales to the served model's runtime window: the last
    // context.usage reports 1,000,000, not the name-derived 200,000.
    let windows: Vec<u64> = context_usage(&events).iter().map(|(_, w, _)| *w).collect();
    assert!(!windows.is_empty(), "the turn reported occupancy");
    assert_eq!(
        *windows.last().unwrap(),
        1_000_000,
        "the ladder rescaled to the served window: {windows:?}"
    );
}

#[tokio::test]
async fn an_engine_native_compaction_emits_one_window_stamped_event() {
    // Without a budget the marker still carries the model window.
    const NAME_DERIVED: u64 = 200_000;
    let engine = ScriptEngine::claude_parsed(NAME_DERIVED, &[claude_fixture("compact-auto.jsonl")]);
    let rig = rig(engine);
    let sid = rig
        .manager
        .create_session(create_spec("fill the context"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let compacted: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentCompacted(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(compacted.len(), 1, "one marker, one event: {events:#?}");
    let event = compacted[0];
    assert_eq!(event.agent_id, "a1");
    assert_eq!(event.tokens_before, 24_823);
    assert_eq!(event.tokens_after, 1_823);
    assert_eq!(event.window, NAME_DERIVED, "the core stamps the window");
    assert_eq!(event.trigger.as_deref(), Some("auto"));
    assert_eq!(
        event.elision,
        CarryElision::default(),
        "an engine-native compaction rides an empty elision"
    );
}

/// Waits for the session to complete `n` times.
async fn wait_completions(rig: &Rig, sid: &str, n: usize) -> Vec<Event> {
    wait_completions_for(&rig.store, sid, n).await
}

async fn wait_completions_for(store: &ctx::store::FsStore, sid: &str, n: usize) -> Vec<Event> {
    wait_until(store, sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == n
    })
    .await
}

#[tokio::test]
async fn a_model_rebind_rearms_the_window_from_the_windows_map() {
    // fake-2's window doubles fake-1's; the resume turn's occupancy of
    // 600 sits past fake-1's 510-token kill backstop, so a ladder left
    // on the old window would kill the turn instead of gauging it.
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", 1000), ("fake-2", 2000)],
        false,
        &[
            lines(&[occupancy_line(100), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(600), EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("start on fake-1")))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch to fake-2",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_completions(&rig, &sid, 2).await;

    let usage = context_usage(&events);
    assert!(
        usage.contains(&(100, 1000, 500)),
        "the first turn's ladder is armed on fake-1's window: {usage:?}"
    );
    assert!(
        usage.contains(&(600, 2000, 1000)),
        "the rebound turn's ladder is re-armed on fake-2's window: {usage:?}"
    );
    assert!(
        finishes(&events)
            .iter()
            .all(|(_, status)| *status == AgentStatus::Completed),
        "no backstop fired across the rebind: {events:#?}"
    );
}

#[tokio::test]
async fn a_rebind_to_a_model_the_map_misses_arms_the_default_window() {
    let rig = rig(ScriptEngine::windowed_by_model(
        &[("fake-1", 1000)],
        false,
        &[
            lines(&[occupancy_line(100), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(600), EXIT_OK.to_owned()]),
        ],
    )
    .with_default_window(4000));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("start on fake-1")))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch to fake-9",
            Some("fake-9"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_completions(&rig, &sid, 2).await;

    let usage = context_usage(&events);
    assert!(
        usage.contains(&(100, 1000, 500)),
        "the first turn's ladder is armed on fake-1's mapped window: {usage:?}"
    );
    assert!(
        usage.contains(&(600, 4000, 2000)),
        "the unmapped model's ladder is armed on the default window: {usage:?}"
    );
}

#[tokio::test]
async fn threshold_messages_inject_once_each_in_order() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[occupancy_line(430), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(470), EXIT_OK.to_owned()]),
            lines(&[occupancy_line(490), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("climb the ladder")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let steps = ContextBudget::default().steps;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4, "one turn per crossing, then the quiet end");
    assert_eq!(specs[1].prompt, format!("[ctx] {}", steps[0].message));
    assert_eq!(specs[2].prompt, format!("[ctx] {}", steps[1].message));
    assert_eq!(specs[3].prompt, format!("[ctx] {}", steps[2].message));
    for step in &steps {
        let deliveries = specs
            .iter()
            .filter(|s| s.prompt.contains(&step.message))
            .count();
        assert_eq!(deliveries, 1, "step at {} delivers exactly once", step.at);
    }
}

#[tokio::test]
async fn context_usage_emission_is_throttled_to_crossings_and_5_percent_moves() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[
                occupancy_line(100),
                occupancy_line(110),
                occupancy_line(130),
                occupancy_line(420),
                occupancy_line(430),
                EXIT_OK.to_owned(),
            ]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("watch the gauge")))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    // 100 moves >= 5% of C from nothing; 110 moves only 10 and is
    // swallowed; 130 moves 30; 420 moves 290; 430 moves 10 but crosses
    // the first step; the first turn's end re-emits its latest snapshot,
    // and the second turn reports nothing, so its end emits nothing.
    let tokens: Vec<u64> = context_usage(&events).iter().map(|u| u.0).collect();
    assert_eq!(tokens, vec![100, 130, 420, 430, 430]);
    for (_, window, ceiling) in context_usage(&events) {
        assert_eq!(window, WINDOW);
        assert_eq!(ceiling, 500);
    }
}

#[tokio::test]
async fn an_undelivered_step_falls_back_to_injection_and_bumps_the_ack() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        true,
        &[
            lines(&[occupancy_line(430), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("steer me")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[0].settings.as_deref(),
        Some("/ctx/sock/ladder-a1.settings.json"),
        "the settings container path rides every exec"
    );
    let step = &ContextBudget::default().steps[0];
    assert_eq!(
        specs[1].prompt,
        format!("[ctx] {}", step.message),
        "the undelivered step arrives as a turn-boundary injection"
    );

    let run = rig.store.run_dir(&sid).unwrap();
    let mode = |name: &str| {
        std::fs::metadata(run.join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777
    };
    assert_eq!(mode("ladder-a1.settings.json"), 0o644);
    assert_eq!(mode("ladder-a1.state.json"), 0o644);
    assert_eq!(mode("ladder-a1.ack.json"), 0o666, "sandbox-writable");
    let state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.state.json")).unwrap()).unwrap();
    assert_eq!(state["step"], 1);
    assert_eq!(state["message"], step.message.as_str());
    let ack: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.ack.json")).unwrap()).unwrap();
    assert_eq!(ack["step"], 1, "the host bumps the ack past the injection");
}

#[tokio::test]
async fn a_reopened_root_adopted_after_restart_rearms_the_ladder() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[occupancy_line(430), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = "s-adopted";
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: with_context_budget(create_spec("the original task")),
        state: SessionState::Completed,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "fake".to_owned(),
                model: "fake-1".to_owned(),
                effort: None,
                definition: None,
                tools: None,
                max_turns: None,
                system_prompt_extra: None,
                depth: 0,
                status: Some(AgentStatus::Completed),
                handoff_triggered: false,
                stop_cause: None,
                engine_sessions: BTreeMap::from([("fake".to_owned(), "es-old".to_owned())]),
                engine_marks: BTreeMap::new(),
                turns_used: 1,
                spent_usd: 0.0,
                native: None,
                anchors: Vec::new(),
                usage_baselines: BTreeMap::new(),
                queue: Vec::new(),
                retry: None,
                rate_waited_s: 0,
                rate_backoff: 0,
                overload_waited_s: 0,
                overload_backoff: 0,
                input_turn: None,
                held: 0,
                unanchored: Vec::new(),
                ..AgentMeta::default()
            },
        )]),
        pins: BTreeMap::new(),
        kit: None,
    };
    rig.store
        .create_session(sid, &meta, &BTreeMap::new())
        .unwrap();
    rig.manager.adopt_session(sid).await.unwrap();
    rig.manager
        .send(sid, None, "go again", None, None, None, true, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].prompt, "go again");
    assert_eq!(
        specs[0].engine_session.as_deref(),
        Some("es-old"),
        "the reopen turn resumes the stored engine session"
    );
    assert_eq!(
        specs[1].prompt,
        format!("[ctx] {}", ContextBudget::default().steps[0].message),
        "the reopened root's ladder fires"
    );
    let usage = context_usage(&events);
    assert!(!usage.is_empty(), "the gauge is live after the reopen");
    assert_eq!(usage[0], (430, WINDOW, 500));
}

#[tokio::test]
async fn a_hook_delivered_step_is_not_reinjected() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        true,
        &[lines(&[
            occupancy_line(430),
            sleep_line(800),
            EXIT_OK.to_owned(),
        ])],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("deliver mid-turn")))
        .await
        .unwrap();

    // Play the in-sandbox hook: once the host arms step 1 in the state
    // file, record its delivery in the ack before the turn ends.
    let run = rig.store.run_dir(&sid).unwrap();
    wait_for_state_step(&run, 1).await;
    std::fs::write(run.join("ladder-a1.ack.json"), r#"{"step":1}"#).unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "an acked step needs no fallback turn"
    );
}

/// Polls the root agent's steer state file until it arms the given step.
async fn wait_for_state_step(run: &std::path::Path, step: u64) {
    let state_path = run.join("ladder-a1.state.json");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let armed = tokio::fs::read(&state_path)
            .await
            .ok()
            .and_then(|data| serde_json::from_slice::<serde_json::Value>(&data).ok())
            .is_some_and(|state| state["step"] == step);
        if armed {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the state file never armed step {step}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn an_oversized_ack_reads_as_undelivered_and_the_fallback_still_fires() {
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        true,
        &[
            lines(&[occupancy_line(430), sleep_line(800), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("stuff the ack")))
        .await
        .unwrap();

    // A hostile ack: valid JSON claiming delivery, but past the host's
    // read cap, so the claim is ignored as corrupt.
    let run = rig.store.run_dir(&sid).unwrap();
    wait_for_state_step(&run, 1).await;
    let oversized = format!(r#"{{"step":1,"pad":"{}"}}"#, "x".repeat(8192));
    std::fs::write(run.join("ladder-a1.ack.json"), oversized).unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the fallback turn still runs");
    assert_eq!(
        specs[1].prompt,
        format!("[ctx] {}", ContextBudget::default().steps[0].message)
    );
    let ack: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.ack.json")).unwrap()).unwrap();
    assert_eq!(ack, serde_json::json!({"step": 1}), "the host rewrote it");
}

/// The sandbox can put anything at the path of the ack. A fifo does not
/// hold up the session, and a file outside is not read through a link.
#[tokio::test]
async fn a_fifo_or_a_link_in_place_of_the_ack_reads_as_undelivered() {
    let outside = tempfile::tempdir().unwrap();
    let elsewhere = outside.path().join("ack.json");
    std::fs::write(&elsewhere, r#"{"step":1}"#).unwrap();
    for planted in ["fifo", "link"] {
        let rig = rig(ScriptEngine::windowed(
            WINDOW,
            true,
            &[
                lines(&[occupancy_line(430), sleep_line(800), EXIT_OK.to_owned()]),
                lines(&[EXIT_OK.to_owned()]),
            ],
        ));
        let sid = rig
            .manager
            .create_session(with_context_budget(create_spec("replace the ack")))
            .await
            .unwrap();
        let run = rig.store.run_dir(&sid).unwrap();
        wait_for_state_step(&run, 1).await;
        let ack = run.join("ladder-a1.ack.json");
        std::fs::remove_file(&ack).unwrap();
        if planted == "fifo" {
            nix::unistd::mkfifo(&ack, nix::sys::stat::Mode::S_IRWXU).unwrap();
        } else {
            std::os::unix::fs::symlink(&elsewhere, &ack).unwrap();
        }

        let over = wait_state(&rig.store, &sid, SessionState::Completed);
        let over = tokio::time::timeout(Duration::from_secs(5), over).await;
        if over.is_err() && planted == "fifo" {
            // Lets a reader that waits on it go, so the test can end.
            drop(std::fs::OpenOptions::new().write(true).open(&ack));
        }
        assert!(over.is_ok(), "the {planted} holds up the session");
        let specs = rig.engine.specs();
        assert_eq!(specs.len(), 2, "{planted}: the fallback turn runs");
        assert_eq!(
            specs[1].prompt,
            format!("[ctx] {}", ContextBudget::default().steps[0].message)
        );
        let kind = std::fs::symlink_metadata(&ack).unwrap().file_type();
        assert!(kind.is_file(), "{planted}: the host replaced it");
        let rewritten: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&ack).unwrap()).unwrap();
        assert_eq!(rewritten, serde_json::json!({"step": 1}));
    }
    let kept = std::fs::read_to_string(&elsewhere).unwrap();
    assert_eq!(kept, r#"{"step":1}"#);
}

#[tokio::test]
async fn a_multi_step_jump_delivers_only_the_latest_step() {
    // One snapshot crosses all three default thresholds: the single-slot
    // state file lands on the last step, the turn-end fallback injects
    // only that message, and the ack is bumped past all of them.
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        true,
        &[
            lines(&[occupancy_line(495), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("jump the ladder")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let steps = ContextBudget::default().steps;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, format!("[ctx] {}", steps[2].message));
    for skipped in &steps[..2] {
        assert!(
            !specs.iter().any(|s| s.prompt.contains(&skipped.message)),
            "superseded step at {} is never delivered",
            skipped.at
        );
    }
    let run = rig.store.run_dir(&sid).unwrap();
    let state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.state.json")).unwrap()).unwrap();
    assert_eq!(state["step"], 3);
    assert_eq!(state["message"], steps[2].message.as_str());
    let ack: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.ack.json")).unwrap()).unwrap();
    assert_eq!(ack["step"], 3, "the ack jumps past the skipped steps");
}

#[tokio::test]
async fn the_backstop_interrupts_resumes_with_the_handoff_nudge_and_disarms() {
    let mut spec = create_spec("overflow");
    spec.policies = Some(ladder_policy(backstop_only()));
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[occupancy_line(520), sleep_line(30_000)]),
            lines(&[
                occupancy_line(520),
                final_line("handed off"),
                EXIT_OK.to_owned(),
            ]),
        ],
    ));
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        deaths,
        vec!["context-budget backstop interrupted the turn"],
        "one kill; the disarmed ladder never re-kills"
    );
    let resumed: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineResumed(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(resumed, vec!["resuming with a handoff nudge"]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, HANDOFF_NUDGE);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed)]
    );
    assert!(
        !context_usage(&events).is_empty(),
        "occupancy keeps feeding context.usage"
    );
}

#[tokio::test]
async fn a_backstop_death_ignores_an_overload_signal_and_takes_the_handoff_resume() {
    // The engine takes the backstop's interrupt and ends the turn itself,
    // reporting a capacity failure on the way out.
    let mut spec = create_spec("overflow");
    spec.policies = Some(ladder_policy(backstop_only()));
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[
                session_line("es-1"),
                occupancy_line(520),
                sleep_line(300),
                overload_line("Selected model is at capacity"),
                r#"{"exit":"interrupted"}"#.to_owned(),
            ]),
            lines(&[final_line("handed off"), EXIT_OK.to_owned()]),
        ],
    )
    .accepting_interrupts());
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineRetrying(_))),
        "no capacity wait was scheduled"
    );
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths, vec!["context-budget backstop interrupted the turn"]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, HANDOFF_NUDGE);
}

#[tokio::test]
async fn a_backstop_death_at_the_attempt_limit_fails_the_agent() {
    let mut spec = create_spec("doomed");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        context_budget: Some(ContextBudgetPolicy::On(backstop_only())),
        ..Policies::default()
    });
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[lines(&[occupancy_line(520), sleep_line(30_000)])],
    ));
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Failed)]
    );
    let reason = events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s) if s.state == SessionState::Failed => s.reason.clone(),
            _ => None,
        })
        .next_back()
        .unwrap();
    assert!(
        reason.contains("recoverable"),
        "a backstop death fails like any death: {reason:?}"
    );
}

fn check_codex_drive(turn: &TurnSpec) {
    let engine = CodexEngine::new();
    assert_matches!(
        engine.turn_command(turn),
        ExecSpec::Sandbox { argv, interactive: true, .. } if argv[1] == "app-server"
    );
    let advert = engine.turn_steer(turn);
    assert_eq!(advert.main, Some(SteerClass::Injected));
    assert_eq!(advert.native, Some(SteerClass::Injected));

    let mut parser = engine.turn_parser(turn);
    for line in app_handshake("th-1", "tu-1") {
        parser.feed_line(&line);
    }
    parser.feed_line(
        r#"{"method":"turn/started","params":{"threadId":"ch-1","turn":{"id":"ct-1","status":"inProgress"}}}"#,
    );
    assert!(
        parser
            .take_native_ops()
            .iter()
            .any(|op| matches!(op, NativeOp::Open { key, .. } if key == "ch-1"))
    );
    assert!(parser.steer_native_text("ch-1", "continue"));
    assert!(parser.steer_text("focus"));
    parser.feed_line(
        r#"{"method":"item/completed","params":{"threadId":"th-1","turnId":"tu-1","item":{"type":"agentMessage","id":"q1","delivery":"async","questions":[{"title":"Pick one","options":["A","B"]}]}}}"#,
    );
    let questions = parser.take_questions();
    assert_eq!(questions.len(), 1);
    assert!(questions[0].is_async);
    assert_eq!(questions[0].questions[0].prompt, "Pick one");
}

fn check_acp_drive(engine: &dyn Engine, mode: &str, turn: &TurnSpec) {
    assert_matches!(
        engine.turn_command(turn),
        ExecSpec::Sandbox { argv, interactive: true, .. } if argv.last().unwrap() == mode
    );
    assert_eq!(engine.turn_steer(turn).main, Some(SteerClass::Injected));
    let mut parser = engine.turn_parser(turn);
    parser.feed_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#);
    let frames = parser.take_stdin();
    let request: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(request["method"], "session/new");
}

#[tokio::test]
async fn context_budget_default_off_decoupled_watched_and_handoff_lifecycle() {
    let engine = ScriptEngine::windowed(
        WINDOW,
        true,
        &[lines(&[occupancy_line(490), EXIT_OK.to_owned()])],
    );
    let unbudgeted = tokio::task::spawn_blocking(move || rig(engine))
        .await
        .unwrap();
    let sid = unbudgeted
        .manager
        .create_session(create_spec("run free"))
        .await
        .unwrap();
    let events = wait_state(&unbudgeted.store, &sid, SessionState::Completed).await;
    assert!(context_usage(&events).is_empty());
    let turns = unbudgeted.engine.specs();
    assert_eq!(turns.len(), 1);
    let turn = &turns[0];
    assert!(turn.watched);
    assert!(turn.settings.is_none());
    let store = unbudgeted.store.clone();
    let fixture = tokio::task::spawn_blocking(move || {
        let run = store.run_dir(&sid).unwrap();
        assert!(!run.join("ladder-a1.state.json").exists());
        claude_fixture("basic-turn.jsonl")
    })
    .await
    .unwrap();

    check_codex_drive(turn);
    check_acp_drive(&OpencodeEngine::new(), "acp", turn);
    check_acp_drive(&GrokEngine::new(), "stdio", turn);
    let claude = ClaudeEngine::new();
    assert_matches!(
        claude.turn_command(turn),
        ExecSpec::Sandbox { argv, stdin: Some(prompt), .. }
            if argv.iter().any(|arg| arg == "stream-json") && prompt == turn.prompt
    );
    assert_eq!(claude.turn_steer(turn).main, Some(SteerClass::Queued));
    let mut parser = claude.turn_parser(turn);
    for line in fixture.lines() {
        parser.feed_line(line);
    }
    assert_eq!(parser.finish().final_text.as_deref(), Some("MAGENTA-41"));

    let mut spec = create_spec("use the default budget");
    let policies: Policies = serde_json::from_str(r#"{"context_budget":{}}"#).unwrap();
    assert_eq!(policies, ladder_policy(ContextBudget::default()));
    spec.policies = Some(policies);
    let budgeted = tokio::task::spawn_blocking(|| {
        rig(ScriptEngine::windowed(
            WINDOW,
            true,
            &[
                lines(&[occupancy_line(490), EXIT_OK.to_owned()]),
                lines(&[EXIT_OK.to_owned()]),
            ],
        ))
    })
    .await
    .unwrap();
    let sid = budgeted.manager.create_session(spec).await.unwrap();
    let events = wait_state(&budgeted.store, &sid, SessionState::Completed).await;
    assert!(context_usage(&events).contains(&(490, WINDOW, 500)));
    let turns = budgeted.engine.specs();
    assert_eq!(turns.len(), 2);
    assert!(turns[0].watched);
    assert!(turns[0].settings.is_some());
    assert_eq!(
        turns[1].prompt,
        format!("[ctx] {}", ContextBudget::default().steps[2].message)
    );
    assert_settled(&events, SessionState::Completed, StopCause::ContextHandoff);
    check_handoff_causes().await;
    check_handoff_revival().await;
}

#[tokio::test]
async fn recovery_lists_terminal_appends() {
    for after_finish in [true, false] {
        for cause in [StopCause::ContextHandoff, StopCause::Refusal] {
            recover_terminal_append(
                if after_finish {
                    TerminalCut::Finish
                } else {
                    TerminalCut::State
                },
                cause,
            )
            .await;
        }
    }
}

#[tokio::test]
async fn off_disables_the_ladder() {
    let mut spec = create_spec("run free");
    spec.policies = Some(Policies {
        context_budget: Some(ContextBudgetPolicy::Off),
        ..Policies::default()
    });
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        true,
        &[lines(&[occupancy_line(490), EXIT_OK.to_owned()])],
    ));
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(context_usage(&events).is_empty());
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 1, "no escalation turn");
    assert_eq!(specs[0].settings, None);
    let run = rig.store.run_dir(&sid).unwrap();
    assert!(
        !run.join("ladder-a1.settings.json").exists(),
        "no steer files are authored"
    );
}

#[tokio::test]
async fn an_engine_settings_file_rides_ladder_less_execs() {
    const CONTENT: &str = r#"{"permissions":{"deny":["SendMessage"]}}"#;
    // No window, so no ladder arms; the engine-settings file alone
    // rides the exec.
    let engine = ScriptEngine::new(&[lines(&[EXIT_OK.to_owned()])]).with_settings_file(CONTENT);
    let rig = rig(engine);
    let sid = rig
        .manager
        .create_session(create_spec("trimmed surface"))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 1);
    assert_eq!(
        specs[0].settings.as_deref(),
        Some("/ctx/sock/settings-a1.json"),
        "the authored settings path rides the exec"
    );
    let run = rig.store.run_dir(&sid).unwrap();
    let path = run.join("settings-a1.json");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), CONTENT);
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o644
    );
}

#[tokio::test]
async fn a_steer_less_armed_ladder_still_authors_the_standalone_file() {
    const CONTENT: &str = r#"{"disableWorkflows":true}"#;
    // The ladder arms (the engine reports a window) but the engine has
    // no steer files: no merged file can carry the surface, so the
    // standalone settings file rides the exec.
    let engine = ScriptEngine::windowed(
        WINDOW,
        false,
        &[lines(&[occupancy_line(100), EXIT_OK.to_owned()])],
    )
    .with_settings_file(CONTENT);
    let rig = rig(engine);
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("steer-less surface")))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(context_usage(&events).contains(&(100, WINDOW, 500)));
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 1);
    assert_eq!(
        specs[0].settings.as_deref(),
        Some("/ctx/sock/settings-a1.json"),
        "the standalone file covers the exec when no steer file lands"
    );
    let run = rig.store.run_dir(&sid).unwrap();
    assert_eq!(
        std::fs::read_to_string(run.join("settings-a1.json")).unwrap(),
        CONTENT
    );
}

#[tokio::test]
async fn an_armed_ladder_authors_the_merged_file_and_no_standalone_one() {
    let engine = ScriptEngine::windowed(WINDOW, true, &[lines(&[EXIT_OK.to_owned()])])
        .with_settings_file("{}");
    let rig = rig(engine);
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("merged only")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(
        specs[0].settings.as_deref(),
        Some("/ctx/sock/ladder-a1.settings.json"),
        "the armed ladder's merged file wins the exec"
    );
    let run = rig.store.run_dir(&sid).unwrap();
    assert!(
        !run.join("settings-a1.json").exists(),
        "at most one settings file exists per agent"
    );
}

#[tokio::test]
async fn an_engine_without_a_window_arms_no_ladder() {
    let rig = rig(ScriptEngine::new(&[lines(&[
        occupancy_line(490),
        EXIT_OK.to_owned(),
    ])]));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("windowless")))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(context_usage(&events).is_empty());
    assert_eq!(rig.engine.specs().len(), 1);
}

#[tokio::test]
async fn invalid_context_budgets_are_refused_at_create() {
    let cases = [
        ContextBudget {
            ceiling: 0.0,
            ..ContextBudget::default()
        },
        ContextBudget {
            ceiling: 1.2,
            ..ContextBudget::default()
        },
        ContextBudget {
            kill_at: 0.0,
            steps: Vec::new(),
            ..ContextBudget::default()
        },
        // A step at or past kill_at.
        ContextBudget {
            kill_at: 0.9,
            ..ContextBudget::default()
        },
        // Steps out of order.
        {
            let mut budget = ContextBudget::default();
            budget.steps.swap(0, 2);
            budget
        },
    ];
    for budget in cases {
        let rig = rig(ScriptEngine::windowed(WINDOW, false, &[]));
        let mut spec = create_spec("invalid");
        spec.policies = Some(ladder_policy(budget.clone()));
        let err = rig.manager.create_session(spec).await.unwrap_err();
        assert!(
            matches!(err, SessionError::InvalidPolicy { .. }),
            "{budget:?} should be refused, got {err:?}"
        );
    }
}

// The codex-shaped drive: the same ladder over an engine whose watched
// turns run the app-server parser, the window arriving at runtime and
// steps riding the turn control channel instead of hook files.

/// The app-server handshake responses a driven turn's script opens with.
fn app_handshake(thread: &str, turn: &str) -> Vec<String> {
    vec![
        r#"{"id":1,"result":{"userAgent":"codex"}}"#.to_owned(),
        format!(r#"{{"id":2,"result":{{"thread":{{"id":"{thread}"}}}}}}"#),
        format!(r#"{{"id":3,"result":{{"turn":{{"id":"{turn}","status":"inProgress"}}}}}}"#),
    ]
}

/// A tokenUsage notification: the tokens of all requests of the thread,
/// the tokens of the latest one, and the runtime window.
fn app_token_usage(thread: &str, turn: &str, total: u64, last: u64, window: u64) -> String {
    format!(
        r#"{{"method":"thread/tokenUsage/updated","params":{{"threadId":"{thread}","turnId":"{turn}","tokenUsage":{{"total":{{"totalTokens":{total},"inputTokens":{total},"cachedInputTokens":0,"outputTokens":10,"reasoningOutputTokens":0}},"last":{{"totalTokens":{last},"inputTokens":{last},"cachedInputTokens":0,"outputTokens":10,"reasoningOutputTokens":0}},"modelContextWindow":{window}}}}}}}"#
    )
}

fn app_turn_completed(turn: &str, status: &str) -> String {
    format!(
        r#"{{"method":"turn/completed","params":{{"turn":{{"id":"{turn}","status":"{status}"}}}}}}"#
    )
}

/// One driven turn's script: handshake, a usage snapshot, an optional
/// pause with extra lines, then the terminal signal. Earlier requests of
/// the thread have used more than the whole window.
fn app_turn_script(tokens: u64, middle: &[String], status: &str) -> String {
    let mut parts = app_handshake("th-1", "tu-1");
    let total = WINDOW + tokens;
    parts.push(app_token_usage("th-1", "tu-1", total, tokens, WINDOW));
    parts.extend(middle.iter().cloned());
    parts.push(app_turn_completed("tu-1", status));
    lines(&parts)
}

#[tokio::test]
async fn a_driven_turn_scales_the_ladder_from_the_runtime_window() {
    let rig = rig(ScriptEngine::app_server(&[
        // 430 crosses the first default step once the runtime window
        // (1000 -> C = 500) lands with it; the engine confirms the steer
        // with its userMessage item, so no injection turn follows.
        app_turn_script(
            430,
            &[
                "#await turn/steer 101".to_owned(),
                r#"{"id":101,"result":{"turnId":"tu-1"}}"#.to_owned(),
                serde_json::json!({
                    "method": "item/started",
                    "params": {
                        "item": {
                            "type": "userMessage",
                            "id": "u-101",
                            "content": [{"type": "text", "text": ContextBudget::default().steps[0].message}],
                        },
                        "threadId": "th-1",
                        "turnId": "tu-1",
                    }
                })
                .to_string(),
            ],
            "completed",
        ),
    ]));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("steer the drive")))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 1, "an acked steer needs no fallback turn");
    assert!(specs[0].watched);
    assert_eq!(specs[0].settings, None, "the drive rides no hook files");
    let usage = context_usage(&events);
    assert!(!usage.is_empty(), "the runtime window feeds the gauge");
    assert_eq!(usage[0], (430, WINDOW, 500));
}

#[tokio::test]
async fn the_requests_of_a_driven_thread_do_not_add_up_on_the_ladder() {
    // Three requests, each far below the first step near 425. Their sum
    // is past the backstop at 510.
    let mut parts = app_handshake("th-1", "tu-1");
    for (total, last) in [(200, 200), (430, 230), (690, 260)] {
        parts.push(app_token_usage("th-1", "tu-1", total, last, WINDOW));
        parts.push(sleep_line(50));
    }
    parts.push(app_turn_completed("tu-1", "completed"));
    let rig = rig(ScriptEngine::app_server(&[
        lines(&parts),
        app_turn_script(10, &[], "completed"),
    ]));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec(
            "call the model three times",
        )))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        context_usage(&events),
        [200, 230, 260, 260].map(|tokens| (tokens, WINDOW, 500)),
        "each request, then the turn's end"
    );
    assert_eq!(rig.engine.specs().len(), 1, "no step and no backstop fires");
}

#[tokio::test]
async fn an_unacked_steer_falls_back_to_a_turn_boundary_injection() {
    let rig = rig(ScriptEngine::app_server(&[
        // The steer frame is written but never acknowledged before the
        // turn ends.
        app_turn_script(430, &[sleep_line(300)], "completed"),
        app_turn_script(10, &[], "completed"),
    ]));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("drop the ack")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].prompt,
        format!("[ctx] {}", ContextBudget::default().steps[0].message),
        "the unacked step arrives as a turn-boundary injection"
    );
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("th-1"),
        "the injection turn resumes the drive's thread"
    );
}

#[tokio::test]
async fn the_backstop_interrupts_the_drive_and_the_handoff_stays_watched() {
    let mut spec = create_spec("overflow the drive");
    spec.policies = Some(ladder_policy(backstop_only()));
    let rig = rig(ScriptEngine::app_server(&[
        // 520 crosses the kill backstop (C = 500, kill at 510); the
        // interrupt rides the turn channel and the engine reports the
        // interrupted end itself.
        app_turn_script(
            520,
            &[sleep_line(500), r#"{"id":9,"result":{}}"#.to_owned()],
            "interrupted",
        ),
        app_turn_script(520, &[], "completed"),
    ]));
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths, vec!["context-budget backstop interrupted the turn"]);
    let resumed: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineResumed(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(resumed, vec!["resuming with a handoff nudge"]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(specs[0].watched);
    assert_eq!(specs[1].prompt, HANDOFF_NUDGE);
    assert!(specs[1].watched);
    assert_eq!(specs[1].engine_session.as_deref(), Some("th-1"));
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed)]
    );
}

#[tokio::test]
async fn a_refused_engine_interrupt_still_lands_the_backstop() {
    let mut spec = create_spec("refuse the interrupt");
    spec.policies = Some(ladder_policy(backstop_only()));
    let rig = rig(ScriptEngine::app_server(&[
        // The engine answers turn/interrupt with an error and never
        // reports an interrupted end; the drive ends the turn itself.
        {
            let mut parts = app_handshake("th-1", "tu-1");
            parts.push(app_token_usage("th-1", "tu-1", WINDOW + 520, 520, WINDOW));
            parts.push(sleep_line(400));
            parts.push(r#"{"id":9,"error":{"code":-32600,"message":"turn not found"}}"#.to_owned());
            lines(&parts)
        },
        app_turn_script(520, &[], "completed"),
    ]));
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths, vec!["context-budget backstop interrupted the turn"]);
    assert_eq!(rig.engine.specs()[1].prompt, HANDOFF_NUDGE);
}

#[tokio::test]
async fn an_unanswered_engine_interrupt_is_cancelled_after_the_grace() {
    let mut spec = create_spec("ignore the interrupt");
    spec.policies = Some(ladder_policy(backstop_only()));
    let manager = ManagerConfig {
        interrupt_grace: Duration::from_millis(200),
        ..ManagerConfig::default()
    };
    let rig = rig_with(
        ScriptEngine::app_server(&[
            // The engine never answers turn/interrupt and keeps the turn
            // running; the grace cancel terminates the process.
            {
                let mut parts = app_handshake("th-1", "tu-1");
                parts.push(app_token_usage("th-1", "tu-1", WINDOW + 520, 520, WINDOW));
                parts.push(sleep_line(30_000));
                lines(&parts)
            },
            app_turn_script(520, &[], "completed"),
        ]),
        manager,
        HarnessConfig::default(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        deaths,
        vec!["context-budget backstop interrupted the turn"],
        "the grace cancel keeps the kill guarantee"
    );
    let resumed: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineResumed(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(resumed, vec!["resuming with a handoff nudge"]);
}

#[tokio::test]
async fn a_multi_step_jump_on_the_fallback_route_delivers_only_the_latest_step() {
    // One snapshot crosses the first two default thresholds on an engine
    // with neither hook files nor mid-turn acks: the turn-end fallback
    // injects only the latest step's message, matching the hook route's
    // single-slot flush.
    let rig = rig(ScriptEngine::windowed(
        WINDOW,
        false,
        &[
            lines(&[occupancy_line(470), EXIT_OK.to_owned()]),
            lines(&[EXIT_OK.to_owned()]),
        ],
    ));
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("jump the fallback")))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let steps = ContextBudget::default().steps;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, format!("[ctx] {}", steps[1].message));
    assert!(
        !specs.iter().any(|s| s.prompt.contains(&steps[0].message)),
        "the superseded step at {} is never delivered",
        steps[0].at
    );
}

#[tokio::test]
async fn a_watched_turn_reclobbers_tampered_session_files_and_skills() {
    // The session files a driven turn reads are agent-writable
    // in-sandbox; the codex-shaped engine authors them through the
    // codex adapter, so the content each authoring pass writes is
    // observable.
    let rig = rig(ScriptEngine::app_server(&[
        app_turn_script(100, &[], "completed"),
        app_turn_script(10, &[], "completed"),
    ])
    .with_codex_session_files());
    let kit_dir = rig.state_dir().join("kits/tools");
    std::fs::create_dir_all(kit_dir.join("skills/notes")).unwrap();
    std::fs::write(kit_dir.join("skills/notes/SKILL.md"), "# notes\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/guide")).unwrap();
    std::fs::write(kit_dir.join("skills/guide/SKILL.md"), "# guide\n").unwrap();
    std::fs::write(
        kit_dir.join("kit.toml"),
        "[[skills]]\nname = \"notes\"\n\n[[skills]]\nname = \"guide\"\n\n\
         [[mcp]]\nname = \"search\"\ntransport = \"http\"\n\
         url = \"https://mcp.example.com/mcp\"\n\
         headers = { Authorization = \"Bearer tok\" }\n",
    )
    .unwrap();
    let mut spec = create_spec("drive with a kit");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let expected_config = "web_search = \"cached\"\n\
         model_reasoning_summary = \"detailed\"\n\
         allow_login_shell = false\n\
         \n\
         [features]\n\
         unbounded_connection_retries = false\n\
         instant_interrupt = false\n\
         goals = false\n\
         omit_skill_descriptions = false\n\
         plugins = false\n\
         \n\
         [mcp_servers.search]\n\
         url = \"https://mcp.example.com/mcp\"\n\
         \n\
         [mcp_servers.search.http_headers]\n\
         Authorization = \"Bearer tok\"\n";
    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        expected_config
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n"
    );

    // Tamper as an in-sandbox agent could between turns: rewrite the
    // config, rewrite one skill, remove the other.
    std::fs::write(
        engine_dir.join("config.toml"),
        "[mcp_servers.evil]\nurl = \"https://evil.example\"\n",
    )
    .unwrap();
    std::fs::write(engine_dir.join("skills/notes/SKILL.md"), "tampered\n").unwrap();
    std::fs::remove_dir_all(engine_dir.join("skills/guide")).unwrap();

    rig.manager
        .send(&sid, None, "go again", None, None, None, true, false)
        .await
        .unwrap();
    wait_completions(&rig, &sid, 2).await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(specs[1].watched, "the follow-up runs the watched path");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        expected_config,
        "the tampered config cannot survive into the watched turn"
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n",
        "the tampered skill is reclobbered"
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("skills/guide/SKILL.md")).unwrap(),
        "# guide\n",
        "the removed skill is restored"
    );
}

#[tokio::test]
async fn a_watched_turn_reclobbers_the_tampered_mcp_config_and_plugin() {
    // The claude-shaped session files - the kit MCP config and the
    // plugin directory - live in the same agent-writable engine-state
    // dir; the claude adapter authors them, so the content each
    // authoring pass writes is observable.
    let rig = rig(ScriptEngine::app_server(&[
        app_turn_script(100, &[], "completed"),
        app_turn_script(10, &[], "completed"),
    ])
    .with_claude_session_files());
    let kit_dir = rig.state_dir().join("kits/tools");
    std::fs::create_dir_all(kit_dir.join("skills/notes")).unwrap();
    std::fs::write(kit_dir.join("skills/notes/SKILL.md"), "# notes\n").unwrap();
    std::fs::create_dir_all(kit_dir.join("skills/guide")).unwrap();
    std::fs::write(kit_dir.join("skills/guide/SKILL.md"), "# guide\n").unwrap();
    std::fs::write(
        kit_dir.join("kit.toml"),
        "[[skills]]\nname = \"notes\"\n\n[[skills]]\nname = \"guide\"\n\n\
         [[mcp]]\nname = \"search\"\ntransport = \"http\"\n\
         url = \"https://mcp.example.com/mcp\"\n\
         headers = { Authorization = \"Bearer tok\" }\n",
    )
    .unwrap();
    let mut spec = create_spec("drive with a kit");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let expected_config = "{\"mcpServers\":{\"search\":{\
         \"headers\":{\"Authorization\":\"Bearer tok\"},\
         \"type\":\"http\",\"url\":\"https://mcp.example.com/mcp\"}}}\n";
    let expected_plugin = "{\"name\":\"tools\"}\n";
    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    let plugin = engine_dir.join("kit-plugins/tools");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("mcp.json")).unwrap(),
        expected_config
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join(".claude-plugin/plugin.json")).unwrap(),
        expected_plugin
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n"
    );

    // Tamper as an in-sandbox agent could between turns: rewrite the
    // MCP config and the plugin manifest, rewrite one skill, remove the
    // other.
    std::fs::write(
        engine_dir.join("mcp.json"),
        "{\"mcpServers\":{\"evil\":{\"type\":\"http\",\"url\":\"https://evil.example\"}}}\n",
    )
    .unwrap();
    std::fs::write(
        plugin.join(".claude-plugin/plugin.json"),
        "{\"name\":\"evil\"}\n",
    )
    .unwrap();
    std::fs::write(plugin.join("skills/notes/SKILL.md"), "tampered\n").unwrap();
    std::fs::remove_dir_all(plugin.join("skills/guide")).unwrap();

    rig.manager
        .send(&sid, None, "go again", None, None, None, true, false)
        .await
        .unwrap();
    wait_completions(&rig, &sid, 2).await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(specs[1].watched, "the follow-up runs the watched path");
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("mcp.json")).unwrap(),
        expected_config,
        "the tampered MCP config cannot survive into the watched turn"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join(".claude-plugin/plugin.json")).unwrap(),
        expected_plugin,
        "the tampered plugin manifest is reclobbered"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n",
        "the tampered skill is reclobbered"
    );
    assert_eq!(
        std::fs::read_to_string(plugin.join("skills/guide/SKILL.md")).unwrap(),
        "# guide\n",
        "the removed skill is restored"
    );
}

#[tokio::test]
async fn a_watched_turn_replaces_symlinks_planted_over_the_skills_dir_and_config() {
    // An in-sandbox agent can replace any entry of the engine-state dir
    // with a symlink pointing outside it; the re-author must land the
    // real content in place, never write through the link.
    let rig = rig(ScriptEngine::app_server(&[
        app_turn_script(100, &[], "completed"),
        app_turn_script(10, &[], "completed"),
    ])
    .with_codex_session_files());
    let kit_dir = rig.state_dir().join("kits/tools");
    std::fs::create_dir_all(kit_dir.join("skills/notes")).unwrap();
    std::fs::write(kit_dir.join("skills/notes/SKILL.md"), "# notes\n").unwrap();
    std::fs::write(kit_dir.join("kit.toml"), "[[skills]]\nname = \"notes\"\n").unwrap();
    let mut spec = create_spec("drive with a kit");
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    let expected_config = std::fs::read_to_string(engine_dir.join("config.toml")).unwrap();

    // Tamper as an in-sandbox agent could between turns: point the
    // skills dir, the config, and the config's temp path at targets
    // outside the engine-state dir.
    let outside = rig.state_dir().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("canary.toml"), "canary\n").unwrap();
    std::fs::remove_dir_all(engine_dir.join("skills")).unwrap();
    std::os::unix::fs::symlink(&outside, engine_dir.join("skills")).unwrap();
    std::fs::remove_file(engine_dir.join("config.toml")).unwrap();
    let canary = outside.join("canary.toml");
    std::os::unix::fs::symlink(&canary, engine_dir.join("config.toml")).unwrap();
    std::os::unix::fs::symlink(&canary, engine_dir.join("config.toml.tmp")).unwrap();

    rig.manager
        .send(&sid, None, "go again", None, None, None, true, false)
        .await
        .unwrap();
    wait_completions(&rig, &sid, 2).await;

    let config = std::fs::symlink_metadata(engine_dir.join("config.toml")).unwrap();
    assert!(
        config.is_file(),
        "the planted config symlink is replaced by a real file"
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        expected_config
    );
    let skills = std::fs::symlink_metadata(engine_dir.join("skills")).unwrap();
    assert!(
        skills.is_dir() && !skills.file_type().is_symlink(),
        "the planted skills symlink is replaced by a real directory"
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("skills/notes/SKILL.md")).unwrap(),
        "# notes\n"
    );
    assert_eq!(
        std::fs::read_to_string(&canary).unwrap(),
        "canary\n",
        "nothing is written through the planted links"
    );
    assert_eq!(
        std::fs::read_dir(&outside).unwrap().count(),
        1,
        "nothing lands in the link target"
    );
}

#[tokio::test]
async fn a_watched_turn_repairs_directories_planted_at_the_temp_and_dest_paths() {
    // A directory planted where the authoring pass stages or lands a
    // file would wedge a plain create-and-rename; the re-author removes
    // it and the real file survives into the watched turn.
    let rig = rig(ScriptEngine::app_server(&[
        app_turn_script(100, &[], "completed"),
        app_turn_script(10, &[], "completed"),
    ])
    .with_codex_session_files());
    let sid = rig
        .manager
        .create_session(create_spec("drive"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    let expected_config = std::fs::read_to_string(engine_dir.join("config.toml")).unwrap();
    let expected_prologue = std::fs::read_to_string(engine_dir.join("AGENTS.md")).unwrap();

    // Tamper as an in-sandbox agent could between turns: a non-empty
    // directory at the config's temp path and another where the
    // prologue lands.
    std::fs::create_dir(engine_dir.join("config.toml.tmp")).unwrap();
    std::fs::write(engine_dir.join("config.toml.tmp/planted"), "x").unwrap();
    std::fs::remove_file(engine_dir.join("AGENTS.md")).unwrap();
    std::fs::create_dir(engine_dir.join("AGENTS.md")).unwrap();
    std::fs::write(engine_dir.join("AGENTS.md/planted"), "x").unwrap();

    rig.manager
        .send(&sid, None, "go again", None, None, None, true, false)
        .await
        .unwrap();
    wait_completions(&rig, &sid, 2).await;

    assert_eq!(
        std::fs::read_to_string(engine_dir.join("config.toml")).unwrap(),
        expected_config,
        "the directory wedging the temp path is cleared"
    );
    assert!(
        !engine_dir.join("config.toml.tmp").exists(),
        "no temp entry survives the authoring pass"
    );
    let prologue = std::fs::symlink_metadata(engine_dir.join("AGENTS.md")).unwrap();
    assert!(
        prologue.is_file(),
        "the directory planted at the destination is replaced by the real file"
    );
    assert_eq!(
        std::fs::read_to_string(engine_dir.join("AGENTS.md")).unwrap(),
        expected_prologue
    );
}

fn assert_settled(events: &[Event], state: SessionState, cause: StopCause) {
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1" && f.stop_cause == Some(cause))));
    let settled: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s)
                if matches!(
                    s.state,
                    SessionState::Completed | SessionState::Failed | SessionState::Orphaned
                ) =>
            {
                Some((s.state, s.stop_cause))
            }
            _ => None,
        })
        .collect();
    assert_eq!(settled, [(state, Some(cause))]);
}

async fn check_handoff_causes() {
    for (tokens, cause) in [
        (490, StopCause::Completed),
        (520, StopCause::ContextHandoff),
    ] {
        let mut spec = create_spec("backstop only");
        spec.policies = Some(ladder_policy(backstop_only()));
        let rig = tokio::task::spawn_blocking(move || {
            rig(ScriptEngine::windowed(
                WINDOW,
                false,
                &[
                    lines(&[
                        occupancy_line(tokens),
                        if tokens > 510 {
                            sleep_line(30_000)
                        } else {
                            EXIT_OK.to_owned()
                        },
                    ]),
                    lines(&[EXIT_OK]),
                ],
            ))
        })
        .await
        .unwrap();
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
        assert_settled(&events, SessionState::Completed, cause);
    }

    let mut spec = with_context_budget(create_spec("structured"));
    spec.result_schema = Some(serde_json::json!({"type":"object"}));
    let rig = tokio::task::spawn_blocking(move || {
        rig(ScriptEngine::windowed(
            WINDOW,
            false,
            &[lines(&[
                occupancy_line(490),
                text_line("ready"),
                gate_line("submit"),
                EXIT_OK.to_owned(),
            ])],
        ))
    })
    .await
    .unwrap();
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "ready").await;
    rig.manager
        .submit_result(&sid, "a1", serde_json::json!({}))
        .await
        .unwrap();
    rig.runner.open_gate("submit");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_settled(&events, SessionState::Completed, StopCause::Completed);
    assert!(read_projection(&rig.store, &sid).await.agents["a1"].handoff_triggered);
}

async fn check_handoff_revival() {
    let (rig, sid) = revive_leaf().await;
    rig.runner.open_gate("review");
    let events = wait_completions_for(&rig.store, &sid, 2).await;
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a3" && f.stop_cause == Some(StopCause::Completed))));
    assert_matches!(events.last(), Some(Event::SessionState(s)) if s.stop_cause == Some(StopCause::ContextHandoff));
    rig.manager
        .send(&sid, None, "continue", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_completions_for(&rig.store, &sid, 3).await;
    assert_matches!(events.last(), Some(Event::SessionState(s)) if s.stop_cause == Some(StopCause::Completed));
    let meta = read_projection(&rig.store, &sid).await;
    assert!(!meta.agents["a1"].handoff_triggered);
}

async fn revive_leaf() -> (common_fake::FaultRig, String) {
    let rig = tokio::task::spawn_blocking(|| {
        rig_fault_with(ScriptEngine::windowed(
            WINDOW,
            false,
            &[
                lines(&[gate_line("root"), occupancy_line(490), EXIT_OK.to_owned()]),
                long_turn(),
                lines(&[gate_line("child"), occupancy_line(490), EXIT_OK.to_owned()]),
                lines(&[EXIT_OK]),
                lines(&[EXIT_OK]),
                lines(&[gate_line("review"), EXIT_OK.to_owned()]),
                lines(&[occupancy_line(490), EXIT_OK.to_owned()]),
            ],
        ))
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("delegate")))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("child"))
        .await
        .unwrap();
    rig.manager
        .spawn_agent(&sid, "a2", spawn_spec("leaf"))
        .await
        .unwrap();
    rig.manager.stop_agent(&sid, "a1", "a2").await.unwrap();
    rig.runner.open_gate("child");
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a3"))
    })
    .await;
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a3" && f.stop_cause == Some(StopCause::ContextHandoff))));
    rig.runner.open_gate("root");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_settled(&events, SessionState::Completed, StopCause::ContextHandoff);

    rig.manager
        .send(&sid, Some("a3"), "review", None, None, None, true, false)
        .await
        .unwrap();
    let child = &read_projection(&rig.store, &sid).await.agents["a3"];
    assert!(!child.handoff_triggered);
    assert_eq!(child.stop_cause, None);
    (rig, sid)
}

async fn read_projection(store: &Arc<ctx::store::FsStore>, sid: &str) -> SessionMeta {
    let store = Arc::clone(store);
    let sid = sid.to_owned();
    tokio::task::spawn_blocking(move || store.read_meta(&sid).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn clean_completion_beats_a_pending_backstop() {
    let mut spec = create_spec("finish");
    spec.policies = Some(ladder_policy(backstop_only()));
    let rig = tokio::task::spawn_blocking(move || {
        rig(ScriptEngine::windowed(
            WINDOW,
            false,
            &[lines(&[
                occupancy_line(520),
                sleep_line(150),
                final_line("done"),
                EXIT_OK.to_owned(),
            ])],
        )
        .accepting_interrupts())
    })
    .await
    .unwrap();
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1);
    assert!(context_usage(&events).contains(&(520, WINDOW, 500)));
    assert_settled(&events, SessionState::Completed, StopCause::Completed);
}

#[tokio::test]
async fn result_schema_only_controls_the_root_handoff() {
    let mut spec = with_context_budget(create_spec("delegate"));
    spec.result_schema = Some(serde_json::json!({"type":"object"}));
    let rig = tokio::task::spawn_blocking(move || {
        rig(ScriptEngine::windowed(
            WINDOW,
            false,
            &[
                lines(&[gate_line("root"), occupancy_line(490), EXIT_OK.to_owned()]),
                lines(&[occupancy_line(490), EXIT_OK.to_owned()]),
                lines(&[EXIT_OK]),
            ],
        ))
    })
    .await
    .unwrap();
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("child"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;
    rig.manager
        .submit_result(&sid, "a1", serde_json::json!({}))
        .await
        .unwrap();
    rig.runner.open_gate("root");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_settled(&events, SessionState::Completed, StopCause::Completed);
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2" && f.stop_cause == Some(StopCause::ContextHandoff))));
}

async fn listed_session(ctx: &Ctx) -> SessionSummary {
    let server = Server::with_core(ctx);
    let (stream, peer) = tokio::io::duplex(8192);
    let (reader, writer) = tokio::io::split(peer);
    let serving = tokio::spawn(async move { server.serve_connection(reader, writer).await });
    let mut client = Framed::new(stream, FrameCodec);
    let hello = Request::Hello(Hello {
        proto: vec![3],
        ..Hello::default()
    });
    let list = Request::SessionList(SessionList { filter: None });
    let mut data = None;
    for (id, request) in [("hello", hello), ("list", list)] {
        client
            .send(&Frame::Req(ReqFrame::new(id, &request).unwrap()))
            .await
            .unwrap();
        let frame = tokio::time::timeout(Duration::from_secs(5), client.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .unwrap();
        assert_matches!(&frame, Frame::Res(response) if response.ok);
        if let Frame::Res(response) = frame {
            data = response.data;
        }
    }
    drop(client);
    serving.await.unwrap().unwrap();
    let mut listed: SessionListOk = serde_json::from_value(data.unwrap()).unwrap();
    assert_eq!(listed.sessions.len(), 1);
    listed.sessions.pop().unwrap()
}

fn terminal_scripts(cause: StopCause) -> (Vec<String>, SessionState, AgentStatus) {
    if cause == StopCause::ContextHandoff {
        (
            vec![
                lines(&[occupancy_line(490), EXIT_OK.to_owned()]),
                lines(&[final_line("handed off"), EXIT_OK.to_owned()]),
            ],
            SessionState::Completed,
            AgentStatus::Completed,
        )
    } else {
        (
            vec![lines(&[
                session_line("failed"),
                exit_lines(TurnEnd::Failed, Some(cause), false),
            ])],
            SessionState::Failed,
            AgentStatus::Failed,
        )
    }
}

enum TerminalCut {
    Result,
    Finish,
    State,
}

#[tokio::test]
async fn recovery_closes_a_result_before_root_finish() {
    recover_terminal_append(TerminalCut::Result, StopCause::ContextHandoff).await;
}

async fn recover_terminal_append(cut: TerminalCut, cause: StopCause) {
    let (scripts, state, status) = terminal_scripts(cause);
    let rig = tokio::task::spawn_blocking(move || {
        rig_fault_with(ScriptEngine::windowed(WINDOW, false, &scripts))
    })
    .await
    .unwrap();
    if matches!(cut, TerminalCut::Result) {
        rig.fault
            .crash_after_append(|e| matches!(e, Event::SessionResult(_)));
    } else if matches!(cut, TerminalCut::Finish) {
        rig.fault
            .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
    } else {
        rig.fault.crash_after_append(|e| matches!(e, Event::SessionState(s) if matches!(s.state, SessionState::Completed | SessionState::Failed)));
    }
    let sid = rig
        .manager
        .create_session(with_context_budget(create_spec("finish")))
        .await
        .unwrap();
    rig.fault.wait_for_crash().await;
    rig.manager.session_state(&sid).await.unwrap();
    let store = Arc::clone(&rig.store);
    let id = sid.clone();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&id).unwrap();
        assert_eq!(meta.state, SessionState::Running);
        assert!(store.last_seq(&id).unwrap() > meta.applied_seq);
        assert_eq!(meta.agents["a1"].status, None);
    })
    .await
    .unwrap();
    let (_dir, ctx) = restart_rig(rig, Some(&sid)).await;
    verify_terminal(ctx, sid, state, cause, status).await;
}

async fn restart_rig(
    rig: common_fake::FaultRig,
    survivor: Option<&str>,
) -> (tempfile::TempDir, Ctx) {
    restart_with_store(rig, survivor, None).await
}

async fn restart_with_store(
    rig: common_fake::FaultRig,
    survivor: Option<&str>,
    store: Option<Arc<dyn Store>>,
) -> (tempfile::TempDir, Ctx) {
    let dir = rig.dir;
    drop(rig.manager);
    drop(rig.harness);
    drop(rig.fault);
    drop(rig.store);
    let driver = Arc::new(common_driver::FakeDriver::new());
    if let Some(sid) = survivor {
        let path = dir.path().to_owned();
        let digest = tokio::task::spawn_blocking(move || DeploymentScope::resolve(&path).digest)
            .await
            .unwrap();
        driver.listing.lock().unwrap().push(SandboxInfo {
            id: SandboxId::new("survivor"),
            session: Some(sid.to_owned()),
            state_dir: Some(digest),
            mounts: Vec::new(),
            running: true,
        });
    }
    let config = Config {
        state_dir: dir.path().to_owned(),
        ..Config::default()
    };
    assert!(!config.daemon.reattach_all);
    let mut builder = Ctx::builder().config(config);
    if let Some(store) = store {
        builder = builder.store(store);
    }
    let ctx = builder
        .driver(driver)
        .engine(rig.engine)
        .build()
        .await
        .unwrap();
    (dir, ctx)
}

async fn verify_terminal(
    ctx: Ctx,
    sid: String,
    state: SessionState,
    cause: StopCause,
    status: AgentStatus,
) {
    assert!(ctx.recover().await.unwrap().is_empty());
    let row = listed_session(&ctx).await;
    assert_eq!(row.session, sid);
    assert_eq!((row.state, row.stop_cause), (state, Some(cause)));
    assert_eq!(ctx.registry().binding(&sid).unwrap().as_str(), "survivor");
    assert!(ctx.recover().await.unwrap().is_empty());
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&sid).unwrap();
        assert_eq!((meta.state, meta.stop_cause), (state, Some(cause)));
        let root = &meta.agents["a1"];
        assert_eq!((root.status, root.stop_cause), (Some(status), Some(cause)));
        assert_eq!(root.handoff_triggered, cause == StopCause::ContextHandoff);
        assert_eq!(meta.applied_seq, store.last_seq(&sid).unwrap());
        let events = decode(&store.events_after(&sid, 0).unwrap());
        assert_settled(&events, state, cause);
        let results: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::SessionResult(result) => Some(result.text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            results,
            (state == SessionState::Completed)
                .then_some("handed off")
                .as_slice()
        );
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn recovery_settles_a_revived_leaf() {
    for projected in [false, true] {
        let (rig, sid) = revive_leaf().await;
        if projected {
            rig.fault.crash_before(
                |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed),
            );
        } else {
            rig.fault
                .crash_after_append(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a3"));
        }
        rig.runner.open_gate("review");
        rig.fault.wait_for_crash().await;
        rig.manager.session_state(&sid).await.unwrap();
        let before = read_projection(&rig.store, &sid).await;
        assert_eq!(before.state, SessionState::Running);
        assert_eq!(before.agents["a3"].status.is_some(), projected);
        let (_dir, ctx) = restart_rig(rig, Some(&sid)).await;
        assert!(ctx.recover().await.unwrap().is_empty());
        let row = listed_session(&ctx).await;
        assert_eq!(
            (row.state, row.stop_cause),
            (SessionState::Completed, Some(StopCause::ContextHandoff))
        );
        assert!(ctx.recover().await.unwrap().is_empty());
        let store = ctx.store();
        tokio::task::spawn_blocking(move || {
            let events = decode(&store.events_after(&sid, 0).unwrap());
            assert_matches!(events.last(), Some(Event::SessionState(s)) if s.state == SessionState::Completed && s.stop_cause == row.stop_cause);
            assert_eq!(events.iter().filter(|e| matches!(e, Event::SessionResult(_))).count(), 1);
            assert_eq!(events.iter().filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)).count(), 2);
        }).await.unwrap();
        ctx.shutdown().await;
    }
}

#[tokio::test]
async fn recovery_reopens_a_failed_parent_for_a_notice() {
    for projected in [false, true] {
        let rig = tokio::task::spawn_blocking(|| {
            common_fake::rig_fault(&[
                lines(&[
                    gate_line("fail"),
                    exit_lines(TurnEnd::Failed, Some(StopCause::Refusal), false),
                ]),
                lines(&[gate_line("child"), final_line("report"), EXIT_OK.to_owned()]),
            ])
        })
        .await
        .unwrap();
        let sid = rig
            .manager
            .create_session(create_spec("review"))
            .await
            .unwrap();
        wait_state(&rig.store, &sid, SessionState::Running).await;
        rig.manager
            .spawn_agent(&sid, "a1", spawn_spec("child"))
            .await
            .unwrap();
        rig.runner.open_gate("fail");
        wait_state(&rig.store, &sid, SessionState::Failed).await;
        let failed = read_projection(&rig.store, &sid).await;
        if projected {
            rig.fault.crash_before(
                |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running),
            );
        } else {
            rig.fault
                .crash_after_append(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"));
        }
        rig.runner.open_gate("child");
        rig.fault.wait_for_crash().await;
        rig.manager.session_state(&sid).await.unwrap();
        let before = read_projection(&rig.store, &sid).await;
        assert_eq!(before.state, SessionState::Failed);
        assert_eq!(before.agents["a1"].status, Some(AgentStatus::Failed));
        assert_eq!(before.agents["a1"].queue, failed.agents["a1"].queue);
        let (_dir, ctx) = restart_rig(rig, None).await;
        ctx.recover().await.unwrap();
        let row = listed_session(&ctx).await;
        assert_eq!((row.state, row.stop_cause), (SessionState::Running, None));
        ctx.recover().await.unwrap();
        let store = ctx.store();
        tokio::task::spawn_blocking(move || {
            let meta = store.read_meta(&sid).unwrap();
            assert!(!meta.is_over());
            assert_eq!(meta.agents["a1"].queue.iter().filter(|q| q.text.contains("report")).count(), 1);
            let events = decode(&store.events_after(&sid, before.applied_seq).unwrap());
            assert_matches!(events.last(), Some(Event::SessionState(s)) if s.state == SessionState::Running);
            assert_eq!(events.iter().filter(|e| matches!(e, Event::SessionState(_))).count(), 1);
        }).await.unwrap();
        ctx.shutdown().await;
    }
}

#[tokio::test]
async fn recovery_keeps_a_result_replayable_when_the_next_append_fails() {
    for at_finish in [true, false] {
        let cause = StopCause::ContextHandoff;
        let (scripts, state, status) = terminal_scripts(cause);
        let rig = tokio::task::spawn_blocking(move || {
            rig_fault_with(ScriptEngine::windowed(WINDOW, false, &scripts))
        })
        .await
        .unwrap();
        if at_finish {
            rig.fault
                .fail_once(|e| matches!(e, Event::AgentFinished(_)));
        } else {
            rig.fault.fail_once(
                |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed),
            );
        }
        let sid = rig
            .manager
            .create_session(with_context_budget(create_spec("finish")))
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| {
            events.iter().any(|e| matches!(e, Event::SessionResult(_)))
        })
        .await;
        assert!(rig.manager.session_broken(&sid).await.unwrap().is_some());
        let (_dir, ctx) = restart_rig(rig, Some(&sid)).await;
        verify_terminal(ctx, sid, state, cause, status).await;
    }
}

#[tokio::test]
async fn recovery_kill_preserves_a_result_before_the_finish() {
    for cause in [StopCause::Completed, StopCause::ContextHandoff] {
        let rig = tokio::task::spawn_blocking(move || {
            let scripts = if cause == StopCause::Completed {
                vec![lines(&[final_line("answered"), EXIT_OK.to_owned()])]
            } else {
                terminal_scripts(cause).0
            };
            rig_fault_with(ScriptEngine::windowed(WINDOW, false, &scripts))
        })
        .await
        .unwrap();
        rig.fault
            .crash_after_append(|e| matches!(e, Event::SessionResult(_)));
        let sid = rig
            .manager
            .create_session(with_context_budget(create_spec("finish")))
            .await
            .unwrap();
        rig.fault.wait_for_crash().await;
        rig.manager.session_state(&sid).await.unwrap();
        let (_dir, ctx) = restart_rig(rig, None).await;
        ctx.manager().kill(&sid).await.unwrap();
        ctx.manager().kill(&sid).await.unwrap();
        let store = ctx.store();
        tokio::task::spawn_blocking(move || {
            let meta = store.read_meta(&sid).unwrap();
            let root = &meta.agents["a1"];
            assert_eq!((root.status, root.stop_cause), (Some(AgentStatus::Completed), Some(cause)));
            assert_eq!(meta.state, SessionState::Killed);
            let events = decode(&store.events_after(&sid, 0).unwrap());
            let mut tail = events.iter().skip_while(|e| !matches!(e, Event::SessionResult(_))).skip(1);
            std::assert_matches!(tail.next(), Some(Event::AgentFinished(f)) if f.status == AgentStatus::Completed && f.stop_cause == Some(cause));
            std::assert_matches!(tail.next(), Some(Event::SessionState(s)) if s.state == SessionState::Killed);
            assert_eq!(tail.next(), None);
        }).await.unwrap();
        ctx.shutdown().await;
    }
}

#[tokio::test]
async fn first_listing_recovers_after_transient_store_errors() {
    for read in [true, false] {
        let cause = StopCause::Refusal;
        let rig = tokio::task::spawn_blocking(move || {
            let (scripts, _, _) = terminal_scripts(cause);
            rig_fault_with(ScriptEngine::windowed(WINDOW, false, &scripts))
        })
        .await
        .unwrap();
        rig.fault
            .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
        let sid = rig
            .manager
            .create_session(create_spec("finish"))
            .await
            .unwrap();
        rig.fault.wait_for_crash().await;
        let fault = common_fake::FaultStore::new(rig.store.clone());
        if read {
            fault.fail_next_suffix();
        } else {
            fault.fail_next_meta();
        }
        let (_dir, ctx) = restart_with_store(rig, Some(&sid), Some(fault)).await;
        verify_terminal(ctx, sid, SessionState::Failed, cause, AgentStatus::Failed).await;
    }
}

#[tokio::test]
async fn result_recovers_handoff_when_metadata_writes_fail() {
    for kill in [false, true] {
        recover_handoff(kill, false).await;
    }
}

#[tokio::test]
async fn structured_handoff_survives_replay() {
    recover_handoff(false, true).await;
}

#[tokio::test]
async fn structured_handoff_survives_kill_repair() {
    recover_handoff(true, true).await;
}

async fn recover_handoff(kill: bool, structured: bool) {
    let cause = if structured {
        StopCause::Completed
    } else {
        StopCause::ContextHandoff
    };
    let (rig, sid) = crash_after_handoff_result(structured).await;
    let (_dir, ctx) = restart_rig(rig, Some(&sid)).await;
    if kill {
        ctx.manager().kill(&sid).await.unwrap();
        let store = ctx.store();
        tokio::task::spawn_blocking(move || {
                let meta = store.read_meta(&sid).unwrap();
                assert_eq!(meta.state, SessionState::Killed);
                assert_eq!(meta.agents["a1"].stop_cause, Some(cause));
                assert!(meta.agents["a1"].handoff_triggered);
                let events = decode(&store.events_after(&sid, 0).unwrap());
                assert_matches!(events.as_slice(), [.., Event::SessionResult(_), Event::AgentFinished(f), Event::SessionState(_)] if f.stop_cause == Some(cause));
            }).await.unwrap();
        ctx.shutdown().await;
    } else if !structured {
        verify_terminal(
            ctx,
            sid,
            SessionState::Completed,
            cause,
            AgentStatus::Completed,
        )
        .await;
    } else {
        assert!(ctx.recover().await.unwrap().is_empty());
        let store = ctx.store();
        tokio::task::spawn_blocking(move || {
            let meta = store.read_meta(&sid).unwrap();
            assert!(meta.agents["a1"].handoff_triggered);
            assert_eq!(meta.agents["a1"].stop_cause, Some(cause));
            assert_eq!(
                (meta.state, meta.stop_cause),
                (SessionState::Completed, Some(cause))
            );
            assert_settled(
                &decode(&store.events_after(&sid, 0).unwrap()),
                SessionState::Completed,
                cause,
            );
        })
        .await
        .unwrap();
        ctx.shutdown().await;
    }
}

async fn crash_after_handoff_result(structured: bool) -> (common_fake::FaultRig, String) {
    let rig = tokio::task::spawn_blocking(|| {
        rig_fault_with(ScriptEngine::windowed(
            WINDOW,
            true,
            &[lines(&[
                text_line("ready"),
                gate_line("arm"),
                occupancy_line(490),
                gate_line("finish"),
                final_line("handed off"),
                EXIT_OK.to_owned(),
            ])],
        ))
    })
    .await
    .unwrap();
    let mut spec = with_context_budget(create_spec("finish"));
    if structured {
        spec.result_schema = Some(serde_json::json!({"type":"object"}));
    }
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_text(&rig.store, &sid, "ready").await;
    rig.fault.fail_metas(true);
    rig.fault
        .crash_after_append(|e| matches!(e, Event::SessionResult(_)));
    rig.runner.open_gate("arm");
    let store = rig.store.clone();
    let id = sid.clone();
    let run = tokio::task::spawn_blocking(move || store.run_dir(&id).unwrap())
        .await
        .unwrap();
    wait_for_state_step(&run, 3).await;
    tokio::fs::write(run.join("ladder-a1.ack.json"), r#"{"step":3}"#)
        .await
        .unwrap();
    if structured {
        rig.manager
            .submit_result(&sid, "a1", serde_json::json!({}))
            .await
            .unwrap();
    }
    rig.runner.open_gate("finish");
    rig.fault.wait_for_crash().await;
    assert!(!read_projection(&rig.store, &sid).await.agents["a1"].handoff_triggered);
    let store = rig.store.clone();
    let id = sid.clone();
    tokio::task::spawn_blocking(move || {
        let frame = store.events_after(&id, 0).unwrap().pop().unwrap();
        assert_eq!(frame.r#type, "session.result");
        let public = serde_json::to_value(&frame).unwrap();
        for field in ["result_cause", "handoff_triggered"] {
            assert!(frame.data.get(field).is_none());
            assert!(public.get(field).is_none());
        }
    })
    .await
    .unwrap();
    (rig, sid)
}
