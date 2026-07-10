//! The context-budget ladder against the fake engine: threshold
//! escalation, `context.usage` throttling, steer-file delivery with the
//! turn-end fallback, the kill backstop, and creation-time validation.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SessionError};
use ctx::store::{AgentMeta, SessionMeta, Store};
use ctx::wire::{
    AgentStatus, ContextBudget, ContextBudgetPolicy, EngineDeathPolicy, Event, Policies,
    SessionState,
};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, occupancy_line, rig_with,
    sleep_line, wait_state,
};

/// The handoff nudge a backstop-interrupted agent is resumed with.
const HANDOFF_NUDGE: &str = "Your previous turn was interrupted because your context grew past \
    its budget. Do not continue the task. Commit what is safe, write handoff notes for a \
    successor, and stop without marking the task complete.";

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

#[tokio::test]
async fn threshold_messages_inject_once_each_in_order() {
    // The default policy arms when policies leave context_budget unset.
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
        .create_session(create_spec("climb the ladder"))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let steps = ContextBudget::default().steps;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4, "one turn per crossing, then the quiet end");
    assert_eq!(specs[1].prompt, steps[0].message);
    assert_eq!(specs[2].prompt, steps[1].message);
    assert_eq!(specs[3].prompt, steps[2].message);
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
        .create_session(create_spec("watch the gauge"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    // 100 moves >= 5% of C from nothing; 110 moves only 10 and is
    // swallowed; 130 moves 30; 420 moves 290; 430 moves 10 but crosses
    // the first step; each turn end emits the latest snapshot.
    let tokens: Vec<u64> = context_usage(&events).iter().map(|u| u.0).collect();
    assert_eq!(tokens, vec![100, 130, 420, 430, 430, 430]);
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
        .create_session(create_spec("steer me"))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[0].steer_settings.as_deref(),
        Some("/ctx/sock/ladder-a1.settings.json"),
        "the settings container path rides every exec"
    );
    let step = &ContextBudget::default().steps[0];
    assert_eq!(
        specs[1].prompt, step.message,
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
        config: create_spec("the original task"),
        state: SessionState::Completed,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "fake".to_owned(),
                model: "fake-1".to_owned(),
                effort: None,
                depth: 0,
                status: Some(AgentStatus::Completed),
                engine_session: Some("es-old".to_owned()),
                turns_used: 1,
                spent_usd: 0.0,
            },
        )]),
        pins: BTreeMap::new(),
    };
    rig.store.create_session(sid, &meta).unwrap();
    rig.manager.adopt_session(sid).await.unwrap();
    rig.manager
        .send(sid, None, "go again", None, true)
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
        ContextBudget::default().steps[0].message,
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
        .create_session(create_spec("deliver mid-turn"))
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
        let armed = std::fs::read(&state_path)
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
        .create_session(create_spec("stuff the ack"))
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
    assert_eq!(specs[1].prompt, ContextBudget::default().steps[0].message);
    let ack: serde_json::Value =
        serde_json::from_slice(&std::fs::read(run.join("ladder-a1.ack.json")).unwrap()).unwrap();
    assert_eq!(ack, serde_json::json!({"step": 1}), "the host rewrote it");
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
        .create_session(create_spec("jump the ladder"))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let steps = ContextBudget::default().steps;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, steps[2].message);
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
    assert_eq!(specs[0].steer_settings, None);
    let run = rig.store.run_dir(&sid).unwrap();
    assert!(
        !run.join("ladder-a1.settings.json").exists(),
        "no steer files are authored"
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
        .create_session(create_spec("windowless"))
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
