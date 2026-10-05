//! `session.send` and `session.run` with `restart` against the fake
//! engine: the request queues its input and interrupts the target's
//! running turn or pending rate-limit retry in the same step. The
//! interrupted turn settles as an operator interrupt, its inputs stay
//! consumed, and the queue then drains in accept order, one turn per
//! binding.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::sync::Arc;
use std::time::Duration;

use ctx::harness::HarnessConfig;
use ctx::session::{AgentJoin, ManagerConfig};
use ctx::store::Store;
use ctx::wire::{AgentStatus, Event, Policies, RateLimitedAction, SessionState};

#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_events::nth_turn_start;
use common_fake::{
    EXIT_FAILED, EXIT_OK, ScriptEngine, create_spec, final_line, held_turn, input_seq, interrupts,
    lines, listing, rate_limit_line, rig, rig_gated, rig_with, root_turns, seq_log, session_line,
    sleep_line, spawn_spec, text_line, two_engine_rig, two_engine_spec, unix_now, wait_state,
    wait_text, wait_until,
};

fn quick_turn(text: &str) -> String {
    lines(&[final_line(text), EXIT_OK.to_owned()])
}

fn deaths(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| {
            matches!(
                e,
                Event::EngineDied(_) | Event::EngineRetrying(_) | Event::EngineResumed(_)
            )
        })
        .count()
}

fn started(events: &[Event], agent: &str) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == agent))
        .count()
}

#[tokio::test]
async fn a_restart_send_interrupts_the_turn_and_runs_its_input_next() {
    let rig = rig(&[held_turn("es1", "working"), quick_turn("changed")]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let interrupted = rig
        .manager
        .send(&sid, None, "change course", None, None, None, true, true)
        .await
        .unwrap();
    assert!(interrupted, "the running turn was cancelled");

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert_eq!(deaths(&events), 0, "an operator interrupt is not a death");
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "nothing auto-resumed the cut turn");
    assert_eq!(
        specs[1].prompt, "change course",
        "the interrupted turn's input is never re-delivered"
    );
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es1"),
        "the same engine resumes the native session"
    );
    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[input_seq(&log, "long haul")]),
            listing(&[input_seq(&log, "change course")]),
        ]
    );
}

#[tokio::test]
async fn a_restart_send_bound_to_another_engine_switches_mid_turn() {
    let alpha = ScriptEngine::configured("alpha", &[], &[held_turn("alpha-s1", "working")]);
    let beta = ScriptEngine::configured("beta", &[], &[quick_turn("beta took over")]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("run long on alpha", "beta"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let interrupted = rig
        .manager
        .send(
            &sid,
            None,
            "to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            true,
        )
        .await
        .unwrap();
    assert!(interrupted);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert_eq!(deaths(&events), 0);
    let switch = events
        .iter()
        .position(
            |e| matches!(e, Event::AgentEngine(r) if r.engine == "beta" && r.model == "fake-2"),
        )
        .expect("the binding applies at the drain");
    let interrupt = events
        .iter()
        .position(|e| matches!(e, Event::TurnInterrupted(_)))
        .unwrap();
    let second_start = nth_turn_start(&events, "a1", 1).unwrap();
    assert!(interrupt < switch && switch < second_start);
    assert_eq!(alpha.specs().len(), 1);
    let b = beta.specs();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].model, "fake-2");
    let on_beta = &b[0].prompt;
    assert!(
        on_beta.contains("run long on alpha"),
        "the carry renders the interrupted turn: {on_beta}"
    );
    assert!(on_beta.ends_with("to beta"), "got {on_beta}");
    assert_eq!(on_beta.matches("to beta").count(), 1, "got {on_beta}");
    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log)[1],
        listing(&[input_seq(&log, "to beta")]),
        "the next turn lists only the restart input"
    );
}

#[tokio::test]
async fn a_restart_send_bound_to_another_model_resumes_on_it() {
    let rig = rig(&[held_turn("es1", "working"), quick_turn("on the new model")]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let interrupted = rig
        .manager
        .send(
            &sid,
            None,
            "think harder",
            Some("fake-2"),
            None,
            None,
            true,
            true,
        )
        .await
        .unwrap();
    assert!(interrupted);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentModel(m) if m.model == "fake-2")),
        "the model binding applies at the drain"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].model, "fake-2");
    assert_eq!(specs[1].prompt, "think harder");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
}

#[tokio::test]
async fn a_restart_keeps_a_differently_bound_entry_ahead_of_its_input() {
    let alpha = ScriptEngine::configured(
        "alpha",
        &[],
        &[held_turn("alpha-s1", "working"), quick_turn("alpha again")],
    );
    let beta = ScriptEngine::configured("beta", &[], &[quick_turn("beta ran")]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("run long on alpha", "beta"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let queued = rig
        .manager
        .send(
            &sid,
            None,
            "queued for beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            false,
        )
        .await
        .unwrap();
    assert!(!queued);
    let interrupted = rig
        .manager
        .send(
            &sid,
            None,
            "restart on alpha",
            Some("fake-3"),
            None,
            Some("alpha"),
            true,
            true,
        )
        .await
        .unwrap();
    assert!(interrupted);

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[input_seq(&log, "run long on alpha")]),
            listing(&[input_seq(&log, "queued for beta")]),
            listing(&[input_seq(&log, "restart on alpha")]),
        ],
        "restart never reorders the queue"
    );
    assert!(beta.specs()[0].prompt.ends_with("queued for beta"));
    let a = alpha.specs();
    assert_eq!(a.len(), 2);
    assert_eq!(a[1].model, "fake-3");
    assert!(a[1].prompt.ends_with("restart on alpha"));
}

#[tokio::test]
async fn a_restart_cancels_a_pending_retry_and_refunds_its_wait() {
    // Each rate limit waits about 10000 policy seconds against a budget
    // of 15000: the second wait fits only if the first was refunded.
    let offset_s = 10_000;
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_millis(2),
        ..ManagerConfig::default()
    };
    let mut spec = create_spec("press on");
    spec.policies = Some(Policies {
        rate_limit_wait_max_s: 15_000,
        ..Policies::default()
    });
    let limited = |session: &str| {
        lines(&[
            session_line(session),
            rate_limit_line(Some(unix_now() + offset_s), "requests exhausted"),
            EXIT_FAILED.to_owned(),
        ])
    };
    let rig = rig_with(
        ScriptEngine::new(&[limited("es-rl"), limited("es-rl")]),
        config,
        HarnessConfig::default(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    let waiting = |events: &[Event]| {
        events
            .iter()
            .filter(
                |e| matches!(e, Event::RateLimited(r) if r.action == RateLimitedAction::Waiting),
            )
            .count()
    };
    wait_until(&rig.store, &sid, |events| waiting(events) == 1).await;

    let interrupted = rig
        .manager
        .send(&sid, None, "try now", None, None, None, true, true)
        .await
        .unwrap();
    assert!(interrupted, "the pending retry was cancelled");

    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::RateLimited(_)))
            .count()
            == 2
    })
    .await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert_eq!(
        waiting(&events),
        2,
        "the refunded wait leaves room for the next one"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "try now", "no continuation nudge ran");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-rl"));

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
}

#[tokio::test]
async fn a_restart_with_nothing_running_is_a_plain_send() {
    let rig = rig(&[held_turn("es1", "working"), quick_turn("resumed")]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;
    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    // Nothing is running when the restart lands; the input's turn
    // starts after it.
    let interrupted = rig
        .manager
        .send(&sid, None, "pick it up", None, None, None, true, true)
        .await
        .unwrap();
    assert!(!interrupted);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        interrupts(&events),
        vec!["a1"],
        "only the earlier interrupt"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "pick it up");
}

#[tokio::test]
async fn a_restart_on_a_completed_root_reopens_it() {
    let rig = rig(&[quick_turn("first"), quick_turn("second")]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let interrupted = rig
        .manager
        .send(&sid, None, "again", None, None, None, true, true)
        .await
        .unwrap();
    assert!(!interrupted);

    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;
    assert!(interrupts(&events).is_empty());
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "again");
}

#[tokio::test]
async fn a_restart_interrupts_a_running_nudge_turn() {
    let rig = rig(&[
        lines(&[session_line("es-n"), EXIT_FAILED.to_owned()]),
        lines(&[text_line("nudged"), sleep_line(30_000), EXIT_OK.to_owned()]),
        quick_turn("after the nudge"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "nudged").await;

    let interrupted = rig
        .manager
        .send(&sid, None, "new plan", None, None, None, true, true)
        .await
        .unwrap();
    assert!(interrupted);

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::EngineDied(_)))
            .count(),
        1,
        "only the scripted failure counts as a death"
    );
    let log = seq_log(&rig.store, &sid);
    assert_eq!(
        root_turns(&log),
        vec![
            listing(&[input_seq(&log, "work")]),
            (true, None),
            listing(&[input_seq(&log, "new plan")]),
        ],
        "nothing re-arms the nudge"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[2].prompt, "new plan");
    assert_eq!(specs[2].engine_session.as_deref(), Some("es-n"));
}

#[tokio::test]
async fn a_restart_on_a_child_interrupts_it_and_a_joined_parent_keeps_waiting() {
    let rig = rig(&[
        held_turn("es-root", "root working"),
        held_turn("es-child", "child working"),
        lines(&[
            sleep_line(1500),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "root working").await;
    let child = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("dig in"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "child working").await;
    let AgentJoin::Pending(mut joined) = rig.manager.join_agent(&sid, "a1", &child).await.unwrap()
    else {
        panic!("the child is live");
    };

    let interrupted = rig
        .manager
        .send(
            &sid,
            Some(&child),
            "narrow it",
            None,
            None,
            None,
            false,
            true,
        )
        .await
        .unwrap();
    assert!(interrupted);

    let events = wait_until(&rig.store, &sid, |events| {
        interrupts(events).contains(&child.as_str())
    })
    .await;
    assert_eq!(interrupts(&events), vec![child.as_str()]);
    // The restart input's turn idles before it ends, so the join is
    // still pending here unless the interrupt finished the child.
    assert!(
        joined.try_recv().is_err(),
        "an interrupt never finishes the child"
    );

    let notice = tokio::time::timeout(Duration::from_secs(10), joined)
        .await
        .unwrap()
        .unwrap();
    assert!(notice.contains("child done"), "got {notice}");
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == child && f.status == AgentStatus::Completed)
        })
    })
    .await;
    assert_eq!(started(&events, &child), 2);
    assert_eq!(started(&events, "a1"), 1, "the root turn kept running");
    assert_eq!(rig.engine.specs()[2].prompt, "narrow it");
}

#[tokio::test]
async fn an_empty_restart_run_with_a_binding_applies_it_with_no_turn() {
    let alpha = ScriptEngine::configured("alpha", &[], &[held_turn("alpha-s1", "working")]);
    let beta = ScriptEngine::configured("beta", &[], &[quick_turn("beta ran")]);
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(two_engine_spec("run long on alpha", "beta"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    let interrupted = rig
        .manager
        .run(
            &sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            true,
        )
        .await
        .unwrap();
    assert!(interrupted);

    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentEngine(r) if r.engine == "beta")),
        "the binding entry applied at the drain"
    );
    assert_eq!(started(&events, "a1"), 1, "the binding ran no turn");
    assert!(beta.specs().is_empty());
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].engine, "beta");
    assert_eq!(meta.agents["a1"].model, "fake-2");
    assert!(meta.agents["a1"].queue.is_empty());
}

#[tokio::test]
async fn a_restart_racing_the_turns_own_end_never_cuts_its_input() {
    // The gated store parks the session task inside the marked text
    // append, so the turn's own end report and the restart send both
    // queue behind the park. Whichever the task takes first, the
    // restart input runs to completion in a turn of its own.
    let rig = rig_gated(
        &[
            lines(&[session_line("es1"), text_line("gate"), EXIT_OK.to_owned()]),
            lines(&[text_line("ran the restart"), EXIT_OK.to_owned()]),
        ],
        "gate",
    );
    let sid = rig
        .manager
        .create_session(create_spec("short"))
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !rig.gate.parked() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the marked append never parked"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let manager = Arc::clone(&rig.manager);
    let id = sid.clone();
    let send = tokio::spawn(async move {
        manager
            .send(&id, None, "restart input", None, None, None, true, true)
            .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    rig.gate.release();
    send.await.unwrap().unwrap();

    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .position(|e| matches!(e, Event::AgentText(t) if t.text == "ran the restart"))
            .is_some_and(|ran| {
                events[ran..].iter().any(
                    |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed),
                )
            })
    })
    .await;
    let second_start = nth_turn_start(&events, "a1", 1).unwrap();
    assert!(
        interrupts(&events[second_start..]).is_empty(),
        "no interrupt lands on the restart input's turn"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "restart input");
}
