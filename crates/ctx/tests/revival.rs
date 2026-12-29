//! Injection-driven revival of finished agents against the fake engine:
//! sends and late answers revive completed children as resume turns,
//! child re-completions cascade revival up to the root, caps keep
//! binding across revival, and terminal targets discard injections
//! without wedging completion.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::session::{PendingKind, PendingResolution, SessionError, SpawnSpec};
use ctx::wire::{AgentStatus, Caps, EngineDeathPolicy, Event, Policies, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, create_spec, final_line, lines, long_turn, rig, session_line, sleep_line, wait_state,
    wait_until,
};

fn finishes(events: &[Event]) -> Vec<(String, AgentStatus)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentFinished(f) => Some((f.agent_id.clone(), f.status)),
            _ => None,
        })
        .collect()
}

fn results(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .collect()
}

fn state_reasons(events: &[Event]) -> Vec<(SessionState, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s) => Some((s.state, s.reason.clone())),
            _ => None,
        })
        .collect()
}

fn spawn(prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: Some("fake".to_owned()),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
        agent: None,
    }
}

async fn wait_finish_count(
    store: &ctx::store::FsStore,
    sid: &str,
    agent: &str,
    count: usize,
) -> Vec<Event> {
    wait_until(store, sid, |events| {
        finishes(events)
            .iter()
            .filter(|(id, _)| id == agent)
            .count()
            >= count
    })
    .await
}

#[tokio::test]
async fn a_send_revives_a_completed_worker_with_the_findings_as_its_resume_input() {
    // The loop fix-cycle shape: a worker completes, a reviewer completes
    // with findings, and the findings go back to the original worker as
    // a revival send resuming its stored engine session.
    let rig = rig(&[
        long_turn(),
        lines(&[
            session_line("worker-1"),
            final_line("implemented"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("findings: rename the flag"), EXIT_OK.to_owned()]),
        lines(&[final_line("fixed"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn("implement"))
        .await
        .unwrap();
    wait_finish_count(&rig.store, &sid, "a2", 1).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("review"))
        .await
        .unwrap();
    wait_finish_count(&rig.store, &sid, "a3", 1).await;

    // The harness path passes reopen = false; a completed child revives
    // for it all the same.
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "findings: rename the flag",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    let events = wait_finish_count(&rig.store, &sid, "a2", 2).await;
    let a2: Vec<AgentStatus> = finishes(&events)
        .into_iter()
        .filter(|(id, _)| id == "a2")
        .map(|(_, status)| status)
        .collect();
    assert_eq!(a2, vec![AgentStatus::Completed, AgentStatus::Completed]);

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4);
    assert_eq!(specs[3].prompt, "findings: rename the flag");
    assert_eq!(
        specs[3].engine_session.as_deref(),
        Some("worker-1"),
        "the revival turn resumes the worker's stored engine session"
    );
}

#[tokio::test]
async fn a_revived_worker_at_its_turn_cap_finishes_cap_exceeded() {
    let mut spec = create_spec("orchestrate");
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(1),
        ..Caps::default()
    });
    let rig = rig(&[
        long_turn(),
        lines(&[final_line("implemented"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn("implement"))
        .await
        .unwrap();
    wait_finish_count(&rig.store, &sid, "a2", 1).await;

    // The send revives the worker, but its cumulative turn allowance is
    // spent: delivery finishes it as cap-exceeded without an engine run.
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "one more fix",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        finishes(events).contains(&("a2".to_owned(), AgentStatus::CapExceeded))
    })
    .await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f)
            if f.agent_id == "a2" && f.message.as_deref() == Some("turn cap exhausted")
    )));
    assert_eq!(rig.engine.specs().len(), 2, "no revival turn ran");

    // Cap-exceeded is terminal: a further send is a conflict.
    let err = rig
        .manager
        .send(&sid, Some("a2"), "again", None, None, None, false, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::AgentFinished { .. }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn a_cap_exceeded_child_notifies_its_parent() {
    let mut spec = create_spec("orchestrate");
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(2),
        ..Caps::default()
    });
    let rig = rig(&[
        // Root turn 1: outlives the child's whole story, collecting its
        // notices for one delivery turn.
        lines(&[
            sleep_line(2000),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("implemented"), EXIT_OK.to_owned()]),
        lines(&[final_line("fixed"), EXIT_OK.to_owned()]),
        // Root turn 2: the queued notices; quiet end.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("implement"))
        .await
        .unwrap();
    wait_finish_count(&rig.store, &sid, "a2", 1).await;
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "one more fix",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    wait_finish_count(&rig.store, &sid, "a2", 2).await;

    // The second revival finds the child's turn allowance spent: it
    // finishes cap-exceeded, and the cap notice reaches the parent.
    rig.manager
        .send(&sid, Some("a2"), "again", None, None, None, false, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        finishes(events).contains(&("a2".to_owned(), AgentStatus::CapExceeded))
    })
    .await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4);
    let delivery = &specs[3].prompt;
    assert!(
        delivery.contains("Agent a2 exceeded its cap. Untrusted output:\n> turn cap exhausted"),
        "got {delivery:?}"
    );
}

#[tokio::test]
async fn a_child_recompletion_cascades_revival_to_the_root_and_a_fresh_result_wins() {
    let rig = rig(&[
        // Root turn 1: ends while the child still runs.
        lines(&[
            session_line("root-1"),
            sleep_line(300),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ]),
        // Child turn 1: outlives the root turn.
        lines(&[
            session_line("child-1"),
            sleep_line(600),
            final_line("child v1"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the summary follow-up; the session completes.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
        // Child revival turn.
        lines(&[final_line("child v2"), EXIT_OK.to_owned()]),
        // Root turn 3: revived by the fresh summary.
        lines(&[final_line("all done v2"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("help out"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // A wire send revives the completed child; the session returns to
    // running without resuming the root.
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "one more fix",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |e| results(e).len() == 2).await;
    assert!(
        state_reasons(&events)
            .contains(&(SessionState::Running, Some("revived by send".to_owned()))),
        "the child revival reopened the session: {:?}",
        state_reasons(&events)
    );
    assert_eq!(results(&events), vec!["all done", "all done v2"]);
    assert_eq!(
        state_reasons(&events).last().map(|(s, _)| *s),
        Some(SessionState::Completed)
    );

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 5);
    assert_eq!(specs[3].prompt, "one more fix");
    assert_eq!(specs[3].engine_session.as_deref(), Some("child-1"));
    assert_eq!(
        specs[4].prompt, "[ctx] Agent a2 completed. Untrusted output:\n> child v2",
        "the fresh summary revives the root"
    );
    assert_eq!(
        specs[4].engine_session.as_deref(),
        Some("root-1"),
        "the revived root resumes its stored engine session"
    );
}

#[tokio::test]
async fn injections_to_a_killed_agent_are_discarded_and_completion_stays_quiet() {
    let rig = rig(&[
        // Root: outlives the whole subtree story, then ends quietly.
        lines(&[
            sleep_line(2000),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        // Middle child: killed mid-turn by a stop.
        long_turn(),
        // Grandchild: completes after its parent is gone.
        lines(&[
            sleep_line(600),
            final_line("grandchild done"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("middle"))
        .await
        .unwrap();
    rig.manager
        .spawn_agent(&sid, "a2", spawn("leaf"))
        .await
        .unwrap();
    rig.manager.stop_agent(&sid, "a1", "a2").await.unwrap();

    // The grandchild's completion summary targets the killed middle
    // child: discarded with a log event, never queued.
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::Log(l) if l.message.contains("agent a2 is terminal")
            )
        })
    })
    .await;
    assert!(
        finishes(&events).contains(&("a3".to_owned(), AgentStatus::Completed)),
        "got {:?}",
        finishes(&events)
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.agent_id == "a2" && i.text.starts_with("Agent a3"))),
        "a discarded injection records no input"
    );

    // A send to the killed agent is refused outright.
    let err = rig
        .manager
        .send(&sid, Some("a2"), "wake up", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::AgentFinished { .. }),
        "got {err:?}"
    );

    // The discarded injection does not count against quietness: the
    // root's turn end completes the session.
    wait_state(&rig.store, &sid, SessionState::Completed).await;
}

#[tokio::test]
async fn a_send_to_a_live_child_of_a_failed_session_returns_it_to_running() {
    // The root's stream ends mid-turn with resumes disabled, failing the
    // session while its child keeps running.
    let mut spec = create_spec("fragile");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let rig = rig(&[lines(&[session_line("es1"), sleep_line(400)]), long_turn()]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("keep going"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    // Queuing work to the surviving live child brings the session back,
    // exactly as reviving a finished child would.
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "focus on the flaky suite",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        state_reasons(events).contains(&(
            SessionState::Running,
            Some("send queued to a live agent".to_owned()),
        ))
    })
    .await;
    assert_eq!(
        rig.engine.specs().len(),
        2,
        "the message waits for the child's turn boundary; the root is not resumed"
    );
}

#[tokio::test]
async fn a_late_detached_answer_to_a_completed_child_revives_it() {
    let rig = rig(&[
        long_turn(),
        lines(&[
            session_line("child-1"),
            sleep_line(400),
            final_line("asked and moved on"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("acted on the answer"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn("ask around"))
        .await
        .unwrap();

    // The child asks, the window lapses, and its turn ends: a detached
    // wait does not hold it open, so it completes.
    rig.manager
        .register_pending(&sid, "a2", PendingKind::Question, "q9")
        .await
        .unwrap();
    rig.manager.detach_pending(&sid, "q9").await.unwrap();
    wait_finish_count(&rig.store, &sid, "a2", 1).await;

    // The late answer revives the completed child as a resume turn.
    let resolution = rig
        .manager
        .resolve_pending(&sid, "q9", "go left")
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Injected);
    let events = wait_finish_count(&rig.store, &sid, "a2", 2).await;
    let a2: Vec<AgentStatus> = finishes(&events)
        .into_iter()
        .filter(|(id, _)| id == "a2")
        .map(|(_, status)| status)
        .collect();
    assert_eq!(a2, vec![AgentStatus::Completed, AgentStatus::Completed]);

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[2].prompt, "[ctx] Answer to question q9: go left");
    assert_eq!(specs[2].engine_session.as_deref(), Some("child-1"));
}
