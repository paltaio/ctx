//! The broken-event-store path against the fake engine: when the log can
//! make nothing further durable, the session fails in memory and attached
//! connections receive one seq-0 `session.broken` frame published straight
//! to the hub, never persisted.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::time::Duration;

use ctx::server::Subscription;
use ctx::session::SessionError;
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{Event, EventFrame, SessionState};

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_FAILED, EXIT_OK, FaultRig, create_spec, decode, final_line, lines, long_turn,
    rate_limit_line, rig_fault, session_line, sleep_line, unix_now, wait_state,
};

/// Waits for the next `session.broken` frame on a live subscription.
async fn recv_broken(sub: &mut Subscription) -> EventFrame {
    loop {
        let frame = tokio::time::timeout(Duration::from_secs(10), sub.recv())
            .await
            .expect("timed out waiting for the broken frame")
            .expect("subscription closed before the broken frame");
        if frame.r#type == "session.broken" {
            return frame;
        }
    }
}

/// Polls the meta projection until it reports `failed`.
async fn wait_meta_failed(store: &std::sync::Arc<FsStore>, sid: &str) -> SessionMeta {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let store = store.clone();
        let id = sid.to_owned();
        let meta = tokio::task::spawn_blocking(move || store.read_meta(&id).unwrap())
            .await
            .unwrap();
        if meta.state == SessionState::Failed {
            return meta;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for the meta projection to record failed; got {:?}",
            meta.state
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn reason(frame: &EventFrame) -> String {
    match Event::decode(&frame.r#type, &frame.data).unwrap() {
        Event::SessionBroken(b) => b.reason,
        other => panic!("expected session.broken, got {other:?}"),
    }
}

/// Creates a running session over a long quiet turn, arms append failures,
/// and breaks it with a send, returning its id once the meta projection
/// records the failure. The breaking send answers with the internal error.
async fn broken_session(rig: &FaultRig) -> String {
    let sid = rig
        .manager
        .create_session(create_spec("run long"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.fault.fail_appends();
    let err = rig
        .manager
        .send(&sid, None, "trigger", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::Internal { .. }), "got {err:?}");
    wait_meta_failed(&rig.store, &sid).await;
    sid
}

#[tokio::test]
async fn a_failed_event_append_breaks_the_session_and_signals_broken() {
    // A long, quiet turn keeps the session live with no intervening emits,
    // so the send's agent.input append is the one that fails.
    let rig: FaultRig = rig_fault(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("run long"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    let mut sub = rig.hub.subscribe(&sid);
    let before = rig.store.events_after(&sid, 0).unwrap().len();

    // Arm appends, then trigger one: the agent.input append fails and
    // breaks the session, and the send answers with the internal error
    // instead of acknowledging an input it could not record.
    rig.fault.fail_appends();
    let err = rig
        .manager
        .send(&sid, None, "another", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::Internal { .. }), "got {err:?}");

    let frame = recv_broken(&mut sub).await;
    assert_eq!(frame.seq, 0, "the broken signal reserves seq 0");
    assert_eq!(frame.r#type, "session.broken");
    assert_eq!(reason(&frame), "event append failed");

    // The failed append never landed and emission has stopped, so the log
    // does not grow past what it held before the break.
    let after = rig.store.events_after(&sid, 0).unwrap();
    assert_eq!(after.len(), before, "no event is persisted after the break");
    let persisted = decode(&after);
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionBroken(_))),
        "the broken frame is never persisted"
    );
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed)),
        "the in-memory fail is not a persisted session.state"
    );

    // session.list reports failed through the best-effort meta projection.
    let meta = wait_meta_failed(&rig.store, &sid).await;
    assert_eq!(meta.state, SessionState::Failed);
}

#[tokio::test]
async fn a_broken_session_rejects_wire_mutations_with_internal() {
    let rig: FaultRig = rig_fault(&[long_turn()]);
    let sid = broken_session(&rig).await;

    // A second wire send maps to Cmd::Send: refused now the store is
    // broken. Internal is the variant that carries the `internal` wire
    // code the carve-out requires.
    let err = rig
        .manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::Internal { .. }),
        "a send on a broken session must map to the internal wire code; got {err:?}"
    );

    // An interrupt maps to Cmd::Interrupt: refused the same way.
    let err = rig.manager.interrupt(&sid, None).await.unwrap_err();
    assert!(
        matches!(err, SessionError::Internal { .. }),
        "an interrupt on a broken session must map to the internal wire code; got {err:?}"
    );
}

#[tokio::test]
async fn a_broken_session_still_honors_kill() {
    let rig: FaultRig = rig_fault(&[long_turn()]);
    let sid = broken_session(&rig).await;

    // Kill is a carve-out: it still succeeds on a broken session.
    rig.manager.kill(&sid).await.unwrap();

    // Emission is dead, so no session.state event lands; the terminal
    // Killed state is recorded straight into the best-effort meta
    // projection. The sandbox teardown runs a layer up in Session::kill,
    // not through the manager, so it is not observable in this rig.
    let store = std::sync::Arc::clone(&rig.store);
    let id = sid.clone();
    let meta = tokio::task::spawn_blocking(move || store.read_meta(&id).unwrap())
        .await
        .unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    assert_eq!(
        meta.agents["a1"].status,
        Some(ctx::wire::AgentStatus::Killed)
    );
    assert_eq!(
        meta.agents["a1"].stop_cause,
        Some(ctx::wire::StopCause::Interrupted)
    );
    let persisted = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Killed)),
        "the Killed transition on a broken session is never persisted"
    );
}

#[tokio::test]
async fn a_broken_session_lists_as_failed() {
    let rig: FaultRig = rig_fault(&[long_turn()]);
    let sid = broken_session(&rig).await;

    let listing = rig.store.list_sessions().unwrap();
    let state = listing
        .sessions
        .iter()
        .find(|(id, _)| *id == sid)
        .map(|(_, meta)| meta.state);
    assert_eq!(state, Some(SessionState::Failed));
}

#[tokio::test]
async fn a_raw_log_open_failure_at_turn_start_breaks_the_session() {
    // The first turn completes normally; then a raw-log open failure on the
    // reopening turn breaks the session at start_turn's bailout.
    let rig: FaultRig = rig_fault(&[
        lines(&[final_line("first"), EXIT_OK.to_owned()]),
        lines(&[final_line("second"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("first"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let mut sub = rig.hub.subscribe(&sid);

    // Arm raw-log opens, then reopen: the new turn's create_raw fails
    // before any TurnStarted is emitted.
    rig.fault.fail_raw_turns();
    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();

    let frame = recv_broken(&mut sub).await;
    assert_eq!(frame.seq, 0, "the broken signal reserves seq 0");
    assert_eq!(frame.r#type, "session.broken");
    assert_eq!(reason(&frame), "raw log open failed at turn start");

    // The break is in memory only: no broken and no failed state land in
    // the log.
    let persisted = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionBroken(_))),
        "the broken frame is never persisted"
    );
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed)),
        "the in-memory fail is not a persisted session.state"
    );
    // The reopening turn never ran, so only the first turn's result is on
    // the log; the "second" result never lands.
    assert!(
        !persisted
            .iter()
            .any(|e| matches!(e, Event::SessionResult(r) if r.text == "second")),
        "the broken reopening turn delivers no result"
    );

    let meta = wait_meta_failed(&rig.store, &sid).await;
    assert_eq!(meta.state, SessionState::Failed);
}

#[tokio::test]
async fn a_batch_whose_turn_never_starts_stays_at_the_head_of_the_queue() {
    let rig: FaultRig = rig_fault(&[lines(&[final_line("first"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("first"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The reopening turn bails at its raw-log open, before its
    // turn.started: the batch it would have drained stays queued, in
    // order, through the broken path's projection.
    rig.fault.fail_raw_turns();
    rig.manager
        .run(
            &sid,
            None,
            vec!["again".to_owned(), "and again".to_owned()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();

    let meta = wait_meta_failed(&rig.store, &sid).await;
    let queue: Vec<&str> = meta.agents["a1"]
        .queue
        .iter()
        .map(|q| q.text.as_str())
        .collect();
    assert_eq!(queue, ["again", "and again"]);
    let persisted = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        persisted
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count(),
        1,
        "only the first turn started"
    );
}

#[tokio::test]
async fn a_rate_limit_whose_event_breaks_the_log_records_no_retry() {
    let rig = rig_fault(&[lines(&[
        session_line("es-rl"),
        rate_limit_line(Some(unix_now() + 3600), "limit reached"),
        EXIT_FAILED.to_owned(),
    ])]);
    rig.fault.fail_from_rate_limited();
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    // The broken reason is answered between task steps, so the step that
    // handled the rate limit has finished by the time it reads back.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while rig.manager.session_broken(&sid).await.unwrap().is_none() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the session never broke"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Failed);
    assert_eq!(meta.agents["a1"].status, None, "the agent itself is live");
    assert_eq!(
        meta.agents["a1"].retry, None,
        "no retry a later start could adopt and fire"
    );
}

async fn child_with_failed_finish(script: String) -> (FaultRig, String) {
    let rig = tokio::task::spawn_blocking(move || rig_fault(&[long_turn(), script]))
        .await
        .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.fault
        .fail_once(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"));
    rig.manager
        .spawn_agent(&sid, "a1", common_fake::spawn_spec("child"))
        .await
        .unwrap();
    (rig, sid)
}

#[tokio::test]
async fn boundary_stop_reports_a_failed_finish() {
    let (rig, sid) = child_with_failed_finish(long_turn()).await;
    let result = rig.manager.stop_agent(&sid, "a1", "a2").await;
    rig.fault.wait_for_append_failure().await;
    std::assert_matches!(result, Err(SessionError::Internal { .. }));
    assert_eq!(
        wait_meta_failed(&rig.store, &sid).await.agents["a2"].status,
        None
    );
}

#[tokio::test]
async fn boundary_refusal_is_private_until_the_finish_lands() {
    let (rig, sid) =
        child_with_failed_finish(lines(&[r#"{"exit":"failed","stop_cause":"refusal"}"#])).await;
    rig.fault.wait_for_append_failure().await;
    let meta = wait_meta_failed(&rig.store, &sid).await;
    let row = &meta.agents["a2"];
    assert_eq!((row.status, row.stop_cause), (None, None));
    tokio::task::spawn_blocking(move || {
        assert!(
            !decode(&rig.store.events_after(&sid, 0).unwrap())
                .iter()
                .any(|event| matches!(event, Event::AgentFinished(_)))
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn boundary_native_steer_reports_a_failed_input() {
    let engine = common_fake::ScriptEngine::new(&[lines(&[
        r#"{"native_open":{"key":"n1","turn_live":true}}"#.to_owned(),
        common_fake::text_line("ready"),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])])
    .with_steer_advert(ctx::engine::SteerAdvert {
        main: None,
        native: Some(ctx::engine::SteerClass::Injected),
    });
    let rig = tokio::task::spawn_blocking(move || common_fake::rig_fault_with(engine))
        .await
        .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    common_fake::wait_text(&rig.store, &sid, "ready").await;
    rig.fault
        .fail_once(|e| matches!(e, Event::AgentInput(i) if i.injected));
    let result = rig.manager.steer(&sid, Some("a2"), "more", false).await;
    rig.fault.wait_for_append_failure().await;
    std::assert_matches!(result, Err(SessionError::Internal { .. }));
}
