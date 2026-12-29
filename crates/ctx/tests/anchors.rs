//! Fork-anchor stamping at root-turn settles: every settle but a
//! never-ran turn appends a conversation-boundary anchor to the root
//! agent's meta row, only clean settles with a resolvable native
//! transcript carry the native extension, and the anchors ride the
//! meta projection across adoption.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::{AgentMeta, ForkAnchor, FsStore, SessionMeta, Store};
use ctx::wire::{
    AgentInput, AgentText, EngineDeathPolicy, Event, Policies, SessionState, TurnStarted,
};

#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_events::completions;
use common_fake::{
    EXIT_FAILED, EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, session_line,
    sleep_line, text_line, usage_line, wait_state, wait_until,
};

const EXIT_INTERRUPTED: &str = r#"{"exit":"interrupted"}"#;

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn death_policy(resume_attempts: u32) -> Option<Policies> {
    Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    })
}

/// Polls the meta projection until the root agent holds `n` anchors,
/// then lets the settle's trailing meta write land and returns the
/// final row; panics after ten seconds.
async fn wait_anchors(store: &FsStore, sid: &str, n: usize) -> Vec<ForkAnchor> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let anchors = store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
        if anchors.len() == n {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let settled = store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
            assert_eq!(settled.len(), n, "no extra anchor may trail the settle");
            return settled;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {n} anchors; got: {anchors:#?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The seqs of the persisted per-turn `usage` events, in log order.
fn usage_seqs(store: &FsStore, sid: &str) -> Vec<u64> {
    store
        .events_after(sid, 0)
        .unwrap()
        .iter()
        .filter(|f| f.r#type == "usage")
        .map(|f| f.seq)
        .collect()
}

fn assert_boundary_only(anchor: &ForkAnchor) {
    assert_eq!(anchor.native_session, None);
    assert_eq!(anchor.path, None);
    assert_eq!(anchor.bytes, None);
    assert_eq!(anchor.sha256, None);
}

/// Writes the fake transcript for `native_id` into the session's
/// engine-state dir, arming the fake adapter's native resolution.
fn write_transcript(store: &FsStore, sid: &str, native_id: &str, content: &[u8]) {
    let dir = store
        .engine_state_dir(sid, "fake")
        .unwrap()
        .join("transcripts");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(format!("{native_id}.jsonl")), content).unwrap();
}

fn sha256_hex(content: &[u8]) -> String {
    use std::fmt::Write as _;

    let digest = ring::digest::digest(&ring::digest::SHA256, content);
    let mut hex = String::with_capacity(64);
    for b in digest.as_ref() {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

#[tokio::test]
async fn clean_settles_stamp_anchors_and_the_native_extension_when_resolvable() {
    let turn = |text: &str| {
        lines(&[
            session_line("es1"),
            usage_line(0.01),
            final_line(text),
            EXIT_OK.to_owned(),
        ])
    };
    let rig = rig(&[turn("one"), turn("two"), turn("three")]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The first turn settled clean, but the adapter resolves no
    // transcript yet: a boundary-only anchor at the settle's tail, the
    // turn's usage seq.
    let first = wait_anchors(&rig.store, &sid, 1).await;
    assert_eq!(first[0].engine, "fake");
    assert_eq!(first[0].model, "fake-1");
    assert_boundary_only(&first[0]);
    assert_eq!(first[0].seq, usage_seqs(&rig.store, &sid)[0]);

    let content = b"{\"role\":\"user\"}\n{\"role\":\"assistant\"}\n";
    write_transcript(&rig.store, &sid, "es1", content);
    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let second = wait_anchors(&rig.store, &sid, 2).await;
    assert_eq!(second[0], first[0], "a stamped anchor never mutates");
    let native = &second[1];
    assert_eq!(native.engine, "fake");
    assert_eq!(native.model, "fake-1");
    assert_eq!(native.native_session.as_deref(), Some("es1"));
    assert_eq!(
        native.path.as_deref(),
        Some(Path::new("transcripts/es1.jsonl"))
    );
    assert_eq!(native.bytes, Some(u64::try_from(content.len()).unwrap()));
    assert_eq!(native.sha256.as_deref(), Some(sha256_hex(content).as_str()));
    assert_eq!(
        native.seq,
        usage_seqs(&rig.store, &sid)[1],
        "the anchor sits at the settle's tail, at the turn's usage seq"
    );

    // A model rebind lands at the boundary; the third turn's anchor
    // records the binding that actually ran it.
    rig.manager
        .send(
            &sid,
            None,
            "rebound",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 3).await;
    let third = wait_anchors(&rig.store, &sid, 3).await;
    assert_eq!(third[2].model, "fake-2");
    assert!(
        third
            .iter()
            .zip(third.iter().skip(1))
            .all(|(a, b)| a.seq < b.seq),
        "anchors accumulate in log order: {third:#?}"
    );
}

/// The sandbox can give its transcript any length at no cost in disk
/// space. One over the limit is not read, and the turn still settles.
#[tokio::test]
async fn an_oversized_transcript_leaves_the_anchor_boundary_only() {
    let turn = lines(&[session_line("es1"), usage_line(0.01), EXIT_OK.to_owned()]);
    let rig = rig(&[turn.clone(), turn.clone(), turn]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    write_transcript(&rig.store, &sid, "es1", b"");
    let transcript = rig
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("transcripts/es1.jsonl");

    for (settled, len) in [(2, (128 << 20) + 1), (3, 200 << 30)] {
        fs::File::create(&transcript).unwrap().set_len(len).unwrap();
        rig.manager
            .send(&sid, None, "again", None, None, None, true, false)
            .await
            .unwrap();
        wait_until(&rig.store, &sid, |events| completions(events) == settled).await;
        let anchors = wait_anchors(&rig.store, &sid, settled).await;
        assert_boundary_only(&anchors[settled - 1]);
    }
}

#[tokio::test]
async fn a_model_rebind_accepted_mid_turn_leaves_the_running_turns_anchor_on_the_old_model() {
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            sleep_line(800),
            usage_line(0.01),
            final_line("one"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            session_line("es1"),
            usage_line(0.01),
            final_line("two"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::TurnStarted(_)))
    })
    .await;
    rig.manager
        .send(
            &sid,
            None,
            "rebound",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 1).await;

    let specs = rig.engine.specs();
    assert_eq!(
        specs.iter().map(|s| s.model.as_str()).collect::<Vec<_>>(),
        ["fake-1", "fake-2"],
        "the running turn finished on the old model and the queued send ran on the new one"
    );
    let anchors = wait_anchors(&rig.store, &sid, 2).await;
    assert_eq!(
        anchors.iter().map(|a| a.model.as_str()).collect::<Vec<_>>(),
        ["fake-1", "fake-2"],
        "each anchor records the model its turn ran on"
    );
}

#[tokio::test]
async fn an_unclean_exit_stamps_a_boundary_only_anchor_despite_a_resolvable_transcript() {
    let rig = rig(&[
        lines(&[session_line("es1"), usage_line(0.01), EXIT_OK.to_owned()]),
        lines(&[session_line("es1"), usage_line(0.01), "#exit 1".to_owned()]),
    ]);
    let mut spec = create_spec("go");
    spec.policies = death_policy(0);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    write_transcript(&rig.store, &sid, "es1", b"prefix\n");

    rig.manager
        .send(&sid, None, "die", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    let anchors = wait_anchors(&rig.store, &sid, 2).await;
    assert_boundary_only(&anchors[1]);
    assert_eq!(anchors[1].engine, "fake");
    assert_eq!(
        anchors[1].seq,
        usage_seqs(&rig.store, &sid)[1],
        "the death settle still anchors past its usage seq"
    );
}

#[tokio::test]
async fn engine_reported_failures_stamp_boundary_only_anchors() {
    // Two death-shaped Finished settles: an engine-reported failed end,
    // and a stream that ended mid-turn without a terminal event.
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            usage_line(0.01),
            EXIT_FAILED.to_owned(),
        ]),
        lines(&[session_line("es2"), usage_line(0.01)]),
    ]);
    for prompt in ["report failure", "die mid-turn"] {
        let mut spec = create_spec(prompt);
        spec.policies = death_policy(0);
        let sid = rig.manager.create_session(spec).await.unwrap();
        wait_state(&rig.store, &sid, SessionState::Failed).await;
        let anchors = wait_anchors(&rig.store, &sid, 1).await;
        assert_boundary_only(&anchors[0]);
        assert_eq!(anchors[0].seq, usage_seqs(&rig.store, &sid)[0]);
    }
}

#[tokio::test]
async fn an_operator_interrupt_stamps_a_boundary_only_anchor() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    let anchors = wait_anchors(&rig.store, &sid, 1).await;
    assert_boundary_only(&anchors[0]);
    let interrupted_seq = rig
        .store
        .events_after(&sid, 0)
        .unwrap()
        .iter()
        .find(|f| f.r#type == "turn.interrupted")
        .unwrap()
        .seq;
    assert!(
        anchors[0].seq < interrupted_seq,
        "the boundary is stamped before the settle's turn.interrupted"
    );
}

#[tokio::test]
async fn an_engine_interrupted_settle_with_queued_work_stamps_a_boundary_only_anchor() {
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            usage_line(0.01),
            sleep_line(400),
            EXIT_INTERRUPTED.to_owned(),
        ]),
        lines(&[final_line("caught up"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work then interrupt"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .send(&sid, None, "keep going", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The interrupted settle and the follow-up's clean settle each
    // stamped a boundary anchor.
    let anchors = wait_anchors(&rig.store, &sid, 2).await;
    assert_boundary_only(&anchors[0]);
    assert_boundary_only(&anchors[1]);
    assert_eq!(anchors[0].seq, usage_seqs(&rig.store, &sid)[0]);
}

#[tokio::test]
async fn a_stalled_settle_stamps_a_boundary_only_anchor() {
    let mut spec = create_spec("silent");
    spec.policies = death_policy(0);
    let config = ManagerConfig {
        stall_timeout: Duration::from_millis(150),
        ..ManagerConfig::default()
    };
    let rig = common_fake::rig_with(
        ScriptEngine::new(&[lines(&[
            session_line("es-slow"),
            usage_line(0.01),
            sleep_line(30_000),
        ])]),
        config,
        HarnessConfig::default(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    let anchors = wait_anchors(&rig.store, &sid, 1).await;
    assert_boundary_only(&anchors[0]);
    assert_eq!(anchors[0].seq, usage_seqs(&rig.store, &sid)[0]);
}

#[tokio::test]
async fn an_overrun_settle_stamps_a_boundary_only_anchor() {
    let mut spec = create_spec("chatty");
    spec.policies = Some(Policies {
        turn_max_s: 1,
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    // Streams inside the stall window for longer than the 1s ceiling.
    let mut parts = vec![session_line("es-loud"), usage_line(0.01)];
    for i in 0..60 {
        parts.push(text_line(&format!("line-{i}")));
        parts.push(sleep_line(100));
    }
    parts.push(EXIT_OK.to_owned());
    let rig = rig(&[lines(&parts)]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    let anchors = wait_anchors(&rig.store, &sid, 1).await;
    assert_boundary_only(&anchors[0]);
    assert_eq!(anchors[0].seq, usage_seqs(&rig.store, &sid)[0]);
}

#[tokio::test]
async fn a_turn_that_never_ran_stamps_no_anchor() {
    let turn = lines(&[session_line("es1"), final_line("done"), EXIT_OK.to_owned()]);
    let rig = rig(&[turn.clone(), turn]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    wait_anchors(&rig.store, &sid, 1).await;

    // The spawn failure settles NotRun; the ordinary death retry then
    // runs the turn for real.
    rig.runner.fail_next_spawn();
    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| completions(events) == 2).await;

    let anchors = wait_anchors(&rig.store, &sid, 2).await;
    assert!(
        anchors
            .iter()
            .zip(anchors.iter().skip(1))
            .all(|(a, b)| a.seq < b.seq),
        "only the clean settles anchored: {anchors:#?}"
    );
}

#[tokio::test]
async fn anchors_survive_adoption_and_later_settles_append_to_them() {
    let rig = rig(&[lines(&[final_line("picked up"), EXIT_OK.to_owned()])]);
    let stored = ForkAnchor {
        seq: 3,
        engine: "fake".to_owned(),
        model: "fake-1".to_owned(),
        native_session: Some("es-old".to_owned()),
        path: Some("transcripts/es-old.jsonl".into()),
        bytes: Some(7),
        sha256: Some("deadbeef".to_owned()),
        usage_baseline: None,
    };
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: create_spec("adopt me"),
        state: SessionState::Running,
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
                status: None,
                handoff_triggered: false,
                stop_cause: None,
                engine_sessions: BTreeMap::from([("fake".to_owned(), "es-old".to_owned())]),
                engine_marks: BTreeMap::new(),
                turns_used: 1,
                spent_usd: 0.0,
                native: None,
                anchors: vec![stored.clone()],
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
        .create_session("s-anchors", &meta, &BTreeMap::new())
        .unwrap();
    let history = [
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: "old task".to_owned(),
            ..AgentInput::default()
        }),
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: None,
        }),
        Event::AgentText(AgentText {
            agent_id: "a1".to_owned(),
            text: "old work".to_owned(),
            r#final: Some(true),
        }),
    ];
    for event in history {
        rig.store.append_event("s-anchors", &event).unwrap();
    }

    rig.manager.adopt_session("s-anchors").await.unwrap();
    rig.manager
        .send("s-anchors", None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, "s-anchors", SessionState::Completed).await;

    let anchors = wait_anchors(&rig.store, "s-anchors", 2).await;
    assert_eq!(
        anchors[0], stored,
        "the adopted anchor survives verbatim, native extension included"
    );
    assert!(anchors[1].seq > stored.seq);
    assert_eq!(anchors[1].engine, "fake");
}
