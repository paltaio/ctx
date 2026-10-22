//! Subagents from the parent worker's side: the request an agent call
//! sends and the result its answer becomes, and wake-ups recorded as
//! input once per child turn.

use super::*;

const CHILD: &str = "s0192f3a1b2c3d4e5f6b0";

fn wake(child_turn: u64, grant: bool) -> Value {
    json!({"child": CHILD, "child_turn": child_turn, "status": "completed",
           "text": format!("[subagent {CHILD} finished: completed]\nDone {child_turn}."),
           "grant": grant})
}

/// The wake-up records of the session: `queued` and `user`, with their
/// child turn.
fn wake_records(setup: &Setup) -> Vec<(String, u64)> {
    setup
        .records()
        .into_iter()
        .filter(|r| r["origin"] == "wake")
        .map(|r| {
            (
                r["k"].as_str().expect("kind").to_owned(),
                r["child_turn"].as_u64().expect("child turn"),
            )
        })
        .collect()
}

#[test]
fn a_wake_up_is_recorded_once_per_child_turn() {
    let setup = setup(None);
    let fake = FakeProvider::start([text("noted")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);

    worker.request("w1", "internal.wake", &wake(1, true));
    let (res, before) = worker.until("the wake-up's answer", is_res("w1"));
    assert_eq!(res["ok"], true, "{res}");
    let started = before
        .iter()
        .find(|f| is_event("turn.started")(f))
        .expect("the wake turn starts before the answer");
    assert_eq!(started["data"]["cause"], "wake");
    worker.idle(2);
    let body = fake.requests()[0].json().to_string();
    assert!(body.contains("Done 1."), "{body}");

    worker.request("w2", "internal.wake", &wake(1, false));
    let (res, before) = worker.until("the repeated wake-up", is_res("w2"));
    assert_eq!(res["ok"], true, "{res}");
    assert!(!has_type(&before, "internal.state"));
    worker.request("w3", "internal.wake", &wake(1, true));
    worker.ok("w3");
    worker.idle(3);

    worker.request("w4", "internal.wake", &wake(2, false));
    worker.ok("w4");
    let (slot, _) = worker.until("a slot request", is_slot_request);
    assert_eq!(slot["data"], json!({"cause": "input"}));
    worker.request("w5", "internal.shutdown", &json!({"reason": "idle"}));
    worker.ok("w5");
    assert!(worker.wait_exit().success());
    assert_eq!(
        wake_records(&setup),
        [("user".to_owned(), 1), ("queued".to_owned(), 2)]
    );
}

#[test]
fn an_agent_call_sends_its_request_and_takes_the_answer_as_its_result() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let spawn_args = r#"{"prompt": "run the tests", "cwd": "sub", "title": "tests"}"#;
    let send_args = format!(r#"{{"id": "{CHILD}", "message": "go on"}}"#);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[
                Block::call("t1", "agent_spawn", &[spawn_args]),
                Block::call("t2", "agent_send", &[&send_args]),
            ],
            "tool_use",
            TOKENS,
        )),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));

    let (create, before) = worker.until("the create request", |f| {
        f["kind"] == "req" && f["type"] == "session.create"
    });
    assert!(before.iter().any(|f| f["type"] == "tool.started"));
    let cwd = setup.tmp.path().join("sub").display().to_string();
    assert_eq!(
        create["data"],
        json!({"parent": sid, "input": "run the tests", "provider": "fake",
               "model": "fake-model", "cwd": cwd, "compaction": true, "subagents": true,
               "title": "tests", "tools": []})
    );
    let id = create["id"].as_str().expect("id").to_owned();
    assert!(id.starts_with('k'), "{id}");
    worker.send(&json!({"v": 1, "kind": "res", "id": id, "ok": true,
                        "data": {"session": CHILD, "state": "created",
                                 "provider": "fake", "model": "fake-model"}}));
    let (result, _) = worker.until("the spawn's result", is_event("tool.finished"));
    assert_eq!(
        result["data"]["result"],
        format!(
            "Started subagent {CHILD} (fake / fake-model). Its result will arrive as a message \
             when it finishes."
        )
    );

    let (send, _) = worker.until("the send request", |f| {
        f["kind"] == "req" && f["type"] == "session.send"
    });
    assert_eq!(send["data"], json!({"session": CHILD, "text": "go on"}));
    let id = send["id"].as_str().expect("id").to_owned();
    worker.send(&json!({"v": 1, "kind": "res", "id": id, "ok": false,
                        "error": {"code": "conflict", "reason": "ended",
                                  "message": format!("session {CHILD} has ended")}}));
    let (result, _) = worker.until("the send's result", is_event("tool.finished"));
    assert_eq!(
        result["data"],
        json!({"call_id": "t2", "ok": false, "error": format!("{CHILD} has ended")})
    );
    worker.send(&json!({"v": 1, "kind": "res", "id": id, "ok": true}));
    let (finished, _) = worker.until("the turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let results: Vec<bool> = setup
        .records_of("tool_result")
        .iter()
        .map(|r| r["ok"].as_bool().expect("ok"))
        .collect();
    assert_eq!(results, [true, false]);
}
