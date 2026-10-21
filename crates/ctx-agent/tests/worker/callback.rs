//! Callback calls: the client's answer and its checks, the timeout, the
//! end of a turn during the wait, and the run slot the session gives up
//! while it waits.

use super::*;

/// A session whose agent has the callback tool `pick`, answered within
/// `timeout_s`, and whose pending input is `go`.
fn callback_setup(timeout_s: u32) -> Setup {
    let schema = json!({"type": "object", "properties": {"glob": {"type": "string"}}});
    let tool = CallbackTool {
        name: "pick".into(),
        description: "Ask the user to pick a file.".into(),
        input_schema: schema.as_object().cloned().expect("an object"),
        timeout_s,
    };
    setup_with_tools(
        NewProvider::Profile("fake".into()),
        "fake-model",
        None,
        Some("go"),
        vec![tool],
    )
}

/// The frames the worker writes within `wait`.
fn frames_within(worker: &Worker, wait: Duration) -> Vec<Value> {
    let deadline = Instant::now() + wait;
    let mut frames = Vec::new();
    while let Ok(frame) = worker
        .frames
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
    {
        frames.push(frame);
    }
    frames
}

fn is_waiting(frame: &Value) -> bool {
    is_event("session.state")(frame) && frame["data"]["state"] == "waiting_input"
}

/// The types of `frames` from the first `tool.started` on.
fn types_from_start(frames: &[Value]) -> Vec<&str> {
    frames
        .iter()
        .skip_while(|f| f["type"] != "tool.started")
        .map(|f| f["type"].as_str().unwrap_or("res"))
        .collect()
}

impl Worker {
    /// Sends `tool.result` for `call_id` with `answer` (`result` or
    /// `error`) as request `id` and returns the response.
    fn answer(&mut self, id: &str, sid: &str, call_id: &str, mut answer: Value) -> Value {
        answer["session"] = json!(sid);
        answer["call_id"] = json!(call_id);
        self.request(id, "tool.result", &answer);
        self.until(id, is_res(id)).0
    }

    /// The error of a `tool.result` that was refused.
    fn refused(&mut self, id: &str, sid: &str, call_id: &str, answer: Value) -> Value {
        let res = self.answer(id, sid, call_id, answer);
        assert_eq!(res["ok"], false, "{res}");
        res["error"].clone()
    }

    fn snapshot(&mut self, id: &str, sid: &str) -> Value {
        self.request(id, "session.attach", &json!({"session": sid}));
        self.ok(id)
    }
}

#[test]
fn a_callback_call_waits_without_a_slot_and_the_next_call_runs_after_the_grant() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    fs::write(setup.tmp.path().join("notes.txt"), "alpha\n").expect("notes");
    let fake = FakeProvider::start([
        tool_step(&[
            ("c1", "pick", r#"{"glob": "*.md"}"#),
            ("r1", "read", r#"{"path": "notes.txt"}"#),
        ]),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (_, frames) = worker.until("waiting_input", is_waiting);
    assert_eq!(
        types_from_start(&frames),
        ["tool.started", "tool.callback", "internal.state"]
    );
    let callback = frames
        .iter()
        .find(|f| f["type"] == "tool.callback")
        .expect("tool.callback");
    assert_eq!(
        callback["data"],
        json!({"call_id": "c1", "tool": "pick", "args": {"glob": "*.md"},
               "agent_id": sid, "timeout_s": 300})
    );
    let report = &frames.last().expect("the report")["data"];
    assert_eq!(report["state"], "waiting_input");
    assert_eq!(report["pending_callbacks"], 1);
    assert_eq!(report["grants"], 1, "the report releases the slot");
    let waiting = setup.last_state();
    assert_eq!(waiting["state"], "waiting_input");
    assert_eq!(waiting["turn"], 1);
    assert_eq!(waiting["totals"]["turns"], 1);
    check_pending_and_refusals(&mut worker, &sid);

    let res = worker.answer("w6", &sid, "c1", json!({"result": "README.md"}));
    assert_eq!(res["ok"], true, "{res}");
    let (slot, frames) = worker.until("the slot request", is_slot_request);
    assert_eq!(slot["data"], json!({"cause": "callback"}));
    assert!(!has_type(&frames, "tool.started"));
    let error = worker.refused("w7", &sid, "c1", json!({"result": "again"}));
    assert_eq!(error["code"], "stale");
    let quiet = frames_within(&worker, Duration::from_millis(300));
    assert!(!has_type(&quiet, "tool.started"), "{quiet:#?}");
    assert_eq!(setup.last_state()["state"], "waiting_input");

    worker.grant(&slot);
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let running = frames
        .iter()
        .position(|f| is_event("session.state")(f) && f["data"]["state"] == "running")
        .expect("running again");
    let read = frames
        .iter()
        .position(|f| is_event("tool.started")(f) && f["data"]["call_id"] == "r1")
        .expect("the read ran");
    assert!(running < read);
    assert_eq!(frames[running - 1]["data"]["grants"], 2);
    assert_eq!(frames[running - 1]["data"]["pending_callbacks"], 0);
    check_records(&setup);
}

/// The pending call as an attach shows it, and answers that leave it
/// pending: one to an unknown call, one with a file part, one to another
/// session.
fn check_pending_and_refusals(worker: &mut Worker, sid: &str) {
    let snapshot = worker.snapshot("w1", sid);
    assert_eq!(snapshot["state"], "waiting_input");
    let pending = snapshot["pending"].as_array().expect("pending");
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0]["call_id"], "c1");
    assert_eq!(pending[0]["tool"], "pick");
    assert_eq!(pending[0]["args"], json!({"glob": "*.md"}));
    assert_eq!(pending[0]["timeout_s"], 300);
    assert!(
        pending[0]["started"]
            .as_str()
            .is_some_and(|at| at.ends_with('Z'))
    );
    assert_eq!(
        snapshot["inflight"]["tools"],
        json!([{"call_id": "c1", "tool": "pick", "args": {"glob": "*.md"}, "output_tail": ""}])
    );

    let error = worker.refused("w2", sid, "c9", json!({"result": "x"}));
    assert_eq!(error["code"], "not_found");
    assert_eq!(error["message"], "no callback call c9 is pending");
    let file = json!({"result": [{"type": "file", "name": "a.txt", "media_type": "text/plain",
                                  "data": "aGk="}]});
    let error = worker.refused("w3", sid, "c1", file);
    assert_eq!(error["code"], "invalid");
    assert_eq!(
        error["message"],
        "content part 1: a tool result takes text and image parts"
    );
    let error = worker.refused("w4", "s-other", "c1", json!({"result": "x"}));
    assert_eq!(error["code"], "not_found");
    assert_eq!(worker.snapshot("w5", sid)["pending"][0]["call_id"], "c1");
}

/// The state records of a turn that waited once, and the results of its
/// calls.
fn check_records(setup: &Setup) {
    let states: Vec<(String, u64, u64)> = setup
        .records_of("state")
        .iter()
        .map(|r| {
            (
                r["state"].as_str().unwrap_or_default().to_owned(),
                r["turn"].as_u64().unwrap_or_default(),
                r["totals"]["turns"].as_u64().unwrap_or_default(),
            )
        })
        .collect();
    assert_eq!(
        states,
        [
            ("running".to_owned(), 1, 1),
            ("waiting_input".to_owned(), 1, 1),
            ("running".to_owned(), 1, 1),
            ("completed".to_owned(), 1, 1),
        ]
    );
    let results = result_texts(setup);
    assert_eq!(
        results,
        [
            ("c1".to_owned(), true, "README.md".to_owned()),
            ("r1".to_owned(), true, "     1\talpha".to_owned()),
        ]
    );
}

#[test]
fn the_answer_and_its_slot_request_follow_the_result_in_order() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    let encoded = json!(r#"{"glob": "*.md"}"#).to_string();
    let fake = FakeProvider::start([tool_step(&[("c1", "pick", encoded.as_str())]), text("done")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("waiting_input", is_waiting);
    let snapshot = worker.snapshot("w0", &sid);
    assert_eq!(snapshot["pending"][0]["args"], json!({"glob": "*.md"}));
    assert_eq!(
        snapshot["inflight"]["tools"][0]["args"],
        json!({"glob": "*.md"})
    );
    worker.request(
        "w1",
        "tool.result",
        &json!({"session": sid, "call_id": "c1", "error": "the user closed the dialog"}),
    );
    let (_, frames) = worker.until("the slot request", is_slot_request);
    let order: Vec<&str> = frames
        .iter()
        .map(|f| f["type"].as_str().unwrap_or("res"))
        .collect();
    assert_eq!(
        order,
        ["internal.state", "tool.finished", "item.added", "res"]
    );
    assert_eq!(frames[0]["data"]["pending_callbacks"], 0);
    assert_eq!(frames[0]["data"]["state"], "waiting_input");
    assert_eq!(
        frames[1]["data"],
        json!({"call_id": "c1", "ok": false,
               "error": "callback tool pick failed: the user closed the dialog"})
    );
    assert_eq!(frames[3]["id"], "w1");
    assert_eq!(frames[3]["ok"], true);
    assert_eq!(worker.snapshot("w2", &sid)["pending"], json!([]));
}

#[test]
fn a_callback_without_an_answer_times_out_and_the_turn_goes_on() {
    let setup = callback_setup(1);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([tool_step(&[("c1", "pick", "{}")]), text("done")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("waiting_input", is_waiting);
    let waited = Instant::now();
    let (finished, _) = worker.until("the timeout", is_event("tool.finished"));
    assert!(waited.elapsed() >= Duration::from_millis(900));
    assert_eq!(
        finished["data"],
        json!({"call_id": "c1", "ok": false, "error": "callback tool pick got no result within 1 s"})
    );
    let (slot, _) = worker.until("the slot request", is_slot_request);
    assert_eq!(slot["data"]["cause"], "callback");
    let error = worker.refused("w1", &sid, "c1", json!({"result": "late"}));
    assert_eq!(error["code"], "stale");
    worker.grant(&slot);
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let report = frames
        .iter()
        .rev()
        .find(|f| is_event("internal.state")(f))
        .expect("the end report");
    assert_eq!(report["data"]["state"], "completed");
    assert_eq!(report["data"]["grants"], 2);
    assert_eq!(
        result_texts(&setup),
        [(
            "c1".to_owned(),
            false,
            "callback tool pick got no result within 1 s".to_owned()
        )]
    );
}

#[test]
fn an_interrupt_during_the_wait_resolves_the_call_and_skips_the_rest() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([tool_step(&[
        ("c1", "pick", "{}"),
        ("r1", "read", r#"{"path": "notes.txt"}"#),
    ])]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("waiting_input", is_waiting);
    worker.request("w1", "session.interrupt", &json!({"session": sid}));
    let (res, frames) = worker.until("the interrupt answer", is_res("w1"));
    assert_eq!(res["ok"], true);
    assert_eq!(
        finished_call(&frames, "c1"),
        json!({"call_id": "c1", "ok": false, "error": "[interrupted]"})
    );
    assert!(
        !frames
            .iter()
            .any(|f| f["type"] == "tool.started" && f["data"]["call_id"] == "r1")
    );
    let turn_end = frames
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("turn end");
    assert_eq!(turn_end["data"]["status"], "interrupted");
    assert_eq!(turn_end["data"]["stop"], "tool_use");
    assert_eq!(
        result_texts(&setup),
        [
            ("c1".to_owned(), false, "[interrupted]".to_owned()),
            (
                "r1".to_owned(),
                false,
                "[not run: the turn was interrupted]".to_owned()
            ),
        ]
    );
    let states = setup.records_of("state");
    assert_eq!(states[states.len() - 2]["state"], "waiting_input");
    assert_eq!(states[states.len() - 1]["reason"], "interrupted");
    let error = worker.refused("w2", &sid, "c1", json!({"result": "late"}));
    assert_eq!(error["code"], "stale");
    let error = worker.refused("w3", &sid, "r1", json!({"result": "late"}));
    assert_eq!(error["code"], "stale");
    assert_eq!(worker.snapshot("w4", &sid)["pending"], json!([]));
}

#[test]
fn a_grant_after_the_turn_ended_during_the_wait_lapses() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([tool_step(&[("c1", "pick", "{}"), ("c2", "pick", "{}")])]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("waiting_input", is_waiting);
    let res = worker.answer("w1", &sid, "c1", json!({"result": "a.md"}));
    assert_eq!(res["ok"], true);
    let (slot, _) = worker.until("the slot request", is_slot_request);
    worker.request("w2", "session.interrupt", &json!({"session": sid}));
    let (_, frames) = worker.until("the interrupt answer", is_res("w2"));
    assert!(
        !frames
            .iter()
            .any(|f| f["type"] == "tool.started" && f["data"]["call_id"] == "c2")
    );
    assert_eq!(
        result_texts(&setup),
        [
            ("c1".to_owned(), true, "a.md".to_owned()),
            (
                "c2".to_owned(),
                false,
                "[not run: the turn was interrupted]".to_owned()
            ),
        ]
    );
    assert_eq!(setup.last_state()["reason"], "interrupted");
    worker.grant(&slot);
    worker.idle(2);
    assert_eq!(setup.last_state()["reason"], "interrupted");
}

#[test]
fn empty_and_image_answers_are_stored_as_results() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([
        tool_step(&[("c1", "pick", "{}")]),
        tool_step(&[("c2", "pick", "{}")]),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));

    worker.until("first wait", is_waiting);
    let empty = json!({"session": sid, "call_id": "c1", "result": ""});
    worker.request("w1", "tool.result", &empty);
    let (slot, frames) = worker.until("the slot request", is_slot_request);
    assert_eq!(
        finished_call(&frames, "c1"),
        json!({"call_id": "c1", "ok": true,
               "result": "[callback tool pick returned an empty result]"})
    );
    worker.grant(&slot);

    worker.until("second wait", is_waiting);
    let parts = json!({"session": sid, "call_id": "c2",
                       "result": [{"type": "text", "text": ""},
                                  {"type": "image", "media_type": "image/png",
                                   "data": "iVBORw0KGgo="},
                                  {"type": "text", "text": "the chart"}]});
    worker.request("w2", "tool.result", &parts);
    let (slot, frames) = worker.until("the slot request", is_slot_request);
    assert!(frames.iter().any(|f| is_res("w2")(f) && f["ok"] == true));
    assert_eq!(
        finished_call(&frames, "c2"),
        json!({"call_id": "c2", "ok": true, "result": "the chart"})
    );
    let added = frames
        .iter()
        .find(|f| is_event("item.added")(f) && f["data"]["item"]["call_id"] == "c2")
        .expect("the result item");
    assert_eq!(added["data"]["item"]["content"][0]["bytes"], 8);
    worker.grant(&slot);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");

    let results = setup.records_of("tool_result");
    let image = &results[1];
    let item = image["id"].as_u64().expect("item id");
    let file = format!("files/{item}-2-image.png");
    assert_eq!(
        image["content"],
        json!([{"type": "image", "media_type": "image/png", "file": file},
               {"type": "text", "text": "the chart"}])
    );
    assert_eq!(
        fs::read(setup.dir().join(&file)).expect("the image file"),
        [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
}

#[test]
fn a_turn_timeout_during_the_wait_interrupts_the_call() {
    let setup = callback_setup(300);
    let fake = FakeProvider::start([tool_step(&[("c1", "pick", "{}")])]);
    let mut worker = spawn(&setup);
    let limits = Limits {
        turn_max_s: 1,
        ..limits()
    };
    worker.init(&init_frame(
        &setup,
        Some(profile(&fake.base_url())),
        None,
        limits,
    ));
    worker.until("waiting_input", is_waiting);
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "timeout");
    assert_eq!(
        finished_call(&frames, "c1"),
        json!({"call_id": "c1", "ok": false, "error": "[interrupted]"})
    );
    assert!(!frames.iter().any(is_slot_request));
    assert_eq!(setup.last_state()["reason"], "turn_timeout");
}

#[test]
fn a_sixth_identical_callback_call_ends_the_turn_without_a_slot_request() {
    let setup = callback_setup(300);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([tool_step(&[
        ("c1", "pick", "{}"),
        ("c2", "pick", "{}"),
        ("c3", "pick", "{}"),
        ("c4", "pick", "{}"),
        ("c5", "pick", "{}"),
        ("c6", "pick", "{}"),
    ])]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    for n in 1..=5 {
        worker.until("a wait", is_waiting);
        let answer = json!({"session": sid, "call_id": format!("c{n}"), "result": "a.md"});
        worker.request(&format!("w{n}"), "tool.result", &answer);
        let (slot, _) = worker.until("the slot request", is_slot_request);
        worker.grant(&slot);
    }
    worker.until("the last wait", is_waiting);
    let answer = json!({"session": sid, "call_id": "c6", "result": "a.md"});
    worker.request("w6", "tool.result", &answer);
    let (res, frames) = worker.until("the answer", is_res("w6"));
    assert_eq!(res["ok"], true, "{res}");
    let finished = frames
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("the turn ended");
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], "loop_detected");
    let quiet = frames_within(&worker, Duration::from_millis(300));
    assert!(!quiet.iter().any(is_slot_request), "{quiet:#?}");
    let results = result_texts(&setup);
    assert!(results[4].2.starts_with("a.md\n\n[ctx-agent: this call"));
    assert_eq!(results[5].2, "a.md");
}
