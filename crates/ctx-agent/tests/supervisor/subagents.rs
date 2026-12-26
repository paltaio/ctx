//! Subagents end to end: a parent's agent calls, its children on other
//! dialects, and the wake-ups that bring each child's turn end back to the
//! parent, across worker kills, cancels, idle stops and restarts.

use super::fake::{chat_stream, responses_stream};
use super::*;

const TOKENS: Tokens = Tokens {
    input: 10,
    output: 4,
    cache_read: 0,
    cache_write: 0,
    reasoning: 0,
};

/// An Anthropic step that calls `calls`, each `(call_id, tool, args)`.
fn tool_step(calls: &[(&str, &str, &str)]) -> Reply {
    let blocks: Vec<Block> = calls
        .iter()
        .map(|(id, name, args)| Block::call(id, name, &[args]))
        .collect();
    Reply::sse(anthropic_stream(&blocks, "tool_use", TOKENS))
}

/// An Anthropic step that answers `text`.
fn text_step(text: &str) -> Reply {
    Reply::sse(anthropic_stream(
        &[Block::text(&[text])],
        "end_turn",
        TOKENS,
    ))
}

/// `frames` as a reply that sends nothing until `gate` exists, when given.
fn gated(mut frames: Vec<Frame>, gate: Option<&Path>) -> Reply {
    if let Some(gate) = gate {
        frames.insert(0, Frame::gate(gate));
    }
    Reply::sse(frames)
}

/// A Chat Completions step that answers `text` once `gate` exists.
fn chat_text(text: &str, gate: Option<&Path>) -> Reply {
    gated(chat_stream(&[Block::text(&[text])], "stop", TOKENS), gate)
}

/// A Responses step that answers `text` once `gate` exists.
fn responses_text(text: &str, gate: Option<&Path>) -> Reply {
    gated(responses_stream(&[Block::text(&[text])], TOKENS), gate)
}

/// A file in the test's directory that opens the gates on it once it
/// exists.
fn gate(env: &Env, name: &str) -> PathBuf {
    env.tmp.path().join(name)
}

fn open(gate: &Path) {
    fs::write(gate, "").expect("the gate file");
}

/// The test's configuration plus the profiles `chat` and `resp`, each on
/// a fake provider of its own, on the Chat Completions and Responses
/// dialects.
struct Family {
    env: Env,
    chat: FakeProvider,
    resp: FakeProvider,
}

impl Family {
    fn new(limits: &str) -> Self {
        let chat = FakeProvider::start([]);
        let resp = FakeProvider::start([]);
        let tables = format!(
            "[providers.chat]\ndialect = \"chat\"\nbase_url = \"{}\"\n\
             default_model = \"fake-model\"\n\n[providers.resp]\ndialect = \"responses\"\n\
             base_url = \"{}\"\ndefault_model = \"fake-model\"\n",
            chat.base_url(),
            resp.base_url()
        );
        Self {
            env: Env::with_tables("subagents = true", limits, &tables),
            chat,
            resp,
        }
    }
}

fn spawn_args(prompt: &str, provider: &str) -> String {
    json!({"prompt": prompt, "provider": provider}).to_string()
}

fn is_child_finished<'a>(parent: &'a str, child: &'a str) -> impl Fn(&Value) -> bool + 'a {
    move |f| is_event(parent, "child.finished")(f) && f["data"]["child"] == child
}

fn is_turn_end(sid: &str, turn: u64) -> impl Fn(&Value) -> bool + '_ {
    move |f| is_event(sid, "turn.finished")(f) && f["data"]["turn"] == turn
}

fn is_result<'a>(sid: &'a str, call_id: &'a str) -> impl Fn(&Value) -> bool + 'a {
    move |f| is_event(sid, "tool.finished")(f) && f["data"]["call_id"] == call_id
}

/// The `child` and `child_turn` of every wake-up item of `sid`, and its
/// text, in file order.
fn wake_items(env: &Env, sid: &str) -> Vec<(String, u64, String)> {
    env.records(sid)
        .into_iter()
        .filter(|r| r["k"] == "user" && r["origin"] == "wake")
        .map(|r| {
            (
                r["child"].as_str().expect("child").to_owned(),
                r["child_turn"].as_u64().expect("child_turn"),
                r["content"][0]["text"].as_str().expect("text").to_owned(),
            )
        })
        .collect()
}

/// Waits for the first `child.started` on `parent` and returns the child.
fn next_child(client: &mut Client, parent: &str) -> Value {
    let (started, _) = client.until("a child", is_event(parent, "child.started"));
    started["data"].clone()
}

/// The data of the result of `call_id` among the frames `client` read.
fn result_of(client: &Client, sid: &str, call_id: &str) -> Value {
    let found = client.seen.iter().find(|f| is_result(sid, call_id)(f));
    found.expect("the call's result")["data"].clone()
}

/// The first frame `client` read or reads that `matches`.
fn seen_or_until(client: &mut Client, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
    match client.seen.iter().find(|f| matches(f)) {
        Some(frame) => frame.clone(),
        None => client.until(what, matches).0,
    }
}

fn child_finished_count(client: &Client, parent: &str) -> usize {
    client
        .seen
        .iter()
        .filter(|f| is_event(parent, "child.finished")(f))
        .count()
}

#[test]
fn a_parent_is_woken_once_per_child_turn_across_dialects_and_a_worker_kill() {
    let family = Family::new("");
    let env = &family.env;
    let beta_gate = gate(env, "beta");
    let parent_gate = gate(env, "parent");
    family.chat.push(chat_text("alpha result", None));
    family
        .resp
        .push(responses_text("beta result", Some(&beta_gate)));
    let alpha_args =
        json!({"prompt": "do alpha", "provider": "chat", "title": "alpha"}).to_string();
    let beta_args = spawn_args("do beta", "resp");
    env.fake.push(tool_step(&[
        ("c1", "agent_spawn", &alpha_args),
        ("c2", "agent_spawn", &beta_args),
    ]));
    env.fake.push(text_step("spawned"));
    env.fake.push(gated(
        anthropic_stream(&[Block::text(&["never"])], "end_turn", TOKENS),
        Some(&parent_gate),
    ));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let first = next_child(&mut client, &parent);
    assert_eq!(first["provider"], "chat");
    assert_eq!(first["model"], "fake-model");
    assert_eq!(first["title"], "alpha");
    let alpha = first["child"].as_str().expect("child").to_owned();
    let second = next_child(&mut client, &parent);
    assert_eq!(second["provider"], "resp");
    let beta = second["child"].as_str().expect("child").to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    assert_eq!(
        result_of(&client, &parent, "c1")["result"],
        format!(
            "Started subagent {alpha} (chat / fake-model). Its result will arrive as a message \
             when it finishes."
        )
    );

    let woken = seen_or_until(
        &mut client,
        "alpha's wake-up",
        is_child_finished(&parent, &alpha),
    );
    assert_eq!(
        woken["data"],
        json!({"agent_id": parent, "child": alpha, "child_turn": 1, "status": "completed"})
    );
    let started = seen_or_until(&mut client, "the wake turn", |f| {
        is_event(&parent, "turn.started")(f) && f["data"]["turn"] == 2
    });
    assert_eq!(started["data"]["cause"], "wake");
    let worker = worker_pid(sup.id(), &parent, None);
    stepping(worker);
    signal(worker, Signal::SIGKILL);
    client.until("the worker's crash", is_event(&parent, "engine.died"));
    open(&parent_gate);
    assert_eq!(child_finished_count(&client, &parent), 1);
    open(&beta_gate);
    client.until("beta's wake-up", is_child_finished(&parent, &beta));
    seen_or_until(
        &mut client,
        "the parent's third turn",
        is_turn_end(&parent, 3),
    );

    assert_eq!(
        wake_items(env, &parent),
        [
            (
                alpha.clone(),
                1,
                format!("[subagent {alpha} finished: completed]\nalpha result")
            ),
            (
                beta.clone(),
                1,
                format!("[subagent {beta} finished: completed]\nbeta result")
            ),
        ]
    );
    assert_eq!(child_finished_count(&client, &parent), 2);
    let chat = family.chat.requests();
    assert_eq!(chat[0].path, "/chat/completions");
    assert!(chat[0].json().to_string().contains("do alpha"));
    assert_eq!(family.resp.requests()[0].path, "/responses");
    let parent_requests = env.fake.requests();
    let wake_turn = parent_requests
        .iter()
        .map(|r| r.json().to_string())
        .find(|body| body.contains("alpha result"))
        .expect("a request that carries alpha's answer");
    assert!(wake_turn.contains(&format!("[subagent {alpha} finished: completed]")));
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn a_cancelled_child_wakes_nobody_after_a_restart() {
    let family = Family::new("");
    let env = &family.env;
    family
        .chat
        .push(chat_text("never", Some(&gate(env, "never"))));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("wait", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    family.chat.wait_requests(1, WAIT);
    let cancel = json!({ "id": kid }).to_string();
    env.fake.push(tool_step(&[("c2", "agent_cancel", &cancel)]));
    env.fake.push(text_step("cancelled"));
    client.ok(
        "session.send",
        &json!({"session": parent, "text": "stop it"}),
    );
    let (result, _) = client.until("the cancel's result", is_result(&parent, "c2"));
    assert_eq!(
        result["data"],
        json!({"call_id": "c2", "ok": true, "result": format!("Cancelled {kid} and its subagents.")})
    );
    client.until("the cancelling turn", is_turn_end(&parent, 2));
    let last = env.last_state(&kid);
    assert_eq!(last["state"], "killed");
    assert_eq!(last["status"], "interrupted");
    assert_eq!(last["wake"], false);
    client.ok("session.list", &json!({}));
    assert_eq!(child_finished_count(&client, &parent), 0);
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());

    let (mut sup, mut client) = stdio(env, Hold::None);
    client.ok("session.attach", &json!({ "session": parent }));
    client.ok("session.send", &json!({"session": parent, "text": "news?"}));
    client.until("the next turn", is_turn_end(&parent, 3));
    assert!(!env.records(&parent).iter().any(|r| r["origin"] == "wake"));
    assert_eq!(child_finished_count(&client, &parent), 0);
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn a_wake_up_for_a_parent_stopped_as_idle_runs_on_the_start_grant() {
    let family = Family::new("worker_idle_s = 0");
    let env = &family.env;
    let alpha_gate = gate(env, "alpha");
    family
        .chat
        .push(chat_text("alpha result", Some(&alpha_gate)));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("do alpha", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    env.fake.push(text_step("thanks"));
    let (mut sup, mut client) = stdio_unready(env, Hold::None, Stdio::piped());
    let lines = log_lines(&mut sup);
    client.hello(None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    poll("the parent's idle stop", || {
        (!has_worker(sup.id(), &parent)).then_some(())
    });
    assert_eq!(child_finished_count(&client, &parent), 0);
    open(&alpha_gate);
    client.until("alpha's wake-up", is_child_finished(&parent, &kid));
    let (started, _) = client.until("the wake turn", is_event(&parent, "turn.started"));
    assert_eq!(started["data"]["cause"], "wake");
    client.until("the wake turn's end", is_turn_end(&parent, 2));

    let records = env.records(&parent);
    let queued = records
        .iter()
        .position(|r| r["k"] == "queued" && r["origin"] == "wake")
        .expect("the wake-up appended while the parent had no worker");
    assert_eq!(records[queued]["child"], kid.as_str());
    let q = records[queued]["q"].clone();
    assert_eq!(records[queued + 1]["k"], "state");
    assert_eq!(records[queued + 1]["state"], "running");
    assert_eq!(records[queued + 1]["turn"], 2);
    assert_eq!(records[queued + 2]["k"], "user");
    assert_eq!(records[queued + 2]["q"], json!([q]));
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
    let slot = format!("session {parent}: worker");
    let asked: Vec<String> = lines
        .try_iter()
        .filter(|line| line.contains(&slot) && line.contains("asks for a run slot"))
        .collect();
    assert_eq!(asked, Vec::<String>::new());
}

#[test]
fn an_interrupt_during_an_agent_cancel_is_answered_at_once() {
    let family = Family::new("");
    let env = &family.env;
    let shell = json!({"command": "trap '' TERM; touch ready; sleep 30"}).to_string();
    family.chat.push(Reply::sse(chat_stream(
        &[Block::call("call_s", "shell", &[&shell])],
        "tool_calls",
        TOKENS,
    )));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("hang", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    let ready = env.tmp.path().join("work/ready");
    poll("the child's shell", || ready.exists().then_some(()));
    let cancel = json!({ "id": kid }).to_string();
    env.fake.push(tool_step(&[("c2", "agent_cancel", &cancel)]));
    client.ok(
        "session.send",
        &json!({"session": parent, "text": "stop it"}),
    );
    client.until("the cancel call", |f| {
        is_event(&parent, "tool.started")(f) && f["data"]["call_id"] == "c2"
    });
    let asked = Instant::now();
    let (res, before) = client.call("session.interrupt", &json!({ "session": parent }));
    assert!(asked.elapsed() < KILL_AFTER, "{:?}", asked.elapsed());
    assert_eq!(res["ok"], true, "{res}");
    let result = before
        .iter()
        .find(|f| is_result(&parent, "c2")(f))
        .expect("the cancel's result");
    assert_eq!(
        result["data"],
        json!({"call_id": "c2", "ok": false,
               "error": "[not finished: the turn ended before agent_cancel was answered; it may \
                         have taken effect. Call agent_status to check.]"})
    );
    assert!(finished_with(&before, &parent, "interrupted"));
    poll("the child's end", || {
        (env.last_state(&kid)["state"] == "killed").then_some(())
    });
    assert_eq!(env.last_state(&kid)["wake"], false);
    client.ok("session.list", &json!({}));
    assert_eq!(child_finished_count(&client, &parent), 0);
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn a_child_cut_by_a_stdio_shutdown_wakes_its_parent_under_the_next_supervisor() {
    let family = Family::new("");
    let env = &family.env;
    family
        .chat
        .push(chat_text("never", Some(&gate(env, "never"))));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("wait", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    family.chat.wait_requests(1, WAIT);
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
    let last = env.last_state(&kid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");

    env.fake.push(text_step("noted"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    client.ok("session.attach", &json!({ "session": parent }));
    client.ok("session.send", &json!({"session": parent, "text": "news?"}));
    let (started, _) = client.until("the parent's next turn", is_event(&parent, "turn.started"));
    assert_eq!(started["data"]["inputs"].as_array().map(Vec::len), Some(2));
    client.until("its end", is_turn_end(&parent, 2));
    assert_eq!(
        wake_items(env, &parent),
        [(
            kid.clone(),
            1,
            format!("[subagent {kid} finished: interrupted]")
        )]
    );
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn a_childs_compact_turn_wakes_nobody() {
    let family = Family::new("");
    let env = &family.env;
    family.chat.push(chat_text("alpha result", None));
    family.chat.set_default(Some(chat_text("summary", None)));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("do alpha", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("alpha's wake-up", is_child_finished(&parent, &kid));
    client.until("the wake turn", is_turn_end(&parent, 2));
    client.ok("session.attach", &json!({ "session": kid }));
    client.ok("session.compact", &json!({ "session": kid }));
    let (started, _) = client.until("the compact turn", is_event(&kid, "turn.started"));
    assert_eq!(started["data"]["cause"], "compact");
    client.until("its end", is_turn_end(&kid, 2));
    client.ok("session.list", &json!({}));
    assert_eq!(child_finished_count(&client, &parent), 1);
    assert_eq!(wake_items(env, &parent).len(), 1);
    assert!(
        env.records(&kid)
            .iter()
            .any(|r| r["k"] == "state" && r["turn"] == 2 && r["compact"] == true)
    );
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn agent_calls_meet_the_caps_and_the_subagent_checks() {
    let family = Family::new("max_depth = 1\nmax_live_children = 1");
    let env = &family.env;
    family
        .chat
        .push(chat_text("never", Some(&gate(env, "never"))));
    let stranger = "s00000000000000000000";
    let status_one = json!({ "id": stranger }).to_string();
    let send = json!({"id": stranger, "message": "hi"}).to_string();
    env.fake.push(tool_step(&[
        ("c3", "agent_spawn", &spawn_args("elsewhere", "nowhere")),
        ("c1", "agent_spawn", &spawn_args("wait", "chat")),
        ("c2", "agent_spawn", &spawn_args("more", "chat")),
        ("c4", "agent_status", "{}"),
        ("c5", "agent_status", &status_one),
        ("c6", "agent_send", &send),
    ]));
    env.fake.push(text_step("done"));
    let (mut sup, mut client) = stdio(env, Hold::None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the turn", is_turn_end(&parent, 1));
    let result = |call_id: &str| result_of(&client, &parent, call_id);
    assert_eq!(
        result("c2")["error"],
        "subagent limit reached: max_live_children = 1"
    );
    assert_eq!(
        result("c3")["error"],
        "unknown provider profile nowhere; configured: chat, fake, keyed, resp"
    );
    let listed = result("c4")["result"].as_str().expect("a list").to_owned();
    assert!(
        listed.starts_with(&format!("{kid}  ")) && listed.ends_with("  chat/fake-model  wait"),
        "{listed}"
    );
    let not_child = format!("{stranger} is not a subagent of this session");
    assert_eq!(result("c5")["error"], not_child.as_str());
    assert_eq!(result("c6")["error"], not_child.as_str());
    let child_req = family.chat.wait_requests(1, WAIT)[0].json();
    let tools: Vec<String> = child_req["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(tools, ["read", "write", "edit", "shell"]);
    let child_system = child_req["messages"][0]["content"]
        .as_str()
        .expect("child system");
    assert!(!child_system.contains("agent_spawn") && !child_system.contains("subagent"));
    let parent_req = env.fake.requests()[0].json();
    let parent_tools = parent_req["tools"].to_string();
    assert!(parent_tools.contains("agent_spawn"));
    let parent_system = parent_req["system"][0]["text"]
        .as_str()
        .expect("parent system");
    assert!(parent_system.contains("agent_spawn"));
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn subagents_are_off_by_default_and_follow_config_and_request() {
    let env = Env::new("");
    let (mut sup, mut client) = stdio(&env, Hold::None);
    env.fake.push(text_step("default off"));
    let off = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "input": "go"}),
    )["session"]
        .as_str()
        .expect("sid")
        .to_owned();
    client.until("off turn", is_turn_end(&off, 1));
    env.fake.push(text_step("explicit on"));
    let on = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "subagents": true, "input": "go"}),
    )["session"]
        .as_str()
        .expect("sid")
        .to_owned();
    client.until("on turn", is_turn_end(&on, 1));
    let requests = env.fake.requests();
    assert_eq!(requests.len(), 2);
    let off_req = requests[0].json();
    let off_tools: Vec<&str> = off_req["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(off_tools, ["read", "write", "edit", "shell"]);
    let off_sys = off_req["system"][0]["text"].as_str().expect("system");
    assert!(!off_sys.contains("agent_spawn") && !off_sys.contains("subagent"));
    let on_req = requests[1].json();
    assert!(on_req["tools"].to_string().contains("agent_spawn"));
    let on_sys = on_req["system"][0]["text"].as_str().expect("system");
    assert!(on_sys.contains("agent_spawn"));
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

#[test]
fn ending_a_root_wakes_no_member_for_a_grandchild_without_a_worker() {
    let mut family = Family::new("");
    family.env.backoff_ms = "60000";
    let env = &family.env;
    let (mut sup, mut client) = stdio(env, Hold::None);
    let root = client.create(env, None);
    let child = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "parent": root}),
    )["session"]
        .as_str()
        .expect("child")
        .to_owned();
    env.fake.push(never_step(env));
    let grandchild = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "parent": child, "input": "go"}),
    )["session"]
        .as_str()
        .expect("grandchild")
        .to_owned();
    let worker = worker_pid(sup.id(), &grandchild, None);
    stepping(worker);
    signal(worker, Signal::SIGKILL);
    client.until("the crash", is_event(&grandchild, "engine.died"));
    assert_eq!(env.last_state(&grandchild)["state"], "running");

    let ended = client.ok("session.end", &json!({ "session": root }));
    assert_eq!(ended, json!({"skipped": []}));
    client.ok("session.list", &json!({}));
    let last = env.last_state(&grandchild);
    assert_eq!(last["state"], "killed");
    assert_eq!(last["status"], "interrupted");
    assert_eq!(env.last_state(&child)["state"], "killed");
    assert_eq!(child_finished_count(&client, &child), 0);
    assert!(
        !env.records(&child)
            .iter()
            .any(|r| r["k"] == "queued" || r["origin"] == "wake")
    );
    assert!(!has_worker(sup.id(), &child));
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}

/// An Anthropic step that never ends: it waits on a gate nothing opens.
fn never_step(env: &Env) -> Reply {
    gated(
        anthropic_stream(&[Block::text(&["never"])], "end_turn", TOKENS),
        Some(&gate(env, "never")),
    )
}

#[test]
fn a_child_worker_killed_after_its_turn_end_record_wakes_an_idle_parent() {
    let family = Family::new("worker_idle_s = 0");
    let env = &family.env;
    let alpha_gate = gate(env, "alpha");
    family
        .chat
        .push(chat_text("alpha result", Some(&alpha_gate)));
    env.fake.push(tool_step(&[(
        "c1",
        "agent_spawn",
        &spawn_args("do alpha", "chat"),
    )]));
    env.fake.push(text_step("spawned"));
    env.fake.push(text_step("thanks"));
    let mut sup = env
        .command("stdio", Hold::None)
        .env("CTX_AGENT_TEST_TURN_END_PAUSE_MS", "3000")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("stdio starts");
    let mut client = Client::stdio(&mut sup);
    client.hello(None);
    let parent = client.create(env, Some("go"));
    let kid = next_child(&mut client, &parent)["child"]
        .as_str()
        .expect("child")
        .to_owned();
    client.until("the spawning turn", is_turn_end(&parent, 1));
    poll("the parent's idle stop", || {
        (!has_worker(sup.id(), &parent)).then_some(())
    });
    let worker = worker_pid(sup.id(), &kid, None);
    open(&alpha_gate);
    poll("the child's turn-end record", || {
        env.last_state_or_none(&kid)
            .is_some_and(|r| r["status"] == "completed")
            .then_some(())
    });
    signal(worker, Signal::SIGKILL);
    let (woken, _) = client.until("the wake-up", is_child_finished(&parent, &kid));
    assert_eq!(woken["data"]["child_turn"], 1);
    let started = seen_or_until(&mut client, "the wake turn", |f| {
        is_event(&parent, "turn.started")(f) && f["data"]["turn"] == 2
    });
    assert_eq!(started["data"]["cause"], "wake");
    assert_eq!(
        wake_items(env, &parent),
        [(
            kid.clone(),
            1,
            format!("[subagent {kid} finished: completed]\nalpha result")
        )]
    );
    client.close_stdin();
    assert!(wait_exit(&mut sup).success());
}
