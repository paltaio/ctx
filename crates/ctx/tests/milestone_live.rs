//! Live Milestone 1 demo, ignored by default: a claude root agent spawns
//! a second claude agent through `ctx spawn`, both write the shared
//! workspace file and one advisory lock conflict is observed, `ctx ask`
//! round-trips twice (one answer inside the blocking window, one after a
//! detach), and the session ends with a schema-validated `ctx result`.
//! The same flow runs twice: once through the public crate API, once
//! through a JSONL wire client against the real `ctx serve` binary.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test milestone_live -- --ignored --test-threads 1`
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag and
//! destroy their sandboxes even when an assertion fails. Credentials are
//! copied as opaque bytes; their contents are never read or printed.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::{BTreeMap, VecDeque};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::sandbox::{DockerDriver, SESSION_LABEL, SandboxDriver};
use ctx::wire::{
    AgentStarted, AgentStatus, Event, Frame, FrameCodec, Hello, LockConflict, QuestionAnswer,
    QuestionAsked, ReqFrame, Request, ResFrame, SessionAttach, SessionKill, SessionResult,
    SessionState, Shutdown,
};
use ctx::{Ctx, EventStream, Session, SessionSpec};
use futures_util::{FutureExt, SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image and profile seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/wire.rs"]
mod common_wire;
use common_image::TEST_TAG;
use common_live::{LiveEngine, build_test_image, seed_state};
use common_wire::{connect, send_req};

const ANSWER_ONE: &str = "ember-falcon-42";
const ANSWER_TWO: &str = "granite-otter-7";
const SHARED_PATH: &str = "/workspace/shared.txt";

/// How long one narrative stage may take; each stage is at most a couple
/// of haiku turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const ROOT_PROMPT: &str = "\
You drive a scripted integration run. Follow the numbered steps exactly and in order. \
Run each ctx command as its own separate Bash tool call and wait for its output before \
the next step. Never run `ctx wait`.\n\
\n\
1. Use your Write tool to create the file /workspace/shared.txt containing exactly this \
single line: root-was-here\n\
2. Use your Bash tool to run exactly: ctx ask \"What is the first codeword?\"\n\
The command prints the first codeword; remember it.\n\
3. Use your Bash tool to run the following command, after replacing FIRST with the first \
codeword from step 2:\n\
ctx spawn --engine claude --model haiku --prompt \"First use your Read tool to read \
/workspace/shared.txt, then use your Edit tool to replace root-was-here with FIRST in that \
file. Then stop working. If any further message arrives later, reply with only the word \
acknowledged and run no tools.\"\n\
4. End your turn with the single word: spawned\n\
\n\
Handle every later message by its content:\n\
- A message about an advisory lock conflict: reply with only the word noted; run no tools.\n\
- A message starting with \"Agent a2 completed\": use your Bash tool to run exactly: \
ctx ask \"What is the second codeword?\" --block 5\n\
If it prints a detach notice, end your turn with the single word: waiting\n\
- A message starting with \"Answer to question\": the text after the colon is the second \
codeword. Use your Bash tool to run the following command, after replacing FIRST and SECOND \
with the first and second codewords:\n\
echo '{\"first_codeword\":\"FIRST\",\"second_codeword\":\"SECOND\",\"child_done\":true}' | ctx result\n\
Then end your turn with the single word: done\n";

fn result_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "first_codeword": {"type": "string"},
            "second_codeword": {"type": "string"},
            "child_done": {"type": "boolean"},
        },
        "required": ["first_codeword", "second_codeword", "child_done"],
        "additionalProperties": false,
    })
}

fn session_spec() -> SessionSpec {
    SessionSpec {
        engine: "claude".to_owned(),
        model: Some("haiku".to_owned()),
        effort: None,
        prompt: ROOT_PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        result_schema: Some(result_schema()),
        ..SessionSpec::default()
    }
}

/// One way of consuming a session's events and answering its questions:
/// the crate API or the wire protocol.
trait Flow {
    async fn next_event(&mut self) -> Event;
    async fn answer(&mut self, question_id: &str, answer: &str);
}

/// The events consumed so far and a cursor over them, so each expectation
/// matches strictly after the previous one.
#[derive(Default)]
struct Cursor {
    seen: Vec<Event>,
    pos: usize,
}

impl Cursor {
    fn scan<T>(&mut self, pick: impl Fn(&Event) -> Option<T>) -> Option<T> {
        while self.pos < self.seen.len() {
            let event = &self.seen[self.pos];
            self.pos += 1;
            if let Some(found) = pick(event) {
                return Some(found);
            }
        }
        None
    }
}

/// Consumes events until one past the cursor matches; panics past the
/// stage deadline.
async fn expect<T>(
    flow: &mut impl Flow,
    cursor: &mut Cursor,
    what: &str,
    pick: impl Fn(&Event) -> Option<T>,
) -> T {
    if let Some(found) = cursor.scan(&pick) {
        return found;
    }
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    loop {
        let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            panic!("timed out waiting for {what}; seen: {:#?}", cursor.seen);
        };
        let Ok(event) = tokio::time::timeout(remaining, flow.next_event()).await else {
            panic!("timed out waiting for {what}; seen: {:#?}", cursor.seen);
        };
        cursor.seen.push(event);
        if let Some(found) = cursor.scan(&pick) {
            return found;
        }
    }
}

fn state_change(event: &Event, state: SessionState) -> Option<()> {
    match event {
        Event::SessionState(s) if s.state == state => Some(()),
        _ => None,
    }
}

fn question_about(event: &Event, needle: &str) -> Option<QuestionAsked> {
    match event {
        Event::QuestionAsked(q) if q.prompt.contains(needle) => Some(q.clone()),
        _ => None,
    }
}

/// Drives the whole milestone narrative over one flow and returns the
/// session result.
async fn run_milestone(flow: &mut impl Flow) -> SessionResult {
    let mut cursor = Cursor::default();
    let root = expect(flow, &mut cursor, "the root agent start", |e| match e {
        Event::AgentStarted(a) if a.agent_id == "a1" => Some(a.clone()),
        _ => None,
    })
    .await;
    assert_eq!(
        root,
        AgentStarted {
            agent_id: "a1".to_owned(),
            parent_id: None,
            engine: "claude".to_owned(),
            model: "haiku".to_owned(),
            depth: 0,
        }
    );

    // Ask one: answered inside the blocking window, so the root reads the
    // answer from the helper's stdout mid-turn.
    let first = expect(flow, &mut cursor, "the first question", |e| {
        question_about(e, "first codeword")
    })
    .await;
    assert_eq!(first.agent_id, "a1");
    flow.answer(&first.question_id, ANSWER_ONE).await;
    eprintln!("question {} answered in-window", first.question_id);

    // The spawn command carries the delivered answer: proof the blocking
    // ask round-tripped inside the same turn.
    let spawn_command = expect(flow, &mut cursor, "the spawn command", |e| match e {
        Event::ToolStarted(t) if t.tool == "bash" => t.args["command"]
            .as_str()
            .filter(|c| c.contains("ctx spawn"))
            .map(str::to_owned),
        _ => None,
    })
    .await;
    assert!(
        spawn_command.contains(ANSWER_ONE),
        "the in-window answer reaches the root mid-turn: {spawn_command}"
    );
    assert!(
        spawn_command.contains("--model haiku"),
        "the spawn pins haiku: {spawn_command}"
    );

    let child = expect(flow, &mut cursor, "the child agent start", |e| match e {
        Event::AgentStarted(a) if a.agent_id == "a2" => Some(a.clone()),
        _ => None,
    })
    .await;
    assert_eq!(
        child,
        AgentStarted {
            agent_id: "a2".to_owned(),
            parent_id: Some("a1".to_owned()),
            engine: "claude".to_owned(),
            model: "haiku".to_owned(),
            depth: 1,
        }
    );

    // The child edits the file the root wrote: one observed lock conflict.
    let conflict = expect(flow, &mut cursor, "the lock conflict", |e| match e {
        Event::LockConflict(c) => Some(c.clone()),
        _ => None,
    })
    .await;
    assert_eq!(
        conflict,
        LockConflict {
            agent_id: "a2".to_owned(),
            path: SHARED_PATH.to_owned(),
            holder_agent: "a1".to_owned(),
        }
    );

    let finished = expect(flow, &mut cursor, "the child finish", |e| match e {
        Event::AgentFinished(f) if f.agent_id == "a2" => Some(f.clone()),
        _ => None,
    })
    .await;
    assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");

    // Ask two: the short --block lapses, the helper detaches, and the
    // root's turn ends before the answer exists.
    let second = expect(flow, &mut cursor, "the second question", |e| {
        question_about(e, "second codeword")
    })
    .await;
    assert_eq!(second.agent_id, "a1");
    expect(flow, &mut cursor, "the suspended session", |e| {
        state_change(e, SessionState::Suspended)
    })
    .await;
    flow.answer(&second.question_id, ANSWER_TWO).await;
    eprintln!("question {} answered after detach", second.question_id);

    // The late answer arrives as an injected user message starting a new
    // turn.
    expect(flow, &mut cursor, "the injected-answer turn", |e| {
        state_change(e, SessionState::Running)
    })
    .await;

    let result = expect(flow, &mut cursor, "the session result", |e| match e {
        Event::SessionResult(r) => Some(r.clone()),
        _ => None,
    })
    .await;
    expect(flow, &mut cursor, "the completed session", |e| {
        state_change(e, SessionState::Completed)
    })
    .await;
    result
}

/// Asserts the schema-validated result carries both delivered answers.
fn assert_result(result: &SessionResult) {
    let structured = result
        .structured
        .as_ref()
        .expect("the result validated against the schema");
    let first = structured["first_codeword"].as_str().unwrap();
    let second = structured["second_codeword"].as_str().unwrap();
    assert!(
        first.contains(ANSWER_ONE),
        "the blocking answer reaches the result: {first:?}"
    );
    assert!(
        second.contains(ANSWER_TWO),
        "the injected answer reaches the result: {second:?}"
    );
    assert_eq!(structured["child_done"], json!(true));
    eprintln!(
        "session result: text {:?}, structured {structured}",
        result.text
    );
}

/// Asserts the child's edit landed in the session workspace on the host.
fn assert_shared_file(state: &Path, sid: &str) {
    let shared = state
        .join("sessions")
        .join(sid)
        .join("workspace/shared.txt");
    let content = std::fs::read_to_string(&shared).expect("the shared file lands on the host");
    assert!(
        content.contains(ANSWER_ONE),
        "the child wrote the codeword into the shared file: {content:?}"
    );
}

struct CrateFlow {
    sess: Session,
    stream: EventStream,
}

impl Flow for CrateFlow {
    async fn next_event(&mut self) -> Event {
        self.stream
            .next()
            .await
            .expect("the event stream should stay readable")
    }

    async fn answer(&mut self, question_id: &str, answer: &str) {
        self.sess
            .answer(question_id, answer)
            .await
            .expect("the answer should apply");
    }
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn milestone_via_crate() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx.create_session(session_spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("crate session {sid} created");

    let mut flow = CrateFlow {
        sess: sess.clone(),
        stream: sess.events(),
    };
    let outcome = AssertUnwindSafe(async {
        let result = run_milestone(&mut flow).await;
        assert_result(&result);
        assert_shared_file(state.path(), &sid);
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

type Client = common_wire::Client<UnixStream>;

async fn next_frame(client: &mut Client) -> Frame {
    common_wire::next_frame(client, STAGE_WAIT).await
}

/// One request on a quiet connection: the next frame is its response.
async fn request(client: &mut Client, id: &str, req: &Request) -> ResFrame {
    send_req(client, id, req).await;
    let res = common_wire::next_res(client, STAGE_WAIT).await;
    assert_eq!(res.id, id);
    res
}

async fn hello(client: &mut Client) {
    common_wire::hello(client, STAGE_WAIT).await;
}

struct WireFlow {
    client: Client,
    /// Events read while waiting for a response, delivered before any
    /// further frame is read.
    deferred: VecDeque<Event>,
    next_req: u32,
}

impl Flow for WireFlow {
    async fn next_event(&mut self) -> Event {
        if let Some(event) = self.deferred.pop_front() {
            return event;
        }
        match next_frame(&mut self.client).await {
            Frame::Event(frame) => Event::decode(&frame.r#type, &frame.data).unwrap(),
            other => panic!("expected an event frame, got {other:?}"),
        }
    }

    async fn answer(&mut self, question_id: &str, answer: &str) {
        self.next_req += 1;
        let id = format!("ans{}", self.next_req);
        let req = Request::QuestionAnswer(QuestionAnswer {
            question_id: question_id.to_owned(),
            answer: json!(answer),
        });
        send_req(&mut self.client, &id, &req).await;
        let mut frames = Vec::new();
        let res = common_wire::next_res_collecting(&mut self.client, &mut frames, STAGE_WAIT).await;
        for frame in frames {
            self.deferred
                .push_back(Event::decode(&frame.r#type, &frame.data).unwrap());
        }
        assert_eq!(res.id, id);
        assert!(res.ok, "answer failed: {res:?}");
        assert_eq!(res.data, None, "question.answer returns no data");
    }
}

/// Replays the finished session from seq 0 on a fresh connection and
/// asserts the backfill carries the milestone's events.
async fn assert_attach_backfill(socket: &Path, sid: &str) {
    let mut client = connect(socket).await;
    hello(&mut client).await;
    let res = request(
        &mut client,
        "at",
        &Request::SessionAttach(SessionAttach {
            session: sid.to_owned(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(res.ok, "attach failed: {res:?}");
    let last_seq = res.data.unwrap()["last_seq"].as_u64().unwrap();
    assert!(last_seq > 0);
    let mut types = Vec::new();
    let mut expected = 1;
    loop {
        match next_frame(&mut client).await {
            Frame::Event(event) => {
                assert_eq!(event.sid, sid);
                assert_eq!(event.seq, expected, "the backfill is gapless");
                expected += 1;
                let done = event.seq == last_seq;
                types.push(event.r#type);
                if done {
                    break;
                }
            }
            other => panic!("expected an event frame, got {other:?}"),
        }
    }
    for needed in [
        "agent.started",
        "lock.conflict",
        "question.asked",
        "session.result",
    ] {
        assert!(
            types.iter().any(|t| t == needed),
            "the backfill carries {needed}: {types:?}"
        );
    }
}

/// Best-effort cleanup on a fresh connection: destroy the session's
/// sandbox, then stop the daemon.
async fn shutdown_daemon(socket: &Path, sid: &str) -> Result<(), String> {
    let stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("cannot connect for cleanup: {e}"))?;
    let mut client = Framed::new(stream, FrameCodec);
    let steps = [
        ("h", Request::Hello(Hello { proto: vec![1] })),
        (
            "kill",
            Request::SessionKill(SessionKill {
                session: sid.to_owned(),
            }),
        ),
        ("bye", Request::Shutdown(Shutdown {})),
    ];
    for (id, req) in steps {
        let frame = Frame::Req(ReqFrame::new(id, &req).map_err(|e| format!("encode failed: {e}"))?);
        client
            .send(&frame)
            .await
            .map_err(|e| format!("send failed: {e}"))?;
        loop {
            let item = tokio::time::timeout(Duration::from_mins(1), client.next())
                .await
                .map_err(|_| format!("timed out on cleanup {id}"))?
                .ok_or_else(|| format!("connection closed on cleanup {id}"))?
                .map_err(|e| format!("cleanup transport failed: {e}"))?
                .map_err(|e| format!("cleanup frame failed: {e}"))?;
            match item {
                Frame::Res(res) if res.id == id => {
                    if !res.ok {
                        return Err(format!("cleanup {id} refused: {res:?}"));
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Destroys any container still carrying the session label, for when
/// the daemon could not be asked to clean up.
async fn destroy_leftover_sandboxes(sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let leftover = driver
        .list(&format!("{SESSION_LABEL}={sid}"))
        .await
        .expect("the labeled containers should list");
    for info in leftover {
        eprintln!("destroying leaked sandbox {}", info.id.as_str());
        driver
            .destroy(&info.id)
            .await
            .expect("the sandbox should be destroyed");
    }
}

async fn wait_for_socket(socket: &Path, daemon: &mut tokio::process::Child) {
    for _ in 0..600 {
        if socket.exists() {
            return;
        }
        if let Some(status) = daemon.try_wait().unwrap() {
            panic!("the daemon exited before serving: {status:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the daemon socket never appeared");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn milestone_via_wire() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    std::fs::write(
        state.path().join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let socket = state.path().join("ctx.sock");
    let mut daemon = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--state-dir")
        .arg(state.path())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_for_socket(&socket, &mut daemon).await;

    let mut client = connect(&socket).await;
    hello(&mut client).await;
    let res = request(
        &mut client,
        "c1",
        &Request::SessionCreate(Box::new(session_spec())),
    )
    .await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    eprintln!("wire session {sid} created");

    let mut flow = WireFlow {
        client,
        deferred: VecDeque::new(),
        next_req: 0,
    };
    let outcome = AssertUnwindSafe(async {
        let result = run_milestone(&mut flow).await;
        assert_result(&result);
        assert_shared_file(state.path(), &sid);
        assert_attach_backfill(&socket, &sid).await;
    })
    .catch_unwind()
    .await;

    let cleanup = shutdown_daemon(&socket, &sid).await;
    let exited = tokio::time::timeout(Duration::from_mins(1), daemon.wait()).await;
    if exited.is_err() {
        let _ = daemon.start_kill();
        let _ = daemon.wait().await;
    }
    if let Err(reason) = &cleanup {
        eprintln!("daemon cleanup failed ({reason}); destroying the sandbox directly");
        destroy_leftover_sandboxes(&sid).await;
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    cleanup.expect("the daemon should kill the session and shut down");
    let status = exited
        .expect("the daemon should exit after shutdown")
        .unwrap();
    assert!(
        status.success(),
        "the daemon should exit cleanly: {status:?}"
    );
}
