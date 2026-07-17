//! Live Milestone 1 demo, ignored by default: a root agent spawns a
//! second agent of the same engine through `ctx spawn`, both write the
//! shared workspace file and one advisory lock conflict is observed,
//! `ctx ask` round-trips twice (one answer inside the blocking window,
//! one after a detach), and the session ends with a schema-validated
//! `ctx result`. The claude demo runs twice - once through the public
//! crate API, once through a JSONL wire client against the real
//! `ctx serve` binary - and the codex demo re-runs the same narrative
//! through the crate API, phrased for codex's native tool names. A
//! fourth test crosses engines: a claude root spawns a codex child and
//! reads the file it wrote into the shared workspace.
//!
//! Run explicitly (needs a logged-in host claude, a logged-in host
//! codex - `CODEX_HOME` is honored - and the sandbox image build
//! context):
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
use ctx::sandbox::{DeploymentScope, DockerDriver, SESSION_LABEL, STATE_DIR_LABEL, SandboxDriver};
use ctx::wire::{
    AgentSource, AgentStarted, AgentStatus, Event, Frame, FrameCodec, Hello, LockConflict,
    QuestionAnswer, QuestionAsked, ReqFrame, Request, ResFrame, SessionAttach, SessionKill,
    SessionResult, SessionState, Shutdown,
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
use common_live::{LiveEngine, build_test_image, seed_engine, seed_state};
use common_wire::{connect, send_req};

const ANSWER_ONE: &str = "ember-falcon-42";
const ANSWER_TWO: &str = "granite-otter-7";
const SHARED_PATH: &str = "/workspace/shared.txt";

/// How long one narrative stage may take; each stage is at most a couple
/// of cheap-model turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The engine-specific strings the shared demo is assembled from: every
/// engine runs the same numbered narrative, phrased for its native tool
/// names and pinning its cheap model (and, for codex, low effort) on
/// both the root and the spawned child.
struct Demo {
    engine: &'static str,
    model: &'static str,
    effort: Option<&'static str>,
    /// The engine's file-creation tool, as the prompt names it.
    write_tool: &'static str,
    /// The engine's shell tool, as the prompt names it.
    shell_tool: &'static str,
    /// The child's whole prompt, phrased for the engine's tools; the
    /// root replaces FIRST with the delivered codeword.
    child_prompt: &'static str,
}

impl Demo {
    fn claude() -> Self {
        Self {
            engine: "claude",
            model: "haiku",
            effort: None,
            write_tool: "Write tool",
            shell_tool: "Bash tool",
            child_prompt: "First use your Read tool to read /workspace/shared.txt, then use \
                your Edit tool to replace root-was-here with FIRST in that file. Then stop \
                working. If any further message arrives later, reply with only the word \
                acknowledged and run no tools.",
        }
    }

    fn codex() -> Self {
        Self {
            engine: "codex",
            model: "gpt-5.4-mini",
            effort: Some("low"),
            write_tool: "apply_patch tool",
            shell_tool: "shell tool",
            child_prompt: "First read /workspace/shared.txt, then use your apply_patch tool \
                to replace root-was-here with FIRST in that file. Then stop working. If any \
                further message arrives later, reply with only the word acknowledged and run \
                no tools.",
        }
    }

    fn live(&self) -> LiveEngine {
        match self.engine {
            "claude" => LiveEngine::claude(),
            _ => LiveEngine::codex(),
        }
    }

    /// The spawn flags the root is told to pass, pinning the child's
    /// engine, model, and effort.
    fn spawn_flags(&self) -> String {
        match self.effort {
            Some(effort) => format!(
                "--engine {} --model {} --effort {effort}",
                self.engine, self.model
            ),
            None => format!("--engine {} --model {}", self.engine, self.model),
        }
    }

    fn root_prompt(&self) -> String {
        let Self {
            write_tool,
            shell_tool,
            child_prompt,
            ..
        } = self;
        format!(
            "You drive a scripted integration run. Follow the numbered steps exactly and in \
             order. Run each ctx command as its own separate {shell_tool} call and wait for \
             its output before the next step. Never run `ctx wait`.\n\
             \n\
             1. Use your {write_tool} to create the file /workspace/shared.txt containing \
             exactly this single line: root-was-here\n\
             2. Use your {shell_tool} to run exactly: ctx ask \"What is the first codeword?\"\n\
             The command prints the first codeword; remember it.\n\
             3. Use your {shell_tool} to run the following command, after replacing FIRST \
             with the first codeword from step 2:\n\
             ctx spawn {flags} --prompt \"{child_prompt}\"\n\
             4. End your turn with the single word: spawned\n\
             \n\
             Handle every later message by its content:\n\
             - A message about an advisory lock conflict: reply with only the word noted; \
             run no tools.\n\
             - A message starting with \"Agent a2 completed\": use your {shell_tool} to run \
             exactly: ctx ask \"What is the second codeword?\" --block 5\n\
             If it prints a detach notice, end your turn with the single word: waiting\n\
             - A message starting with \"Answer to question\": the text after the colon is \
             the second codeword. Use your {shell_tool} to run the following command, after \
             replacing FIRST and SECOND with the first and second codewords:\n\
             echo '{{\"first_codeword\":\"FIRST\",\"second_codeword\":\"SECOND\",\
             \"child_done\":true}}' | ctx result\n\
             Then end your turn with the single word: done\n",
            flags = self.spawn_flags(),
        )
    }

    fn spec(&self) -> SessionSpec {
        SessionSpec {
            engine: self.engine.to_owned(),
            model: Some(self.model.to_owned()),
            effort: self.effort.map(str::to_owned),
            prompt: self.root_prompt(),
            profiles: BTreeMap::from([(self.engine.to_owned(), "default".to_owned())]),
            result_schema: Some(result_schema()),
            ..SessionSpec::default()
        }
    }
}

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
        Event::QuestionAsked(q) if q.questions.iter().any(|s| s.prompt.contains(needle)) => {
            Some(q.clone())
        }
        _ => None,
    }
}

/// Consumes events until the agent's start and asserts its identity:
/// parentage, depth, and the demo's engine and model.
async fn expect_agent_started(
    flow: &mut impl Flow,
    cursor: &mut Cursor,
    demo: &Demo,
    agent_id: &str,
    parent_id: Option<&str>,
    depth: u32,
) {
    let what = format!("the {agent_id} agent start");
    let started = expect(flow, cursor, &what, |e| match e {
        Event::AgentStarted(a) if a.agent_id == agent_id => Some(a.clone()),
        _ => None,
    })
    .await;
    assert_eq!(
        started,
        AgentStarted {
            agent_id: agent_id.to_owned(),
            parent_id: parent_id.map(str::to_owned),
            engine: demo.engine.to_owned(),
            source: AgentSource::Ctx,
            model: Some(demo.model.to_owned()),
            name: None,
            depth,
            definition: None,
            phase_index: None,
            phase_title: None,
        }
    );
}

/// The two observations proving one spawn: the root's `ctx spawn`
/// command and the child's start.
enum SpawnObs {
    Command(String),
    Child(AgentStarted),
}

/// Consumes events until both the root's `ctx spawn` command and the
/// child agent's start are seen, then asserts the demo's pins on both.
/// The pair arrives in either order: claude announces the tool call
/// before the command runs, while codex reports a command item only
/// once the command finished, after the spawn took effect.
async fn expect_spawn(flow: &mut impl Flow, cursor: &mut Cursor, demo: &Demo) {
    let mut spawn_command = None;
    let mut child = None;
    while spawn_command.is_none() || child.is_none() {
        let seen = expect(
            flow,
            cursor,
            "the spawn command and the child start",
            |e| match e {
                Event::ToolStarted(t) if t.tool == "bash" => t.args["command"]
                    .as_str()
                    .filter(|c| c.contains("ctx spawn"))
                    .map(|c| SpawnObs::Command(c.to_owned())),
                Event::AgentStarted(a) if a.agent_id == "a2" => Some(SpawnObs::Child(a.clone())),
                _ => None,
            },
        )
        .await;
        match seen {
            SpawnObs::Command(command) => spawn_command = Some(command),
            SpawnObs::Child(started) => child = Some(started),
        }
    }
    let spawn_command = spawn_command.unwrap();
    assert!(
        spawn_command.contains(ANSWER_ONE),
        "the in-window answer reaches the root mid-turn: {spawn_command}"
    );
    assert!(
        spawn_command.contains(&format!("--model {}", demo.model)),
        "the spawn pins the cheap model: {spawn_command}"
    );
    if let Some(effort) = demo.effort {
        assert!(
            spawn_command.contains(&format!("--effort {effort}")),
            "the spawn pins the effort: {spawn_command}"
        );
    }
    assert_eq!(
        child.unwrap(),
        AgentStarted {
            agent_id: "a2".to_owned(),
            parent_id: Some("a1".to_owned()),
            engine: demo.engine.to_owned(),
            source: AgentSource::Ctx,
            model: Some(demo.model.to_owned()),
            name: None,
            depth: 1,
            definition: None,
            phase_index: None,
            phase_title: None,
        }
    );
}

/// Drives the whole milestone narrative over one flow and returns the
/// session result.
async fn run_milestone(flow: &mut impl Flow, demo: &Demo) -> SessionResult {
    let mut cursor = Cursor::default();
    expect_agent_started(flow, &mut cursor, demo, "a1", None, 0).await;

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
    expect_spawn(flow, &mut cursor, demo).await;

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
    print_usage(&cursor.seen);
    result
}

/// Sums the engine-reported usage events consumed so far and prints the
/// totals to the test log.
fn print_usage(seen: &[Event]) {
    let mut input = 0u64;
    let mut output = 0u64;
    for event in seen {
        if let Event::Usage(u) = event {
            input += u.input_tokens;
            output += u.output_tokens;
        }
    }
    eprintln!("live usage: {input} in / {output} out tokens");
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
            .answer(question_id, json!(answer))
            .await
            .expect("the answer should apply");
    }
}

fn test_config(state: &Path) -> Config {
    Config {
        state_dir: state.to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    }
}

/// Runs the whole milestone narrative on one engine through the public
/// crate API.
async fn milestone_crate(demo: &Demo) {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&demo.live()).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(demo.spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("crate session {sid} created on {}", demo.engine);

    let mut flow = CrateFlow {
        sess: sess.clone(),
        stream: sess.events(),
    };
    let outcome = AssertUnwindSafe(async {
        let result = run_milestone(&mut flow, demo).await;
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

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn milestone_via_crate() {
    milestone_crate(&Demo::claude()).await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn milestone_codex_via_crate() {
    milestone_crate(&Demo::codex()).await;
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
            answers: json!(answer),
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
        ("h", Request::Hello(Hello { proto: vec![2] })),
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

/// Destroys any container of this state dir's deployment still carrying
/// the session label, for when the daemon could not be asked to clean
/// up.
async fn destroy_leftover_sandboxes(state_dir: &Path, sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let digest = DeploymentScope::resolve(state_dir).digest;
    let leftover = driver
        .list(&[
            format!("{SESSION_LABEL}={sid}"),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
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

    let demo = Demo::claude();
    let mut client = connect(&socket).await;
    hello(&mut client).await;
    let res = request(
        &mut client,
        "c1",
        &Request::SessionCreate(Box::new(demo.spec())),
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
        let result = run_milestone(&mut flow, &demo).await;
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
        destroy_leftover_sandboxes(state.path(), &sid).await;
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

const CROSS_LINE: &str = "codex-crossed-over";
const CROSS_PATH: &str = "/workspace/from-codex.txt";

const CROSS_PROMPT: &str = "\
You drive a scripted integration run. Follow the numbered steps exactly and in order. Run \
each ctx command as its own separate Bash tool call and wait for its output before the \
next step. Never run `ctx wait`.\n\
\n\
1. Use your Bash tool to run exactly: ctx spawn --engine codex --model gpt-5.4-mini \
--effort low --prompt \"Create the file /workspace/from-codex.txt and then stop working. \
The file's single line must be exactly: codex-crossed-over\"\n\
2. End your turn with the single word: spawned\n\
\n\
When a message starting with \"Agent a2 completed\" arrives: use your Read tool to read \
/workspace/from-codex.txt, then use your Bash tool to run the following command, after \
replacing LINE with that file's single line of text:\n\
echo '{\"child_line\":\"LINE\"}' | ctx result\n\
Then end your turn with the single word: done\n";

fn cross_spec() -> SessionSpec {
    SessionSpec {
        engine: "claude".to_owned(),
        model: Some("haiku".to_owned()),
        effort: None,
        prompt: CROSS_PROMPT.to_owned(),
        profiles: BTreeMap::from([
            ("claude".to_owned(), "default".to_owned()),
            ("codex".to_owned(), "default".to_owned()),
        ]),
        result_schema: Some(json!({
            "type": "object",
            "properties": {"child_line": {"type": "string"}},
            "required": ["child_line"],
            "additionalProperties": false,
        })),
        ..SessionSpec::default()
    }
}

/// Drives the cross-engine narrative - a claude root spawns a codex
/// child into the shared workspace - and returns the session result.
async fn run_cross_engine(flow: &mut impl Flow) -> SessionResult {
    let mut cursor = Cursor::default();
    expect_agent_started(flow, &mut cursor, &Demo::claude(), "a1", None, 0).await;

    let spawn_command = expect(flow, &mut cursor, "the spawn command", |e| match e {
        Event::ToolStarted(t) if t.tool == "bash" => t.args["command"]
            .as_str()
            .filter(|c| c.contains("ctx spawn"))
            .map(str::to_owned),
        _ => None,
    })
    .await;
    for flag in ["--engine codex", "--model gpt-5.4-mini", "--effort low"] {
        assert!(
            spawn_command.contains(flag),
            "the spawn pins the codex child with {flag}: {spawn_command}"
        );
    }

    expect_agent_started(flow, &mut cursor, &Demo::codex(), "a2", Some("a1"), 1).await;

    let finished = expect(flow, &mut cursor, "the child finish", |e| match e {
        Event::AgentFinished(f) if f.agent_id == "a2" => Some(f.clone()),
        _ => None,
    })
    .await;
    assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");

    let result = expect(flow, &mut cursor, "the session result", |e| match e {
        Event::SessionResult(r) => Some(r.clone()),
        _ => None,
    })
    .await;
    expect(flow, &mut cursor, "the completed session", |e| {
        state_change(e, SessionState::Completed)
    })
    .await;
    print_usage(&cursor.seen);
    result
}

#[tokio::test]
#[ignore = "requires the local docker daemon plus claude and codex credentials"]
async fn cross_engine_spawn_via_crate() {
    build_test_image().await;
    let (state, _claude_profile) = seed_state(&LiveEngine::claude()).await;
    seed_engine(state.path(), &LiveEngine::codex()).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx.create_session(cross_spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("cross-engine session {sid} created");

    let mut flow = CrateFlow {
        sess: sess.clone(),
        stream: sess.events(),
    };
    let outcome = AssertUnwindSafe(async {
        let result = run_cross_engine(&mut flow).await;
        let structured = result
            .structured
            .as_ref()
            .expect("the result validated against the schema");
        let line = structured["child_line"].as_str().unwrap();
        assert!(
            line.contains(CROSS_LINE),
            "the root read the codex child's file back: {line:?}"
        );
        let host_path = state
            .path()
            .join("sessions")
            .join(&sid)
            .join("workspace/from-codex.txt");
        let content =
            std::fs::read_to_string(&host_path).expect("the child's file lands on the host");
        assert!(
            content.contains(CROSS_LINE),
            "the codex child wrote the shared workspace at {CROSS_PATH}: {content:?}"
        );
        eprintln!("cross-engine result: {structured}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

// Named agent definitions, live: one spawn-by-name per engine.

/// The child prompt both definition smokes spawn with.
const DEFINITION_CHILD_PROMPT: &str = "Reply with exactly: ok";

/// The root script driving one spawn-by-name: spawn the definition,
/// join the child, end the turn.
fn definition_root_prompt(shell_tool: &str) -> String {
    format!(
        "You drive a scripted integration run. Follow the numbered steps exactly and in \
         order. Run each ctx command as its own separate {shell_tool} call and wait for \
         its output before the next step.\n\
         \n\
         1. Use your {shell_tool} to run exactly: ctx spawn --agent scout --prompt \
         \"{DEFINITION_CHILD_PROMPT}\"\n\
         2. Use your {shell_tool} to run exactly: ctx wait a2\n\
         3. End your turn with the single word: done\n"
    )
}

/// Consumes events until the scout child starts, asserting the applied
/// definition, then until it completes and the session settles.
async fn expect_definition_child(flow: &mut impl Flow, demo: &Demo) {
    let started = expect(
        flow,
        &mut Cursor::default(),
        "the a2 agent start",
        |e| match e {
            Event::AgentStarted(a) if a.agent_id == "a2" => Some(a.clone()),
            _ => None,
        },
    )
    .await;
    assert_eq!(
        started,
        AgentStarted {
            agent_id: "a2".to_owned(),
            parent_id: Some("a1".to_owned()),
            engine: demo.engine.to_owned(),
            source: AgentSource::Ctx,
            model: Some(demo.model.to_owned()),
            name: None,
            depth: 1,
            definition: Some("scout".to_owned()),
            phase_index: None,
            phase_title: None,
        }
    );
    let mut cursor = Cursor::default();
    let finished = expect(flow, &mut cursor, "the child finish", |e| match e {
        Event::AgentFinished(f) if f.agent_id == "a2" => Some(f.clone()),
        _ => None,
    })
    .await;
    assert_eq!(finished.status, AgentStatus::Completed, "{finished:?}");
    expect(flow, &mut cursor, "the completed session", |e| {
        state_change(e, SessionState::Completed)
    })
    .await;
    print_usage(&cursor.seen);
}

/// Runs one definition smoke: a session whose `agents` map carries the
/// `scout` definition, whose root spawns it by name and joins it.
async fn definition_smoke(
    demo: &Demo,
    definition: ctx::wire::AgentDefinition,
) -> tempfile::TempDir {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&demo.live()).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let spec = SessionSpec {
        engine: demo.engine.to_owned(),
        model: Some(demo.model.to_owned()),
        effort: demo.effort.map(str::to_owned),
        prompt: definition_root_prompt(demo.shell_tool),
        profiles: BTreeMap::from([(demo.engine.to_owned(), "default".to_owned())]),
        agents: Some(BTreeMap::from([("scout".to_owned(), definition)])),
        ..SessionSpec::default()
    };
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("definition smoke session {sid} created on {}", demo.engine);

    let mut flow = CrateFlow {
        sess: sess.clone(),
        stream: sess.events(),
    };
    let outcome = AssertUnwindSafe(expect_definition_child(&mut flow, demo))
        .catch_unwind()
        .await;
    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
    state
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn definition_spawn_codex_by_name() {
    definition_smoke(
        &Demo::codex(),
        ctx::wire::AgentDefinition {
            engine: Some("codex".to_owned()),
            model: Some("gpt-5.4-mini".to_owned()),
            effort: Some("low".to_owned()),
            max_turns: None,
            system_prompt_extra: None,
            tools: None,
        },
    )
    .await;
}

/// The scout definition's claude tools list; it omits `Bash`, so the
/// child cannot reach the helper CLI.
const NARROWED_TOOLS: [&str; 3] = ["Read", "Glob", "Grep"];

/// The standard allowlist tools the definition omits; the list leaves
/// out `Task`, `Agent`, and `Workflow`, so the child loses the native
/// spawn surface.
const NARROWED_OUT: [&str; 9] = [
    "Bash",
    "Write",
    "Edit",
    "WebSearch",
    "WebFetch",
    "TodoWrite",
    "Task",
    "Agent",
    "Workflow",
];

/// The containment entries, never grantable.
const CONTAINMENT: [&str; 2] = ["AskUserQuestion", "ExitPlanMode"];

/// The narrowed-exec smoke on claude: the spawned definition's child
/// runs with the definition's tools list, and its `system/init` stream
/// event proves the surface end to end - the definition's tools are
/// registered, every omitted allowlist tool and every containment entry
/// is absent, and `dontAsk` stays effective. The child's raw stream is
/// copied into `CTX_LIVE_CAPTURE_DIR` when set, as the per-pin record
/// of the residual surface; re-check on claude pin bumps.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn definition_spawn_claude_narrows_the_child_surface() {
    let state = definition_smoke(
        &Demo::claude(),
        ctx::wire::AgentDefinition {
            engine: Some("claude".to_owned()),
            model: Some("haiku".to_owned()),
            effort: None,
            max_turns: None,
            system_prompt_extra: None,
            tools: Some(NARROWED_TOOLS.map(str::to_owned).to_vec()),
        },
    )
    .await;

    // One session lives in the state dir; its child turns are the
    // `-a2` raw logs.
    let sessions = state.path().join("sessions");
    let sid = std::fs::read_dir(&sessions)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .file_name();
    let raw_dir = sessions.join(&sid).join("raw");
    let child_raws: Vec<std::path::PathBuf> = std::fs::read_dir(&raw_dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with("-a2"))
                .then_some(path)
        })
        .collect();
    assert!(!child_raws.is_empty(), "the child ran at least one turn");

    let raw = std::fs::read_to_string(&child_raws[0]).unwrap();
    let init = raw
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|v| v["type"] == "system" && v["subtype"] == "init")
        .expect("the child stream carries system/init");
    let tools: Vec<String> = init["tools"]
        .as_array()
        .expect("init carries the tool list")
        .iter()
        .map(|t| t.as_str().unwrap().to_owned())
        .collect();
    for tool in NARROWED_TOOLS {
        assert!(tools.iter().any(|t| t == tool), "{tool} granted: {tools:?}");
    }
    for tool in NARROWED_OUT.iter().chain(&CONTAINMENT) {
        assert!(
            !tools.iter().any(|t| t == tool),
            "{tool} must be out of context: {tools:?}"
        );
    }
    assert_eq!(init["permissionMode"], "dontAsk", "got {init}");
    let residual: Vec<&String> = tools
        .iter()
        .filter(|t| !NARROWED_TOOLS.contains(&t.as_str()))
        .collect();
    eprintln!("narrowed exec ok: init.tools {tools:?}; residual surface {residual:?}");

    if let Some(capture) = std::env::var_os("CTX_LIVE_CAPTURE_DIR") {
        let capture = std::path::PathBuf::from(capture);
        std::fs::create_dir_all(&capture).unwrap();
        for path in &child_raws {
            std::fs::copy(path, capture.join(path.file_name().unwrap())).unwrap();
        }
        eprintln!("child raw streams copied to {}", capture.display());
    }
}
