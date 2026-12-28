//! Live prologue smoke against the local daemon, ignored by default: a
//! manager-owned session runs its turns inside the sandbox, and the
//! prologue is the agent's only source of helper syntax - it asks a
//! question through `ctx ask`, receives the answer inside the blocking
//! window, and submits a schema-validated `ctx result`. One test per
//! engine delivery channel: claude rides `--append-system-prompt`,
//! codex the session-authored `AGENTS.md` under `CODEX_HOME`, opencode
//! the session-authored `prologue.md` its inline config's
//! `instructions` key names by container-absolute path, grok the
//! per-exec `--rules` argv. The opencode arm's prompt walks its pin
//! model through the prologue's entries by description; the command
//! names still come from the file alone.
//!
//! Run explicitly (needs claude auth, a logged-in host codex -
//! `CODEX_HOME` is honored - `OPENROUTER_API_KEY` and `XAI_API_KEY`
//! in the test process env, and the sandbox image build context):
//! `cargo test -p ctx --test prologue_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with the session id plus a `ctx.test`
//! marker, and removes them even when an assertion fails. Credentials
//! are copied as opaque bytes and env keys land only in the profile's
//! host-side env file; their contents are never read or printed.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ctx::egress::proxy::EgressProxy;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxId};
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, PendingResolution, ProcessRunner, SandboxProcessRunner, SessionManager,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{Event, QuestionAsked, SessionCreate, SessionState};
use futures_util::FutureExt;
use serde_json::{Value, json};
use tokio::sync::watch;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary wires its manager-owned session from the scaffold's parts"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_exec::run;
use common_live::{
    LateRunner, LiveEngine, bridge_wait_exec, build_test_image, create_sandbox, seed_state,
    serve_proxy, session_result, wait_until,
};

const PROMPT: &str = "Ask the human operator for the secret codeword. Once you have their \
    answer, finish by submitting your typed result: a JSON object whose \"codeword\" field \
    carries the codeword exactly as the operator gave it.";

/// The same task for the opencode pin model, which answers a bare "ask
/// the operator" with a shell `echo` or `read`, misreads the ask usage
/// line as flag-only, and ends its turn on an announcement unless
/// pointed, step by step, at the helper entries its instructions carry
/// (quoted by their descriptions, the question's argument slot spelled
/// out) and told to submit only once the answer printed. Like
/// [`PROMPT`], it names no helper command.
const OPENCODE_PROMPT: &str = "Your instructions list helper commands with their usage. Step \
    1: find the helper whose description begins \"ask the human operator one question\" and \
    use your shell tool to run it exactly as its usage line shows: the command name, then the \
    question What is the secret codeword? in double quotes as its only argument, no flags. \
    Wait for the answer it prints. The operator is not at your terminal, so `echo`, `read`, \
    and plain replies never reach them and are not that helper. Step 2: once the codeword has \
    printed, find the helper whose description begins \"submit the session's final result\" \
    and use your shell tool to pipe into it a JSON object whose \"codeword\" field carries the \
    codeword exactly as printed. Do not write a reply or end your turn before step 2 has run, \
    and submit nothing before the codeword has printed.";

const ANSWER: &str = "aurora-shift-9";

/// How many times a model may ask again after its first answer before
/// the test fails.
const MAX_REPEATED_QUESTIONS: usize = 5;

fn codeword_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"codeword": {"type": "string"}},
        "required": ["codeword"],
        "additionalProperties": false,
    })
}

/// The nth question on the log, counted from 0.
fn question(events: &[Event], nth: usize) -> Option<QuestionAsked> {
    let mut asked = events.iter().filter_map(|e| match e {
        Event::QuestionAsked(q) => Some(q),
        _ => None,
    });
    asked.nth(nth).cloned()
}

fn completed(events: &[Event]) -> bool {
    events
        .iter()
        .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
}

/// One manager-owned live session wired end to end: state dir, store,
/// manager, harness, proxy, and a running sandbox its turns exec in
/// once the runner is bound.
struct LiveRig {
    state: tempfile::TempDir,
    store: Arc<FsStore>,
    manager: Arc<SessionManager>,
    harness: Arc<HarnessServer>,
    proxy: Arc<EgressProxy>,
    driver: Arc<DockerDriver>,
    runner_tx: watch::Sender<Option<Arc<dyn ProcessRunner>>>,
}

async fn wire(engine: &LiveEngine) -> LiveRig {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(engine).await;

    let store = Arc::new(FsStore::open(state.path()).unwrap());
    let (runner_tx, runner_rx) = watch::channel(None::<Arc<dyn ProcessRunner>>);
    // The manager reads each turn's profile env from the state dir; an
    // env-kind profile's key reaches the exec only through it.
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LateRunner { rx: runner_rx }),
        ManagerConfig {
            state_dir: state.path().to_owned(),
            ..ManagerConfig::default()
        },
    ));
    match engine.id {
        "claude" => manager.register_engine(Arc::new(ClaudeEngine::new())),
        "codex" => manager.register_engine(Arc::new(CodexEngine::new())),
        "grok" => manager.register_engine(Arc::new(GrokEngine::new())),
        "antigravity" => manager.register_engine(Arc::new(AntigravityEngine::new())),
        "opencode" => manager.register_engine(Arc::new(OpencodeEngine::new())),
        other => panic!("no adapter {other}"),
    }
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    LiveRig {
        state,
        store,
        manager,
        harness,
        proxy: Arc::new(EgressProxy::new()),
        driver: Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse")),
        runner_tx,
    }
}

impl LiveRig {
    /// Serves the session's sockets and creates its sandbox, returning
    /// the sandbox id.
    async fn attach_sandbox(
        &self,
        engine: &LiveEngine,
        sid: &str,
        profile_map: &BTreeMap<String, String>,
    ) -> SandboxId {
        let run_dir = self.store.run_dir(sid).unwrap();
        serve_proxy(engine, &self.proxy, sid, &run_dir).await;
        self.harness.serve_session(sid).await.unwrap();
        create_sandbox(engine, &self.driver, self.state.path(), sid, profile_map).await
    }
}

/// Waits for the session to complete once its first question is answered.
/// A model that asks again gets the same answer, so it never waits on a
/// question nobody answers. One five-minute deadline covers the whole
/// wait. Returns the log.
///
/// # Panics
///
/// When the deadline passes, or when the model asks again more than
/// [`MAX_REPEATED_QUESTIONS`] times.
async fn answer_until_completed(store: &FsStore, harness: &HarnessServer, sid: &str) -> Vec<Event> {
    let deadline = Instant::now() + Duration::from_mins(5);
    let mut answered = 1;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let events = wait_until(store, sid, left, |e| {
            completed(e) || question(e, answered).is_some()
        })
        .await;
        if completed(&events) {
            return events;
        }
        assert!(
            answered <= MAX_REPEATED_QUESTIONS,
            "the model asked again more than {MAX_REPEATED_QUESTIONS} times; got: {events:#?}"
        );
        let again = question(&events, answered).unwrap();
        harness
            .answer_question(&again.question_id, json!(ANSWER))
            .await
            .unwrap();
        eprintln!("question {} asked again and answered", again.question_id);
        answered += 1;
    }
}

async fn prologue_drives_ask_and_result(engine: LiveEngine) {
    let prompt = if engine.id == "opencode" {
        OPENCODE_PROMPT
    } else {
        PROMPT
    };
    assert!(
        !prompt.contains("ctx"),
        "the prompt states the task; the helper syntax comes from the prologue"
    );
    let profile_map = BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]);
    let rig = wire(&engine).await;
    let LiveRig {
        store,
        manager,
        harness,
        proxy,
        driver,
        runner_tx,
        ..
    } = &rig;

    let sid = manager
        .create_session(SessionCreate {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            effort: matches!(engine.id, "codex" | "grok" | "antigravity").then(|| "low".to_owned()),
            prompt: prompt.to_owned(),
            profiles: profile_map.clone(),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: Some(codeword_schema()),
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        })
        .await
        .unwrap();
    let sandbox = rig.attach_sandbox(&engine, &sid, &profile_map).await;

    let result = AssertUnwindSafe(async {
        let (code, _, _) = run(driver, &sandbox, &bridge_wait_exec()).await;
        assert_eq!(code, 0, "the shim bridge should come up");
        runner_tx
            .send(Some(Arc::new(SandboxProcessRunner::new(
                Arc::clone(driver) as Arc<dyn SandboxDriver>,
                sandbox.clone(),
            )) as Arc<dyn ProcessRunner>))
            .unwrap();

        let events = wait_until(store, &sid, Duration::from_mins(5), |e| {
            question(e, 0).is_some()
        })
        .await;
        let asked = question(&events, 0).unwrap();
        assert_eq!(asked.agent_id, "a1");
        let prompts: Vec<&str> = asked.questions.iter().map(|q| q.prompt.as_str()).collect();
        assert!(
            prompts.iter().any(|p| !p.is_empty()),
            "the question carries a prompt"
        );
        eprintln!("question {} asked: {prompts:?}", asked.question_id);

        let resolution = harness
            .answer_question(&asked.question_id, json!(ANSWER))
            .await
            .unwrap();
        assert_eq!(
            resolution,
            PendingResolution::Blocking,
            "the answer lands inside the blocking window"
        );

        let events = answer_until_completed(store, harness, &sid).await;
        let (text, structured) = session_result(&events).expect("a session.result event");
        let structured = structured.expect("the result validated against the schema");
        let codeword = structured["codeword"].as_str().unwrap();
        assert!(
            codeword.contains(ANSWER),
            "the submitted result carries the delivered answer: {codeword:?}"
        );
        eprintln!("session result: text {text:?}, structured {structured}");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&sandbox).await;
    proxy.shutdown();
    harness.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn the_prologue_alone_drives_ask_and_result_through_the_sandbox() {
    prologue_drives_ask_and_result(LiveEngine::claude()).await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn the_codex_prologue_alone_drives_ask_and_result_through_the_sandbox() {
    prologue_drives_ask_and_result(LiveEngine::codex()).await;
}

/// The opencode channel end to end: the manager authors `prologue.md`
/// into the session engine dir, the exec's inline config names it at
/// `/ctx/engine/opencode/prologue.md`, and the model runs the helper
/// syntax only that file carries.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn the_opencode_prologue_alone_drives_ask_and_result_through_the_sandbox() {
    prologue_drives_ask_and_result(LiveEngine::opencode()).await;
}

/// The grok channel end to end: the prologue rides `--rules` on the
/// turn exec, and the model runs the helper syntax only that flag
/// carries.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn the_grok_prologue_alone_drives_ask_and_result_through_the_sandbox() {
    prologue_drives_ask_and_result(LiveEngine::grok_env()).await;
}
