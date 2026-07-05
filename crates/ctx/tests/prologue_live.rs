//! Live prologue smoke against the local daemon, ignored by default: a
//! manager-owned claude session runs its turns inside the sandbox, and
//! the prologue is the agent's only source of helper syntax - it asks a
//! question through `ctx ask`, receives the answer inside the blocking
//! window, and submits a schema-validated `ctx result`.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test prologue_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with the session id plus a `ctx.test`
//! marker, and removes them even when an assertion fails. Credentials
//! are copied as opaque bytes; their contents are never read or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::io;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ctx::egress::proxy::EgressProxy;
use ctx::engine::ExecSpec;
use ctx::engine::claude::ClaudeEngine;
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxId};
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, PendingResolution, ProcessError, ProcessRunner, RunningProcess,
    SandboxProcessRunner, SessionManager,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{Event, EventFrame, QuestionAsked, SessionCreate, SessionState};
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
use common_live::{bridge_wait_exec, build_test_image, create_sandbox, seed_state, serve_proxy};

const PROMPT: &str = "Ask the human operator for the secret codeword. Once you have their \
    answer, finish by submitting your typed result: a JSON object whose \"codeword\" field \
    carries the codeword exactly as the operator gave it.";

const ANSWER: &str = "aurora-shift-9";

fn codeword_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"codeword": {"type": "string"}},
        "required": ["codeword"],
        "additionalProperties": false,
    })
}

/// A runner that delegates to the sandbox runner once the sandbox
/// exists; the root turn spawned at session creation waits here until
/// the container is up.
struct LateRunner {
    rx: watch::Receiver<Option<Arc<dyn ProcessRunner>>>,
}

#[async_trait]
impl ProcessRunner for LateRunner {
    async fn spawn(&self, spec: &ExecSpec) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let mut rx = self.rx.clone();
        let runner = rx
            .wait_for(Option::is_some)
            .await
            .map_err(|e| ProcessError::Io(io::Error::other(e)))?
            .clone()
            .expect("waited for a runner");
        runner.spawn(spec).await
    }
}

fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect()
}

/// Polls the persisted log until the predicate holds; panics past the
/// deadline.
async fn wait_until(
    store: &FsStore,
    sid: &str,
    deadline: Duration,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let end = tokio::time::Instant::now() + deadline;
    loop {
        let events = decode(&store.events_after(sid, 0).unwrap());
        if pred(&events) {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "timed out waiting on the event log; got: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn question(events: &[Event]) -> Option<QuestionAsked> {
    events.iter().find_map(|e| match e {
        Event::QuestionAsked(q) => Some(q.clone()),
        _ => None,
    })
}

fn session_result(events: &[Event]) -> Option<(String, Option<Value>)> {
    events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some((r.text.clone(), r.structured.clone())),
        _ => None,
    })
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

async fn wire() -> LiveRig {
    build_test_image().await;
    let (state, _profile_dir) = seed_state();

    let store = Arc::new(FsStore::open(state.path()).unwrap());
    let (runner_tx, runner_rx) = watch::channel(None::<Arc<dyn ProcessRunner>>);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LateRunner { rx: runner_rx }),
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::new(ClaudeEngine::new()));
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
    async fn attach_sandbox(&self, sid: &str, profile_map: &BTreeMap<String, String>) -> SandboxId {
        let run_dir = self.store.run_dir(sid).unwrap();
        serve_proxy(&self.proxy, sid, &run_dir).await;
        self.harness.serve_session(sid).await.unwrap();
        create_sandbox(&self.driver, self.state.path(), sid, profile_map).await
    }
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn the_prologue_alone_drives_ask_and_result_through_the_sandbox() {
    assert!(
        !PROMPT.contains("ctx"),
        "the prompt states the task; the helper syntax comes from the prologue"
    );
    let profile_map = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let rig = wire().await;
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
            engine: "claude".to_owned(),
            model: Some("haiku".to_owned()),
            prompt: PROMPT.to_owned(),
            profiles: profile_map.clone(),
            workspace: None,
            caps: None,
            policies: None,
            deltas: None,
            result_schema: Some(codeword_schema()),
            egress_extra: None,
            system_prompt_extra: None,
            context: None,
        })
        .await
        .unwrap();
    let sandbox = rig.attach_sandbox(&sid, &profile_map).await;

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
            question(e).is_some()
        })
        .await;
        let asked = question(&events).unwrap();
        assert_eq!(asked.agent_id, "a1");
        assert!(!asked.prompt.is_empty(), "the question carries a prompt");
        eprintln!("question {} asked: {:?}", asked.question_id, asked.prompt);

        let resolution = harness
            .answer_question(&asked.question_id, ANSWER)
            .await
            .unwrap();
        assert_eq!(
            resolution,
            PendingResolution::Blocking,
            "the answer lands inside the blocking window"
        );

        let events = wait_until(store, &sid, Duration::from_mins(5), |e| {
            e.iter().any(
                |ev| matches!(ev, Event::SessionState(s) if s.state == SessionState::Completed),
            )
        })
        .await;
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
