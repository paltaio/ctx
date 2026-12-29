//! Live orphan-recovery smoke against the local daemon, ignored by
//! default: a manager-owned session starts a long bash command in the
//! sandbox, the manager's runtime is torn down mid-turn the way a dying
//! daemon would be. The container survives. On recovery,
//! a fresh manager over the same state dir reconciles the container as
//! orphaned, stops any remaining processes, and resumes the
//! engine session with a follow-up that must recall the first turn. One
//! test per engine: claude, codex, opencode - whose stream reports a
//! tool call only after it finished, so the running command shows in
//! the container's process list alone - and grok, whose stream carries
//! its session id only on the end line, so its arm settles the session
//! with one trivial turn before the orphanable sleep.
//!
//! Run explicitly (needs claude auth, a logged-in host codex -
//! `CODEX_HOME` is honored - `OPENROUTER_API_KEY` and `XAI_API_KEY`
//! in the test process env, and the sandbox image build context):
//! `cargo test -p ctx --test orphan_live -- --ignored --test-threads 1`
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
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::egress::proxy::EgressProxy;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec};
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::sandbox::{DeploymentScope, DockerDriver, SandboxDriver, SandboxId, SandboxRegistry};
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, ProcessRunner, SandboxProcessRunner, SessionManager, SessionSandboxRunner,
};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{Event, SessionCreate, SessionState};
use futures_util::FutureExt;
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

/// The root prompt, phrased for the engine's shell tool name.
fn sleep_prompt(engine: &LiveEngine) -> String {
    let tool = match engine.id {
        "grok" => "terminal tool",
        "codex" | "opencode" => "shell tool",
        "antigravity" => "run_command tool",
        "claude" => "Bash tool",
        other => panic!("no shell tool name for {other}"),
    };
    let prefix = if engine.id == "opencode" { "/" } else { "" };
    format!(
        "{prefix}Use your {tool} to run exactly this command in the foreground and wait for it \
         to finish: `sleep 300 && echo finished-the-nap`. Run nothing else before it."
    )
}

const FOLLOW_UP: &str = "Do not wait for that command and do not run any more tools. In one \
    short sentence, state the exact shell command you were asked to run earlier in this \
    session, then end your turn.";

/// The grok settling turn: grok's stream carries its session id only on
/// the end line, so the session must complete one turn before an
/// orphanable one.
const SETTLE_PROMPT: &str = "Reply with exactly: ok. Do not use any tools.";

/// The engine's adapter, registered on every manager the test builds.
fn adapter(engine: &LiveEngine) -> Arc<dyn Engine> {
    match engine.id {
        "claude" => Arc::new(ClaudeEngine::new()),
        "codex" => Arc::new(CodexEngine::new()),
        "grok" => Arc::new(GrokEngine::new()),
        "antigravity" => Arc::new(AntigravityEngine::new()),
        "opencode" => Arc::new(OpencodeEngine::new()),
        other => panic!("no adapter {other}"),
    }
}

/// The config of every manager the test builds: the manager reads each
/// turn's profile env from the state dir, and an env-kind profile's key
/// reaches the exec only through it.
fn manager_config(state: &Path) -> ManagerConfig {
    ManagerConfig {
        state_dir: state.to_owned(),
        ..ManagerConfig::default()
    }
}

/// One line per process in the container: its cmdline, spaces for NULs.
async fn cmdlines(driver: &DockerDriver, sandbox: &SandboxId) -> String {
    let spec = ExecSpec::Sandbox {
        argv: vec![
            "sh".to_owned(),
            "-c".to_owned(),
            r#"for f in /proc/[0-9]*/cmdline; do tr '\0' ' ' < "$f" 2>/dev/null; echo; done"#
                .to_owned(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let (code, stdout, stderr) = run(driver, sandbox, &spec).await;
    assert_eq!(code, 0, "process listing failed: {stderr}");
    stdout
}

/// What phase one leaves behind for the fresh manager: the state dir,
/// the session, its container, and the first manager's parts, which
/// must stay alive until the runtime is torn out from under them.
struct Severed {
    state: tempfile::TempDir,
    sid: String,
    sandbox: SandboxId,
    _manager: Arc<SessionManager>,
    _harness: Arc<HarnessServer>,
    _proxy: Arc<EgressProxy>,
    _runner_tx: watch::Sender<Option<Arc<dyn ProcessRunner>>>,
}

fn orphan_recovery(engine: &LiveEngine) {
    let profile_map = BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]);

    // Dropping the runtime closes stdin. Codex app-server can exit
    // before the next manager takes over the container.
    let rt1 = tokio::runtime::Runtime::new().unwrap();
    let severed = rt1.block_on(start_severed_session(engine, &profile_map));
    rt1.shutdown_background();
    std::thread::sleep(Duration::from_secs(2));

    let rt2 = tokio::runtime::Runtime::new().unwrap();
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        rt2.block_on(recover(engine, &severed));
    }));
    let destroyed = rt2.block_on(async {
        let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
        driver.destroy(&severed.sandbox).await
    });
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// Waits out grok's settling turn, then reopens the session with the
/// sleep prompt: grok's engine session id arrives only on the end line,
/// so a turn must complete before an orphanable one can start. The
/// reopening send keeps the session's pinned model and effort.
async fn settle_then_sleep(
    engine: &LiveEngine,
    manager: &SessionManager,
    store: &FsStore,
    sid: &str,
) {
    wait_until(store, sid, Duration::from_mins(5), |e| {
        e.iter()
            .any(|ev| matches!(ev, Event::SessionState(s) if s.state == SessionState::Completed))
    })
    .await;
    manager
        .send(
            sid,
            None,
            &sleep_prompt(engine),
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
}

async fn read_meta(store: &Arc<FsStore>, sid: &str) -> SessionMeta {
    let store = Arc::clone(store);
    let sid = sid.to_owned();
    tokio::task::spawn_blocking(move || store.read_meta(&sid).unwrap())
        .await
        .unwrap()
}

async fn start_severed_session(
    engine: &LiveEngine,
    profile_map: &BTreeMap<String, String>,
) -> Severed {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(engine).await;
    let store = Arc::new(FsStore::open(state.path()).unwrap());
    let (runner_tx, runner_rx) = watch::channel(None::<Arc<dyn ProcessRunner>>);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LateRunner { rx: runner_rx }),
        manager_config(state.path()),
    ));
    manager.register_engine(adapter(engine));
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    let proxy = Arc::new(EgressProxy::new());
    let driver = Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));

    let sid = manager
        .create_session(SessionCreate {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            effort: matches!(engine.id, "grok" | "codex" | "antigravity").then(|| "low".to_owned()),
            prompt: if engine.id == "grok" {
                SETTLE_PROMPT.to_owned()
            } else {
                sleep_prompt(engine)
            },
            profiles: profile_map.clone(),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        })
        .await
        .unwrap();
    let run_dir = store.run_dir(&sid).unwrap();
    serve_proxy(engine, &proxy, &sid, &run_dir).await;
    harness.serve_session(&sid).await.unwrap();
    let sandbox = create_sandbox(engine, &driver, state.path(), &sid, profile_map).await;

    let result = AssertUnwindSafe(async {
        let (code, _, _) = run(&driver, &sandbox, &bridge_wait_exec()).await;
        assert_eq!(code, 0, "the shim bridge should come up");
        runner_tx
            .send(Some(Arc::new(SandboxProcessRunner::new(
                Arc::clone(&driver) as Arc<dyn SandboxDriver>,
                sandbox.clone(),
            )) as Arc<dyn ProcessRunner>))
            .unwrap();

        if engine.id == "grok" {
            settle_then_sleep(engine, &manager, &store, &sid).await;
        }

        // The sleep is a real process in the container - the process
        // list, not the stream, announces it for every engine - and the
        // engine session id must already be durable, or nothing could
        // resume the severed turn.
        let deadline = tokio::time::Instant::now() + Duration::from_mins(5);
        loop {
            let announced = read_meta(&store, &sid).await.agents["a1"]
                .engine_sessions
                .contains_key(engine.id);
            let sleeping = cmdlines(&driver, &sandbox).await.contains("sleep 300");
            if announced && sleeping {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the sleep never appeared in the container with the engine session \
                 persisted (announced {announced}, sleeping {sleeping})"
            );
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        eprintln!("session {sid} mid-turn with a live sleep; severing the manager");
    })
    .catch_unwind()
    .await;
    if let Err(panic) = result {
        let _ = driver.destroy(&sandbox).await;
        std::panic::resume_unwind(panic);
    }

    Severed {
        state,
        sid,
        sandbox,
        _manager: manager,
        _harness: harness,
        _proxy: proxy,
        _runner_tx: runner_tx,
    }
}

async fn recover(engine: &LiveEngine, severed: &Severed) {
    let sid = &severed.sid;
    let store = Arc::new(FsStore::open(severed.state.path()).unwrap());
    let driver = Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));
    let registry = Arc::new(SandboxRegistry::new(
        Arc::clone(&driver) as Arc<dyn SandboxDriver>,
        DeploymentScope::resolve(severed.state.path()),
    ));
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        manager_config(severed.state.path()),
    ));
    manager.register_engine(adapter(engine));
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    let proxy = Arc::new(EgressProxy::new());
    let run_dir = store.run_dir(sid).unwrap();
    serve_proxy(engine, &proxy, sid, &run_dir).await;
    harness.serve_session(sid).await.unwrap();

    if engine.id != "codex" {
        let survivors = cmdlines(&driver, &severed.sandbox).await;
        assert!(
            survivors.contains("sleep 300"),
            "the sleep should have outlived the manager: {survivors}"
        );
    }
    let native = read_meta(&store, sid).await.agents["a1"].engine_sessions[engine.id].clone();

    let orphaned = manager.reconcile_orphans(&registry).await.unwrap();
    assert!(
        orphaned.contains(sid),
        "reconcile should orphan {sid}: {orphaned:?}"
    );
    assert_eq!(read_meta(&store, sid).await.state, SessionState::Orphaned);
    assert_eq!(
        registry.binding(sid).unwrap().as_str(),
        severed.sandbox.as_str()
    );

    // Only events the resume appends count: grok's settled first turn
    // already put a completed state and a result on the log.
    let seen = {
        let store = Arc::clone(&store);
        let sid = sid.clone();
        tokio::task::spawn_blocking(move || store.events_after(&sid, 0).unwrap().len())
            .await
            .unwrap()
    };
    manager
        .resume_orphaned(&registry, sid, FOLLOW_UP)
        .await
        .unwrap();
    // Quiesce ran before the resume turn: the sleep is gone.
    let after = cmdlines(&driver, &severed.sandbox).await;
    assert!(
        !after.contains("sleep 300"),
        "quiesce should have killed the leftover engine process: {after}"
    );

    let events = wait_until(&store, sid, Duration::from_mins(5), |e| {
        e.iter()
            .skip(seen)
            .any(|ev| matches!(ev, Event::SessionState(s) if s.state == SessionState::Completed))
    })
    .await;
    assert_eq!(
        read_meta(&store, sid).await.agents["a1"].engine_sessions[engine.id],
        native
    );
    let (answer, _) = session_result(&events[seen..]).expect("a session.result event");
    eprintln!("resumed answer: {answer:?}");
    assert!(
        answer.contains("sleep 300"),
        "the resumed turn recalls the first turn's command: {answer:?}"
    );

    proxy.shutdown();
    harness.shutdown();
}

#[test]
#[ignore = "requires the local docker daemon and claude credentials"]
fn a_dead_managers_session_is_orphaned_quiesced_and_resumed() {
    orphan_recovery(&LiveEngine::claude());
}

#[test]
#[ignore = "requires the local docker daemon and codex credentials"]
fn a_dead_managers_codex_session_is_orphaned_quiesced_and_resumed() {
    orphan_recovery(&LiveEngine::codex());
}

#[test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
fn a_dead_managers_opencode_session_is_orphaned_quiesced_and_resumed() {
    orphan_recovery(&LiveEngine::opencode());
}

#[test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
fn a_dead_managers_grok_session_is_orphaned_quiesced_and_resumed() {
    orphan_recovery(&LiveEngine::grok_env());
}
