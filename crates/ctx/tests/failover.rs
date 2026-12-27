//! The `failover` rate-limit policy. A limited agent runs its next turn
//! under the fallback profile or not at all: while other turns of the
//! session run it waits as a pending retry, across a daemon restart too,
//! and a limit under the fallback profile itself is waited out.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ctx::engine::{Engine, ExecSpec};
use ctx::sandbox::{
    DeploymentScope, ExecHandle, SandboxDriver, SandboxError, SandboxId, SandboxInfo,
    SandboxRegistry, SandboxSpec,
};
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, ProcessError, ProcessRunner, RunningProcess, SessionManager,
    SessionSandboxRunner, SpawnSpec,
};
use ctx::store::{AgentMeta, FsStore, SessionMeta, Store};
use ctx::wire::{
    AgentStatus, Caps, Event, Policies, RateLimitAction, RateLimitPolicy, RateLimited,
    RateLimitedAction, SessionCreate, SessionState,
};
use tempfile::TempDir;

#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_events::{completions, nth_turn_start};
use common_fake::{
    EXIT_FAILED, EXIT_OK, FaultStore, RecordingRunner, ScriptEngine, create_spec, final_line,
    gate_line, interrupts, lines, overload_line, rate_limit_line, seq_log, session_line,
    spawn_spec, text_line, two_engine_spec, unix_now, wait_root_row, wait_state, wait_until,
};

const NUDGE: &str =
    "[ctx] Your previous turn ended unexpectedly. Continue the task from where it stopped.";

/// Long enough for a turn that is not held back to start.
const SETTLE: Duration = Duration::from_millis(300);

fn done(text: &str) -> String {
    lines(&[final_line(text), EXIT_OK.to_owned()])
}

fn limited(reset: Option<i64>) -> String {
    lines(&[
        &session_line("es-1"),
        &rate_limit_line(reset, "limited"),
        EXIT_FAILED,
    ])
}

/// A turn that says `mark` and then waits for the gate of that name.
fn gated(mark: &str) -> String {
    lines(&[
        text_line(mark),
        gate_line(mark),
        text_line("gated done"),
        EXIT_OK.to_owned(),
    ])
}

fn failing_over(mut spec: SessionCreate) -> SessionCreate {
    let action = RateLimitAction::Failover("backup".to_owned());
    spec.policies = Some(Policies {
        rate_limit: Some(RateLimitPolicy::All(action)),
        ..Policies::default()
    });
    spec
}

fn limits(events: &[Event]) -> Vec<RateLimited> {
    let limits = events.iter().filter_map(|e| match e {
        Event::RateLimited(limit) => Some(limit.clone()),
        _ => None,
    });
    limits.collect()
}

/// The profile switches on the log, as engine and profile.
fn switches(events: &[Event]) -> Vec<(&str, &str)> {
    let switches = events.iter().filter_map(|e| match e {
        Event::SessionProfile(p) => Some((p.engine.as_str(), p.profile.as_str())),
        _ => None,
    });
    switches.collect()
}

fn finished(events: &[Event], agent: &str) -> bool {
    events
        .iter()
        .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == agent))
}

/// What a container's removal does.
#[derive(Debug, Clone, Copy)]
enum Removal {
    Works,
    Fails,
    /// Docker does not answer.
    Hangs,
    /// The daemon dies as it asks for the removal, which is not done.
    DiesBefore,
    /// The daemon dies once the container is gone.
    DiesAfter,
    /// It works, and the writes of the meta after it fail.
    LosesTheWrite,
}

/// The session's container, which outlives the daemons, and the driver that
/// removes it.
struct Container {
    /// The profiles it was created with, while there is one.
    mounted: Mutex<Option<BTreeMap<String, String>>>,
    removal: Mutex<Removal>,
    /// How many removals were asked for.
    removals: AtomicUsize,
    fault: Arc<FaultStore>,
    /// The profiles each started turn ran under.
    turns: Mutex<Vec<BTreeMap<String, String>>>,
}

impl Container {
    fn removal(&self, removal: Removal) {
        *self.removal.lock().unwrap() = removal;
    }

    /// The profile of the engine "fake" in each started turn.
    fn profiles(&self) -> Vec<String> {
        let turns = self.turns.lock().unwrap();
        turns.iter().map(|turn| turn["fake"].clone()).collect()
    }
}

#[async_trait]
impl SandboxDriver for Container {
    async fn create(&self, _spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        Err(SandboxError::NoProcess)
    }

    async fn exec(
        &self,
        _id: &SandboxId,
        _spec: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        Err(SandboxError::NoProcess)
    }

    async fn destroy(&self, _id: &SandboxId) -> Result<(), SandboxError> {
        self.removals.fetch_add(1, Ordering::SeqCst);
        let removal = *self.removal.lock().unwrap();
        match removal {
            Removal::Fails => return Err(SandboxError::Detached),
            Removal::Hangs => std::future::pending().await,
            Removal::DiesBefore => {
                self.fault.crash();
                return Ok(());
            }
            Removal::LosesTheWrite => self.fault.fail_metas(true),
            Removal::Works | Removal::DiesAfter => {}
        }
        *self.mounted.lock().unwrap() = None;
        if matches!(removal, Removal::DiesAfter) {
            self.fault.crash();
        }
        Ok(())
    }

    async fn list(&self, _filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        Ok(Vec::new())
    }
}

/// Runs turns in the session's container, created with the stored profiles
/// when there is none.
struct ContainerRunner {
    inner: Arc<RecordingRunner>,
    container: Arc<Container>,
    registry: Arc<SandboxRegistry>,
    removal: SessionSandboxRunner,
    store: Arc<FsStore>,
}

impl ContainerRunner {
    /// The runner of a daemon that starts over that container.
    fn new(inner: &Arc<RecordingRunner>, container: &Arc<Container>, store: &Arc<FsStore>) -> Self {
        let driver = Arc::clone(container) as Arc<dyn SandboxDriver>;
        let scope = DeploymentScope::resolve(Path::new("/"));
        let registry = Arc::new(SandboxRegistry::new(driver, scope));
        Self {
            inner: Arc::clone(inner),
            container: Arc::clone(container),
            removal: SessionSandboxRunner::new(Arc::clone(&registry)),
            registry,
            store: Arc::clone(store),
        }
    }
}

#[async_trait]
impl ProcessRunner for ContainerRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let mounted = {
            let mut mounted = self.container.mounted.lock().unwrap();
            let stored = || self.store.read_meta(sid).unwrap().config.profiles;
            mounted.get_or_insert_with(stored).clone()
        };
        self.registry.bind(sid, SandboxId::new("c1"));
        self.container.turns.lock().unwrap().push(mounted);
        self.inner.spawn(sid, spec).await
    }

    async fn recycle(&self, sid: &str) -> io::Result<bool> {
        self.removal.recycle(sid).await
    }
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(tokio::time::Instant::now() < deadline, "never: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A state directory and the daemon that runs over it.
struct World {
    manager: SessionManager,
    runner: Arc<RecordingRunner>,
    container: Arc<Container>,
    engines: Vec<Arc<ScriptEngine>>,
    store: Arc<FsStore>,
    fault: Arc<FaultStore>,
    dir: TempDir,
}

/// Policy seconds of a wait pass at 20 ms each.
fn daemon(
    dir: &TempDir,
    store: Arc<dyn Store>,
    runner: ContainerRunner,
    engines: &[Arc<ScriptEngine>],
) -> SessionManager {
    let manager = SessionManager::new(
        store,
        Arc::new(EventHub::default()),
        Arc::new(runner),
        ManagerConfig {
            rate_limit_unit: Duration::from_millis(20),
            state_dir: dir.path().to_owned(),
            ..ManagerConfig::default()
        },
    );
    for engine in engines {
        manager.register_engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    manager
}

impl World {
    fn new(engines: &[Arc<ScriptEngine>]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        let fault = FaultStore::new(Arc::clone(&store));
        let runner = RecordingRunner::new();
        let container = Arc::new(Container {
            mounted: Mutex::new(None),
            removal: Mutex::new(Removal::Works),
            removals: AtomicUsize::new(0),
            fault: Arc::clone(&fault),
            turns: Mutex::new(Vec::new()),
        });
        let turns = ContainerRunner::new(&runner, &container, &store);
        let faulty = Arc::clone(&fault) as Arc<dyn Store>;
        let manager = daemon(&dir, faulty, turns, engines);
        Self {
            manager,
            runner,
            container,
            engines: engines.to_vec(),
            store,
            fault,
            dir,
        }
    }

    /// Drops the daemon and starts another one, which adopts the session.
    async fn restart(self, sid: &str) -> Self {
        drop(self.manager);
        let store = Arc::clone(&self.store) as Arc<dyn Store>;
        let runner = RecordingRunner::new();
        self.container.removal(Removal::Works);
        let turns = ContainerRunner::new(&runner, &self.container, &self.store);
        if self.container.mounted.lock().unwrap().is_some() {
            turns.registry.bind(sid, SandboxId::new("c1"));
        }
        let manager = daemon(&self.dir, store, turns, &self.engines);
        manager.adopt_session(sid).await.unwrap();
        Self {
            manager,
            runner,
            ..self
        }
    }

    async fn create(&self, spec: SessionCreate) -> String {
        self.manager
            .create_session(failing_over(spec))
            .await
            .unwrap()
    }

    /// A session whose root runs until the gate `root` opens.
    async fn rooted(&self, spec: SessionCreate) -> String {
        let sid = self.create(spec).await;
        self.said(&sid, "root").await;
        sid
    }

    async fn spawn(&self, sid: &str, spec: SpawnSpec) -> String {
        self.manager.spawn_agent(sid, "a1", spec).await.unwrap()
    }

    async fn said(&self, sid: &str, mark: &str) {
        common_fake::wait_text(&self.store, sid, mark).await;
    }

    async fn until(&self, sid: &str, holds: impl Fn(&[Event]) -> bool) -> Vec<Event> {
        wait_until(&self.store, sid, holds).await
    }

    fn row(&self, sid: &str, agent: &str) -> AgentMeta {
        self.store.read_meta(sid).unwrap().agents[agent].clone()
    }

    /// Waits until the stored row of the agent holds a retry of that kind.
    async fn waits_for(&self, sid: &str, agent: &str, kind: &str) -> AgentMeta {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let row = self.store.read_meta(sid).unwrap().agents.remove(agent);
            let retry = row.as_ref().and_then(|row| row.retry.as_ref());
            if retry.is_some_and(|retry| retry.kind == kind) {
                return row.unwrap();
            }
            assert!(tokio::time::Instant::now() < deadline, "got {row:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn prompts(&self, engine: usize) -> Vec<String> {
        let specs = self.engines[engine].specs();
        specs.into_iter().map(|spec| spec.prompt).collect()
    }

    fn profile(&self, sid: &str, engine: &str) -> String {
        self.store.read_meta(sid).unwrap().config.profiles[engine].clone()
    }
}

/// A world whose child `a2` waits for the root's turn to end.
async fn held(rest: &[String]) -> (World, String) {
    let mut scripts = vec![gated("root"), limited(None)];
    scripts.extend_from_slice(rest);
    let world = World::new(&[ScriptEngine::new(&scripts)]);
    let sid = world.rooted(create_spec("orchestrate")).await;
    world.spawn(&sid, spawn_spec("help out")).await;
    world.waits_for(&sid, "a2", "failover").await;
    (world, sid)
}

#[tokio::test]
async fn a_failover_waits_for_the_other_turns_and_then_runs_under_the_fallback() {
    let limit = limited(None);
    let scripts = [&gated("root"), &limit, &done("helped"), &done("noted")];
    let world = World::new(&[ScriptEngine::new(&scripts.map(Clone::clone))]);
    let sid = world.rooted(create_spec("orchestrate")).await;
    world.spawn(&sid, spawn_spec("help out")).await;
    world.until(&sid, |events| !limits(events).is_empty()).await;
    tokio::time::sleep(SETTLE).await;
    assert_eq!(
        world.prompts(0),
        ["orchestrate", "help out"],
        "no turn starts ahead of the switch"
    );
    let row = world.waits_for(&sid, "a2", "failover").await;
    assert_eq!(row.retry.unwrap().charged_s, 0);
    assert_eq!(world.profile(&sid, "fake"), "default");

    world.runner.open_gate("root");
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    let limits = limits(&events);
    assert_eq!(limits.len(), 1);
    assert_eq!(limits[0].action, RateLimitedAction::Failover);
    assert_eq!(switches(&events), [("fake", "backup")]);
    let switch = events
        .iter()
        .position(|e| matches!(e, Event::SessionProfile(_)))
        .unwrap();
    assert!(nth_turn_start(&events, "a2", 0).unwrap() < switch);
    assert!(nth_turn_start(&events, "a2", 1).unwrap() > switch);
    let notice = "[ctx] Agent a2 completed: helped";
    assert_eq!(world.prompts(0), ["orchestrate", "help out", NUDGE, notice]);
    assert_eq!(world.row(&sid, "a2").retry, None);
    let mounted = world.container.profiles();
    assert_eq!(mounted, ["default", "default", "backup", "backup"]);
}

/// A codex process that dies while it waits out a provider's `Retry-After`
/// never said that the turn failed.
#[tokio::test]
async fn a_codex_wait_cut_short_is_held_until_the_switch() {
    let turn = |frames: &[&str]| {
        let mut script = vec![
            r#"{"id":2,"result":{"thread":{"id":"th-1"}}}"#,
            r#"{"id":3,"result":{"turn":{"id":"tu-1"}}}"#,
        ];
        script.extend_from_slice(frames);
        lines(&script)
    };
    let text = |text: &str| {
        format!(
            r#"{{"method":"item/completed","params":{{"item":{{"type":"agentMessage","id":"m-1","text":"{text}"}}}}}}"#
        )
    };
    let ended =
        r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#;
    let waiting = r#"{"method":"error","params":{"error":{"message":"Reconnecting... 1/5","codexErrorInfo":{"responseStreamDisconnected":{"httpStatusCode":429}},"additionalDetails":"exceeded retry limit, last status: 429 Too Many Requests"},"willRetry":true}}"#;
    let scripts = [
        turn(&[&text("root"), &gate_line("root"), ended]),
        turn(&[waiting, "#exit 1"]),
        turn(&[&text("helped"), ended]),
        turn(&[&text("noted"), ended]),
    ];
    let world = World::new(&[ScriptEngine::app_server(&scripts)]);
    let sid = world.rooted(create_spec("orchestrate")).await;
    world.spawn(&sid, spawn_spec("help out")).await;
    let row = world.waits_for(&sid, "a2", "failover").await;
    assert_eq!(row.retry.unwrap().charged_s, 0);
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.prompts(0), ["orchestrate", "help out"]);

    world.runner.open_gate("root");
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(limits(&events).len(), 1);
    assert_eq!(switches(&events), [("fake", "backup")]);
    let mounted = world.container.profiles();
    assert_eq!(mounted, ["default", "default", "backup", "backup"]);
}

#[tokio::test]
async fn a_limit_under_the_fallback_profile_is_waited_out() {
    let later = unix_now() + 3600;
    for reset in [None, Some(later)] {
        let scripts = [limited(None), limited(reset), done("recovered")];
        let world = World::new(&[ScriptEngine::new(&scripts)]);
        let sid = world.create(create_spec("work")).await;
        let events = world.until(&sid, |events| limits(events).len() == 2).await;
        let limits = limits(&events);
        assert_eq!(limits[0].action, RateLimitedAction::Failover);
        assert_eq!(limits[0].profile, "default");
        assert_eq!(limits[1].action, RateLimitedAction::Waiting);
        assert_eq!(limits[1].profile, "backup");
        assert!(limits[1].retry_at.is_some());
        if reset.is_none() {
            let events = wait_state(&world.store, &sid, SessionState::Completed).await;
            assert_eq!(switches(&events), [("fake", "backup")]);
            assert_eq!(world.engines[0].specs().len(), 3);
        } else {
            let row = wait_root_row(&world.store, &sid, |row| row.rate_waited_s > 0).await;
            assert!(row.retry.unwrap().charged_s > 3500);
            assert_eq!(world.engines[0].specs().len(), 2);
        }
    }

    // The wait's budget holds too.
    let scripts = [limited(None), limited(Some(later))];
    let world = World::new(&[ScriptEngine::new(&scripts)]);
    let mut spec = failing_over(create_spec("work"));
    spec.policies.as_mut().unwrap().rate_limit_wait_max_s = 60;
    let sid = world.manager.create_session(spec).await.unwrap();
    let events = wait_state(&world.store, &sid, SessionState::Failed).await;
    let actions: Vec<_> = limits(&events).into_iter().map(|l| l.action).collect();
    assert_eq!(
        actions,
        [RateLimitedAction::Failover, RateLimitedAction::Failing]
    );
    assert_eq!(world.engines[0].specs().len(), 2);
}

#[tokio::test]
async fn an_interrupt_of_a_held_failover_leaves_the_agent_idle() {
    let (world, sid) = held(&[done("helped"), done("noted")]).await;
    world.manager.interrupt(&sid, Some("a2")).await.unwrap();
    let events = world
        .until(&sid, |events| !interrupts(events).is_empty())
        .await;
    assert_eq!(interrupts(&events), ["a2"]);
    assert_eq!(world.row(&sid, "a2").retry, None);

    // The switch that was announced still lands; only a message starts the
    // agent again.
    world.runner.open_gate("root");
    world
        .until(&sid, |events| !switches(events).is_empty())
        .await;
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.prompts(0), ["orchestrate", "help out"]);
    world
        .manager
        .send(&sid, Some("a2"), "go on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(world.prompts(0)[2], "go on");
}

#[tokio::test]
async fn a_kill_ends_a_held_failover() {
    let (world, sid) = held(&[]).await;
    world.manager.kill(&sid).await.unwrap();
    world.runner.open_gate("root");
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.engines[0].specs().len(), 2);
    let meta = world.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    assert_eq!(meta.agents["a2"].retry, None);
    assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Killed));
    assert_eq!(meta.config.profiles["fake"], "default");
}

#[tokio::test]
async fn an_operators_switch_takes_the_place_of_the_fallback() {
    let (world, sid) = held(&[limited(None), done("helped"), done("noted")]).await;
    world
        .manager
        .set_profile(&sid, "fake", "third")
        .await
        .unwrap();
    // Another agent that is limited meanwhile joins that switch.
    world.spawn(&sid, spawn_spec("help too")).await;
    world.waits_for(&sid, "a3", "failover").await;
    assert_eq!(world.engines[0].specs().len(), 3);

    world.runner.open_gate("root");
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(switches(&events), [("fake", "third")]);
    assert_eq!(world.profile(&sid, "fake"), "third");
    let nudges = world.prompts(0).iter().filter(|p| *p == NUDGE).count();
    assert_eq!(nudges, 2);
}

/// The operator keeps the profile that was limited, so the agent tries it
/// once more, and that limit asks for the fallback again.
#[tokio::test]
async fn an_operators_switch_to_the_limited_profile_ends_the_wait() {
    let (world, sid) = held(&[limited(None), done("helped"), done("noted")]).await;
    world
        .manager
        .set_profile(&sid, "fake", "default")
        .await
        .unwrap();
    world.runner.open_gate("root");
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    let tried: Vec<_> = limits(&events).into_iter().map(|l| l.profile).collect();
    assert_eq!(tried, ["default", "default"]);
    assert_eq!(switches(&events), [("fake", "backup")]);
}

#[tokio::test]
async fn failovers_of_two_engines_both_apply() {
    let alpha = ScriptEngine::configured(
        "alpha",
        &[],
        &[
            gated("root"),
            limited(None),
            done("helped"),
            done("noted"),
            done("noted"),
        ],
    );
    let beta = ScriptEngine::configured("beta", &[], &[limited(None), done("helped")]);
    let world = World::new(&[alpha, beta]);
    let sid = world.rooted(two_engine_spec("orchestrate", "beta")).await;
    for (engine, id) in [("alpha", "a2"), ("beta", "a3")] {
        let spec = SpawnSpec {
            engine: Some(engine.to_owned()),
            ..spawn_spec("help out")
        };
        world.spawn(&sid, spec).await;
        world.waits_for(&sid, id, "failover").await;
    }
    world.runner.open_gate("root");
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(switches(&events), [("alpha", "backup"), ("beta", "backup")]);
    assert_eq!(world.prompts(1), ["help out", NUDGE]);
    assert_eq!(limits(&events).len(), 2);
}

/// An agent that is stopped sends no end report, and its turn may be the
/// one the switch waits for.
#[tokio::test]
async fn a_stopped_sibling_lets_the_failover_through() {
    let scripts = [
        gated("root"),
        gated("sibling"),
        limited(None),
        done("helped"),
        done("noted"),
    ];
    let world = World::new(&[ScriptEngine::new(&scripts)]);
    let sid = world.rooted(create_spec("orchestrate")).await;
    world.spawn(&sid, spawn_spec("run long")).await;
    world.said(&sid, "sibling").await;
    world.spawn(&sid, spawn_spec("help out")).await;
    world.waits_for(&sid, "a3", "failover").await;
    world.runner.open_gate("root");
    world.said(&sid, "gated done").await;
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.engines[0].specs().len(), 3);

    world.manager.stop_agent(&sid, "a1", "a2").await.unwrap();
    let events = world.until(&sid, |events| finished(events, "a3")).await;
    assert_eq!(switches(&events), [("fake", "backup")]);
    assert_eq!(world.prompts(0)[3], NUDGE);
}

#[tokio::test]
async fn a_restart_applies_the_switch_ahead_of_a_held_failover() {
    let (world, sid) = held(&[done("helped"), done("noted")]).await;
    let world = world.restart(&sid).await;
    world.manager.session_state(&sid).await.unwrap();
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.engines[0].specs().len(), 2, "adoption arms nothing");
    assert_eq!(world.profile(&sid, "fake"), "default");

    let meta = world.dir.path().join("sessions").join(&sid);
    world.runner.probe_file_at_spawn(meta.join("meta.json"));
    world.manager.arm_retries(&sid).await.unwrap();
    let events = world.until(&sid, |events| finished(events, "a2")).await;
    assert_eq!(switches(&events), [("fake", "backup")]);
    assert_eq!(world.prompts(0)[2], NUDGE);
    let stored = world.runner.probed()[0].clone().unwrap();
    let stored: SessionMeta = serde_json::from_str(&stored).unwrap();
    assert_eq!(stored.config.profiles["fake"], "backup");
}

/// Sets up where a daemon dies.
type Arm<'a> = &'a dyn Fn(&World);

/// Wherever the daemon dies, the agent's one retry runs in a container of
/// the stored profile, which is the one the log names last. Up to the point
/// where the operator's choice is stored it is lost, and the policy's
/// fallback takes its place.
#[tokio::test]
async fn a_daemon_that_dies_during_the_switch_leaves_one_retry_under_the_new_profile() {
    let switched: fn(&Event) -> bool = |e| matches!(e, Event::SessionProfile(_));
    let resumed: fn(&Event) -> bool = |e| matches!(e, Event::EngineResumed(_));
    let removal = |removal| move |world: &World| world.container.removal(removal);
    let points: [(&str, &str, Arm<'_>); 6] = [
        (
            "before the removal",
            "backup",
            &removal(Removal::DiesBefore),
        ),
        ("after the removal", "backup", &removal(Removal::DiesAfter)),
        ("before the switch is logged", "backup", &|world| {
            world.fault.crash_before(switched);
        }),
        ("before the write", "backup", &|world| {
            world.fault.crash_after(switched);
        }),
        ("after the write", "third", &|world| {
            world.fault.crash_before(resumed);
        }),
        ("before the retry is armed", "third", &|world| {
            world.fault.crash_after(resumed);
        }),
    ];
    for (point, profile, arm) in points {
        let (world, sid) = held(&[done("helped"), done("noted")]).await;
        world
            .manager
            .set_profile(&sid, "fake", "third")
            .await
            .unwrap();
        arm(&world);
        world.runner.open_gate("root");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !world.fault.crashed() {
            assert!(tokio::time::Instant::now() < deadline, "{point}: no crash");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        world.manager.session_state(&sid).await.unwrap();
        // What is left of the container has the stored profile.
        let stored = world.profile(&sid, "fake");
        let left = world.container.mounted.lock().unwrap().clone();
        let left = left.map_or(stored.clone(), |profiles| profiles["fake"].clone());
        assert_eq!(left, stored, "{point}");
        let (kept, kind) = match profile {
            "third" => ("third", "rate_limit"),
            _ => ("default", "failover"),
        };
        assert_eq!(stored, kept, "{point}");
        world.waits_for(&sid, "a2", kind).await;

        let world = world.restart(&sid).await;
        world.manager.arm_retries(&sid).await.unwrap();
        let events = world.until(&sid, |events| finished(events, "a2")).await;
        let last = switches(&events).pop();
        assert_eq!(last, Some(("fake", profile)), "{point}");
        assert_eq!(world.prompts(0)[2], NUDGE, "{point}");
        assert_eq!(world.profile(&sid, "fake"), profile, "{point}");
        let ran = world.container.profiles();
        assert_eq!(ran[..3], ["default", "default", profile], "{point}");
        let turns = seq_log(&world.store, &sid);
        let turns = turns
            .iter()
            .filter(|(_, e)| matches!(e, Event::TurnStarted(t) if t.agent_id == "a2"));
        assert_eq!(turns.count(), 2, "{point}");
    }
}

/// Nothing repeats an operator's switch that was logged and not stored, so
/// the next daemon logs the profile that is mounted.
#[tokio::test]
async fn a_switch_that_was_logged_and_not_stored_is_taken_back_on_the_log() {
    let world = World::new(&[ScriptEngine::new(&[done("one"), done("two")])]);
    let sid = world.create(create_spec("work")).await;
    wait_state(&world.store, &sid, SessionState::Completed).await;
    let switched: fn(&Event) -> bool = |e| matches!(e, Event::SessionProfile(_));
    world.fault.crash_after(switched);
    let switch = world.manager.set_profile(&sid, "fake", "third");
    let _ = switch.await;
    assert!(world.fault.crashed());

    let mut world = world.restart(&sid).await;
    // A second restart finds nothing left to correct.
    for _ in 0..2 {
        world.manager.session_state(&sid).await.unwrap();
        let log = seq_log(&world.store, &sid);
        let events: Vec<Event> = log.into_iter().map(|(_, event)| event).collect();
        assert_eq!(switches(&events), [("fake", "third"), ("fake", "default")]);
        assert_eq!(world.profile(&sid, "fake"), "default");
        world = world.restart(&sid).await;
    }
    let sent = world
        .manager
        .send(&sid, None, "more", None, None, None, true, false);
    sent.await.unwrap();
    let ran = || world.container.profiles().len() == 2;
    until("the turn", ran).await;
    assert_eq!(world.container.profiles(), ["default", "default"]);
}

/// The warnings on the log about a switch that could not be applied.
fn put_off(events: &[Event]) -> usize {
    let warnings = events.iter().filter(
        |e| matches!(e, Event::Log(l) if l.level == "warn" && l.message.contains("profile switch")),
    );
    warnings.count()
}

#[tokio::test]
async fn a_container_that_cannot_be_removed_runs_no_turn_and_the_switch_is_tried_again() {
    let (world, sid) = held(&[done("helped"), done("noted")]).await;
    world.container.removal(Removal::Fails);
    world.runner.open_gate("root");
    world.until(&sid, |events| put_off(events) > 0).await;
    // Several more tries pass, the first after 20 ms.
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.container.profiles(), ["default", "default"]);
    assert_eq!(world.profile(&sid, "fake"), "default");
    world.waits_for(&sid, "a2", "failover").await;

    world.container.removal(Removal::Works);
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(put_off(&events), 1, "one warning for all the tries");
    assert_eq!(switches(&events), [("fake", "backup")]);
    let mounted = world.container.profiles();
    assert_eq!(mounted, ["default", "default", "backup", "backup"]);
}

/// A container is created with the stored profile, so none is while the new
/// one is not stored. The log names each switch once, whatever it takes.
#[tokio::test]
async fn a_profile_that_cannot_be_stored_is_not_switched_to_yet() {
    for reverted in [false, true] {
        let (world, sid) = held(&[done("helped"), done("noted")]).await;
        world.container.removal(Removal::LosesTheWrite);
        world.runner.open_gate("root");
        world.until(&sid, |events| put_off(events) > 0).await;
        // Several more tries pass, the first after 20 ms.
        tokio::time::sleep(SETTLE).await;
        assert_eq!(world.container.profiles(), ["default", "default"]);
        assert_eq!(world.profile(&sid, "fake"), "default");
        world.container.removal(Removal::Works);
        if reverted {
            let mounted = world.manager.set_profile(&sid, "fake", "default");
            mounted.await.unwrap();
        }
        world.fault.fail_metas(false);
        let events = wait_state(&world.store, &sid, SessionState::Completed).await;
        assert_eq!(put_off(&events), 1);
        let (profile, logged) = if reverted {
            ("default", vec![("fake", "backup"), ("fake", "default")])
        } else {
            ("backup", vec![("fake", "backup")])
        };
        assert_eq!(switches(&events), logged);
        assert_eq!(world.profile(&sid, "fake"), profile);
        let mounted = world.container.profiles();
        assert_eq!(mounted, ["default", "default", profile, profile]);
    }
}

/// Docker takes the request and never answers. The try ends after 15 s, so
/// the session answers again.
#[tokio::test]
async fn a_hanging_removal_is_a_failed_try() {
    for killed in [false, true] {
        let (world, sid) = held(&[done("helped"), done("noted")]).await;
        world.container.removal(Removal::Hangs);
        world.runner.open_gate("root");
        until("the removal", || {
            world.container.removals.load(Ordering::SeqCst) == 1
        })
        .await;
        world.container.removal(Removal::Works);
        let ended = async {
            // No process runs, so nothing real is due in this time.
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(16)).await;
            tokio::time::resume();
        };
        if killed {
            let kill = tokio::time::timeout(Duration::from_secs(20), world.manager.kill(&sid));
            let (killed, ()) = tokio::join!(kill, ended);
            killed.expect("the kill is answered").unwrap();
            assert_eq!(world.profile(&sid, "fake"), "default");
            assert_eq!(world.container.profiles().len(), 2);
        } else {
            ended.await;
            let events = wait_state(&world.store, &sid, SessionState::Completed).await;
            assert_eq!(put_off(&events), 1);
            assert_eq!(switches(&events), [("fake", "backup")]);
        }
    }
}

/// The other agents' turns would run in the old container too, so they are
/// held with their input. A failed try is no engine death.
#[tokio::test]
async fn input_during_a_failing_switch_goes_out_once_after_it() {
    let (world, sid) = held(&[done("one"), done("two"), done("three")]).await;
    world.container.removal(Removal::Fails);
    let sent = world
        .manager
        .send(&sid, None, "more work", None, None, None, true, false);
    sent.await.unwrap();
    world.runner.open_gate("root");
    world.waits_for(&sid, "a1", "rate_limit").await;
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.container.profiles(), ["default", "default"]);
    let row = world.row(&sid, "a1");
    assert_eq!(row.queue[0].text, "more work");
    assert_eq!(row.rate_waited_s, 0);
    let state = world.manager.session_state(&sid).await.unwrap();
    assert_eq!(state, SessionState::Running);

    world.container.removal(Removal::Works);
    let events = wait_state(&world.store, &sid, SessionState::Completed).await;
    assert!(!events.iter().any(|e| matches!(e, Event::EngineDied(_))));
    let prompts = world.prompts(0);
    let sent = prompts.iter().filter(|p| p.contains("more work")).count();
    assert_eq!(sent, 1, "{prompts:?}");
    assert!(prompts.iter().any(|p| p == NUDGE), "{prompts:?}");
    let ran = world.container.profiles();
    assert!(
        ran[2..].iter().all(|profile| profile == "backup"),
        "{ran:?}"
    );
}

/// An interrupted agent stays idle once the switch is in.
#[tokio::test]
async fn an_interrupt_during_a_failing_switch_ends_every_wait() {
    let (world, sid) = held(&[done("never")]).await;
    world.container.removal(Removal::Fails);
    let sent = world
        .manager
        .send(&sid, None, "more work", None, None, None, true, false);
    sent.await.unwrap();
    world.runner.open_gate("root");
    world.waits_for(&sid, "a1", "rate_limit").await;
    world.manager.interrupt(&sid, None).await.unwrap();
    world.container.removal(Removal::Works);
    world
        .until(&sid, |events| !switches(events).is_empty())
        .await;
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.container.profiles().len(), 2);
    assert_eq!(world.row(&sid, "a1").queue[0].text, "more work");
    for agent in ["a1", "a2"] {
        assert_eq!(world.row(&sid, agent).retry, None, "{agent}");
    }
}

/// The root is interrupted while its child sits out a wait: the child goes on
/// by itself, so the session does not wait for the operator.
#[tokio::test]
async fn an_interrupted_root_beside_a_waiting_child_leaves_the_session_running() {
    let backup = RateLimitAction::Failover("backup".to_owned());
    for (kind, action) in [("failover", backup), ("rate_limit", RateLimitAction::Wait)] {
        let scripts = [gated("root"), limited(None), done("helped"), done("noted")];
        let world = World::new(&[ScriptEngine::new(&scripts)]);
        let mut spec = failing_over(create_spec("orchestrate"));
        let policies = spec.policies.as_mut().unwrap();
        policies.rate_limit = Some(RateLimitPolicy::All(action));
        let sid = world.manager.create_session(spec).await.unwrap();
        world.said(&sid, "root").await;
        world.spawn(&sid, spawn_spec("help out")).await;
        world.waits_for(&sid, "a2", kind).await;

        world.manager.interrupt(&sid, Some("a1")).await.unwrap();
        let events = wait_state(&world.store, &sid, SessionState::Completed).await;
        assert_eq!(interrupts(&events), ["a1"], "{kind}");
        let rested = events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::WaitingInput));
        assert!(!rested, "{kind}: the session read waiting_input");
        let notice = "[ctx] Agent a2 completed: helped";
        let prompts = world.prompts(0);
        assert_eq!(prompts, ["orchestrate", "help out", NUDGE, notice]);
    }
}

/// The new engine's profile was not limited, so nothing holds the agent.
#[tokio::test]
async fn a_held_agent_rebound_to_another_engine_starts_again() {
    let alpha = ScriptEngine::configured("alpha", &[], &[gated("root"), limited(None)]);
    let beta = ScriptEngine::configured("beta", &[], &[done("helped")]);
    let world = World::new(&[alpha, beta]);
    let sid = world.rooted(two_engine_spec("orchestrate", "beta")).await;
    let spec = SpawnSpec {
        engine: Some("alpha".to_owned()),
        ..spawn_spec("help out")
    };
    world.spawn(&sid, spec).await;
    world.waits_for(&sid, "a2", "failover").await;
    let rebound = world.manager.run(
        &sid,
        Some("a2"),
        Vec::new(),
        Some("fake-1"),
        None,
        Some("beta"),
        true,
        false,
    );
    rebound.await.unwrap();
    let events = world.until(&sid, |events| finished(events, "a2")).await;
    assert!(switches(&events).is_empty(), "the root still runs");
    let prompts = world.prompts(1);
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].ends_with(NUDGE), "{prompts:?}");
}

#[tokio::test]
async fn a_result_nudge_held_by_a_failing_switch_goes_out_as_one() {
    let world = World::new(&[ScriptEngine::new(&[gated("root"), done("no result")])]);
    let mut spec = create_spec("orchestrate");
    spec.result_schema = Some(serde_json::json!({"type": "object"}));
    let sid = world.rooted(spec).await;
    world.container.removal(Removal::Fails);
    let switch = world.manager.set_profile(&sid, "fake", "third");
    switch.await.unwrap();
    world.runner.open_gate("root");
    let row = world.waits_for(&sid, "a1", "rate_limit").await;
    assert_eq!(row.retry.unwrap().nudge.as_deref(), Some("result"));
    assert_eq!(world.prompts(0), ["orchestrate"]);

    world.container.removal(Removal::Works);
    wait_state(&world.store, &sid, SessionState::Failed).await;
    let prompts = world.prompts(0);
    assert_eq!(prompts.len(), 2);
    let demand = "[ctx] You have not submitted a result.";
    assert!(prompts[1].starts_with(demand), "{prompts:?}");
    assert_eq!(world.container.profiles(), ["default", "third"]);
}

#[tokio::test]
async fn a_kill_ends_the_tries_of_a_failing_switch() {
    let (world, sid) = held(&[]).await;
    world.container.removal(Removal::Fails);
    world.runner.open_gate("root");
    world.until(&sid, |events| put_off(events) > 0).await;
    world.manager.kill(&sid).await.unwrap();
    world.container.removal(Removal::Works);
    tokio::time::sleep(SETTLE).await;
    assert_eq!(world.profile(&sid, "fake"), "default");
    assert!(world.container.mounted.lock().unwrap().is_some());
}

/// The root has completed and a revived child sits out a wait of any kind.
#[tokio::test]
async fn a_session_is_not_completed_while_an_agent_holds_a_retry() {
    let busy = lines(&[&overload_line("busy"), EXIT_FAILED]);
    let backup = RateLimitAction::Failover("backup".to_owned());
    for (kind, cut, action) in [
        ("failover", limited(None), backup),
        ("rate_limit", limited(None), RateLimitAction::Wait),
        ("overload", busy, RateLimitAction::Wait),
    ] {
        let scripts = [
            gated("root"),
            done("helped"),
            done("noted"),
            cut,
            done("helped again"),
            done("noted again"),
        ];
        let world = World::new(&[ScriptEngine::new(&scripts)]);
        let mut spec = failing_over(create_spec("orchestrate"));
        let policies = spec.policies.as_mut().unwrap();
        policies.rate_limit = Some(RateLimitPolicy::All(action));
        let sid = world.manager.create_session(spec).await.unwrap();
        world.said(&sid, "root").await;
        world.spawn(&sid, spawn_spec("help out")).await;
        world.until(&sid, |events| finished(events, "a2")).await;
        world.runner.open_gate("root");
        world.until(&sid, |events| completions(events) == 1).await;

        let sent = world
            .manager
            .send(&sid, Some("a2"), "help more", None, None, None, true, false);
        sent.await.unwrap();
        if kind != "failover" {
            world.waits_for(&sid, "a2", kind).await;
            let state = world.manager.session_state(&sid).await.unwrap();
            assert_eq!(state, SessionState::Running, "{kind}");
            assert!(world.manager.claim_finished(&sid).await.is_err());
        }
        let events = world.until(&sid, |events| completions(events) == 2).await;
        let end = events
            .iter()
            .rposition(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"));
        assert_eq!(completions(&events[..end.unwrap()]), 1, "{kind}");
        assert_eq!(world.engines[0].specs().len(), 6, "{kind}");
    }
}

#[tokio::test]
async fn a_rate_limit_retry_stays_within_the_caps() {
    let actions = [
        RateLimitAction::Wait,
        RateLimitAction::Failover("backup".to_owned()),
    ];
    for action in actions {
        let world = World::new(&[ScriptEngine::new(&[limited(None), done("over the cap")])]);
        let mut spec = create_spec("work");
        spec.caps = Some(Caps {
            max_turns_per_agent: Some(1),
            ..Caps::default()
        });
        spec.policies = Some(Policies {
            rate_limit: Some(RateLimitPolicy::PerEngine(BTreeMap::from([(
                "fake".to_owned(),
                action.clone(),
            )]))),
            ..Policies::default()
        });
        let sid = world.manager.create_session(spec).await.unwrap();
        world.until(&sid, |events| finished(events, "a1")).await;
        let events = wait_state(&world.store, &sid, SessionState::Failed).await;
        assert_eq!(limits(&events), [], "{action:?}: no retry is announced");
        let row = world.row(&sid, "a1");
        assert_eq!(row.status, Some(AgentStatus::CapExceeded), "{action:?}");
        assert_eq!(world.engines[0].specs().len(), 1, "{action:?}");
    }
}
