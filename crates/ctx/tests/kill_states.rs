//! A kill, a key revocation, and a deletion end a session in every state:
//! while its create or fork is under way, with a failed root over a live
//! child, after a daemon death cut them, and on an engine this build has
//! no adapter for. No such session starts a turn or keeps a container.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use async_trait::async_trait;
use ctx::config::{Config, EngineConfig};
use ctx::engine::{Engine, ExecSpec};
use ctx::image::cache::BinaryCache;
use ctx::profiles::ShadowMap;
use ctx::remote::{MintedKey, Registry};
use ctx::sandbox::{ExecHandle, SandboxDriver, SandboxError, SandboxId, SandboxInfo, SandboxSpec};
use ctx::server::{ServeError, Server};
use ctx::session::{ForkSeed, IdleReaper, PendingKind, ReaperConfig, SessionError, SpawnSpec};
use ctx::store::{FsStore, RawTurn, SessionListing, SessionMeta, Store, StoreError};
use ctx::wire::{
    AgentStatus, EngineDeathPolicy, ErrorCode, Event, EventFrame, ForkMechanism, ForkWorkspace,
    Hello, KeyRevoke, Policies, Request, ResFrame, SessionCreate, SessionDelete, SessionFork,
    SessionForkOk, SessionInterrupt, SessionKill, SessionList, SessionRun, SessionSend,
    SessionState, SessionSteer, Usage,
};
use ctx::{Ctx, CtxError};
use futures_util::poll;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, decode, final_line, lines, session_line, sleep_line,
    spawn_spec, unix_now, usage_line, wait_state,
};
use common_wire::Client;

const WAIT: Duration = Duration::from_secs(20);

/// Long enough for a turn that was going to start to have started.
const QUIET: Duration = Duration::from_millis(700);

/// The scripted engine runs under a shipped adapter's id, for which the
/// daemon takes a cached binary.
const ENGINE: &str = "claude";
const VERSION: &str = "1.0.0";

fn spec() -> SessionCreate {
    SessionCreate {
        engine: ENGINE.to_owned(),
        profiles: BTreeMap::from([(ENGINE.to_owned(), "default".to_owned())]),
        ..create_spec("work")
    }
}

fn done(text: &str) -> String {
    lines(&[
        session_line("es-1"),
        final_line(text),
        usage_line(0.0),
        EXIT_OK.to_owned(),
    ])
}

/// A store call a test can act at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Call {
    /// The append of a fork's `session.lineage` event.
    Lineage,
    /// The read of the raw log count, an adoption's last read.
    RawTurnCount,
    /// The read of the runtime directory, where a session's sockets go.
    RunDir,
    /// The first read of a session's meta or log.
    Read,
    /// A write of a session's meta.
    WriteMeta,
    /// A create or a fork is about to store its session.
    Mint,
    /// It has stored the session, and prepared nothing else of it.
    Minted,
}

type Action = Box<dyn FnOnce() + Send>;

/// The filesystem store, with one action to run at one call, one session
/// whose meta cannot be written, listings and appends that can fail, and a
/// point from which nothing is stored, as if the daemon was killed there.
struct HookStore {
    inner: Arc<FsStore>,
    hook: Mutex<Option<(Call, String, Action)>>,
    frozen: Mutex<Option<String>>,
    unlisted: AtomicBool,
    unlogged: AtomicBool,
    /// How many more writes are stored before the daemon is dead.
    writes_left: Mutex<Option<usize>>,
    died: AtomicBool,
}

fn injected_fault() -> StoreError {
    StoreError::Io {
        path: PathBuf::new(),
        source: std::io::Error::other("injected store fault"),
    }
}

impl HookStore {
    fn new(inner: Arc<FsStore>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            hook: Mutex::new(None),
            frozen: Mutex::new(None),
            unlisted: AtomicBool::new(false),
            unlogged: AtomicBool::new(false),
            writes_left: Mutex::new(None),
            died: AtomicBool::new(false),
        })
    }

    /// Runs `action` at the next such call; an empty `sid` is any session.
    fn at(&self, call: Call, sid: &str, action: impl FnOnce() + Send + 'static) {
        *self.hook.lock().unwrap() = Some((call, sid.to_owned(), Box::new(action)));
    }

    /// Parks the next such call until the returned [`Park`] lets it go on.
    fn park(&self, call: Call, sid: &str) -> Park {
        let (here, parked) = mpsc::channel();
        let (release, go_on) = mpsc::channel::<()>();
        self.at(call, sid, move || {
            let _ = here.send(());
            let _ = go_on.recv();
        });
        Park {
            parked: Some(parked),
            release,
        }
    }

    fn reach(&self, call: Call, sid: &str) {
        let action = {
            let mut hook = self.hook.lock().unwrap();
            match &*hook {
                Some((at, of, _)) if *at == call && (of.is_empty() || of == sid) => hook.take(),
                _ => None,
            }
        };
        if let Some((_, _, action)) = action {
            action();
        }
    }

    /// Stores so many more writes and nothing after them; `None` stores
    /// everything again.
    fn die_after(&self, writes: Option<usize>) {
        *self.writes_left.lock().unwrap() = writes;
        self.died.store(false, Ordering::SeqCst);
    }

    /// Whether a write came after the last one stored.
    fn died(&self) -> bool {
        self.died.load(Ordering::SeqCst)
    }

    fn spend_write(&self) -> Result<(), StoreError> {
        match &mut *self.writes_left.lock().unwrap() {
            None => Ok(()),
            Some(0) => {
                self.died.store(true, Ordering::SeqCst);
                Err(injected_fault())
            }
            Some(left) => {
                *left -= 1;
                Ok(())
            }
        }
    }

    /// Makes the meta writes of a session fail, or of none.
    fn freeze(&self, sid: Option<&str>) {
        *self.frozen.lock().unwrap() = sid.map(str::to_owned);
    }
}

struct Park {
    parked: Option<mpsc::Receiver<()>>,
    release: mpsc::Sender<()>,
}

impl Park {
    async fn reached(&mut self) {
        let parked = self.parked.take().unwrap();
        tokio::task::spawn_blocking(move || parked.recv_timeout(WAIT).unwrap())
            .await
            .unwrap();
    }

    fn release(&self) {
        self.release.send(()).unwrap();
    }
}

impl Store for HookStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        self.reach(Call::Mint, sid);
        self.inner.create_session(sid, meta, shadow)?;
        self.reach(Call::Minted, sid);
        Ok(())
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        let meta = self.inner.read_meta(sid);
        self.reach(Call::Read, sid);
        meta
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        if self.frozen.lock().unwrap().as_deref() == Some(sid) {
            return Err(injected_fault());
        }
        self.reach(Call::WriteMeta, sid);
        self.spend_write()?;
        self.inner.write_meta(sid, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: ctx::store::EventDetails,
    ) -> Result<EventFrame, StoreError> {
        if matches!(event, Event::SessionLineage(_)) {
            self.reach(Call::Lineage, sid);
        }
        if self.unlogged.load(Ordering::SeqCst) {
            return Err(injected_fault());
        }
        self.spend_write()?;
        self.inner.append_record(sid, event, details)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        let events = self.inner.events_after(sid, after_seq);
        self.reach(Call::Read, sid);
        events
    }

    fn scan_records(
        &self,
        sid: &str,
        after: Option<u64>,
        visit: &mut dyn FnMut(EventFrame, ctx::store::EventDetails) -> bool,
    ) -> Result<(), StoreError> {
        self.inner.scan_records(sid, after, visit)
    }

    fn last_seq(&self, sid: &str) -> Result<u64, StoreError> {
        self.inner.last_seq(sid)
    }

    fn list_sessions(&self) -> Result<SessionListing, StoreError> {
        if self.unlisted.load(Ordering::SeqCst) {
            return Err(injected_fault());
        }
        self.inner.list_sessions()
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        self.inner.delete_session(sid)
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        self.inner.create_raw_turn(sid, turn)
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        let count = self.inner.raw_turn_count(sid);
        self.reach(Call::RawTurnCount, sid);
        count
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        self.reach(Call::RunDir, sid);
        self.inner.run_dir(sid)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        self.inner.engine_state_dir(sid, engine)
    }
}

/// The fake driver, with removals and lookups that can fail or wait, and
/// processes that can fail to start.
struct Driver {
    fake: FakeDriver,
    refuses: AtomicBool,
    gate: Mutex<Option<Arc<Semaphore>>>,
    /// The one container whose removal waits at the gate; `None` is all.
    gated: Mutex<Option<&'static str>>,
    unlisted: AtomicBool,
    list_gate: Mutex<Option<Arc<Semaphore>>>,
    starts_nothing: AtomicBool,
    /// Removals asked for.
    asked: Semaphore,
    /// Lookups asked for.
    listed: Semaphore,
}

#[async_trait]
impl SandboxDriver for Driver {
    async fn create(&self, spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        self.fake.create(spec).await
    }

    async fn exec(
        &self,
        id: &SandboxId,
        spec: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        if self.starts_nothing.load(Ordering::SeqCst) {
            return Err(SandboxError::NoProcess);
        }
        self.fake.exec(id, spec).await
    }

    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError> {
        self.asked.add_permits(1);
        let gate = self.gate.lock().unwrap().clone();
        let gated = self
            .gated
            .lock()
            .unwrap()
            .is_none_or(|of| of == id.as_str());
        if let Some(gate) = gate.filter(|_| gated) {
            let _ = gate.acquire().await;
        }
        if self.refuses.load(Ordering::SeqCst) {
            return Err(SandboxError::NoProcess);
        }
        self.fake.listing.lock().unwrap().retain(|b| b.id != *id);
        self.fake.destroy(id).await
    }

    async fn list(&self, labels: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        self.listed.add_permits(1);
        let gate = self.list_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            let _ = gate.acquire().await;
        }
        if self.unlisted.load(Ordering::SeqCst) {
            return Err(SandboxError::NoProcess);
        }
        self.fake.list(labels).await
    }
}

/// A state directory with one key, and what its daemons start with.
struct World {
    dir: TempDir,
    store: Arc<FsStore>,
    hooks: Arc<HookStore>,
    key: MintedKey,
    max_sessions: Option<u32>,
    /// The daemons started so far.
    starts: AtomicUsize,
}

impl World {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state");
        let store = Arc::new(FsStore::open(&state).unwrap());
        let key = Registry::open(&state)
            .unwrap()
            .create(None, &["admin".to_owned()], None)
            .unwrap();
        // A complete cache entry, so a sandbox mounts the engine without a
        // download.
        let binary = BinaryCache::new(&state).version_dir(ENGINE, VERSION);
        std::fs::create_dir_all(&binary).unwrap();
        std::fs::write(binary.join(ENGINE), "bin").unwrap();
        let record = json!({"version": VERSION, "size": 3, "checksum": "seeded"});
        std::fs::write(binary.join("meta.json"), record.to_string()).unwrap();
        Self {
            hooks: HookStore::new(Arc::clone(&store)),
            store,
            key,
            max_sessions: None,
            starts: AtomicUsize::new(0),
            dir,
        }
    }

    fn state(&self) -> PathBuf {
        self.dir.path().join("state")
    }

    /// Stores a session of the key, as a daemon that died left it.
    fn stored(&self, sid: &str, state: SessionState, agents: &Value) {
        let meta: SessionMeta = serde_json::from_value(json!({
            "config": spec(),
            "state": state,
            "agents": agents,
            "pins": {ENGINE: VERSION},
            "owner": self.key.key.id,
        }))
        .unwrap();
        self.store
            .create_session(sid, &meta, &ShadowMap::new())
            .unwrap();
    }

    fn edit(&self, sid: &str, edit: impl FnOnce(&mut SessionMeta)) {
        let mut meta = self.store.read_meta(sid).unwrap();
        edit(&mut meta);
        self.store.write_meta(sid, &meta).unwrap();
    }

    fn state_of(&self, sid: &str) -> SessionState {
        self.store.read_meta(sid).unwrap().state
    }

    /// The reason on the log of the killed transition.
    fn killed_for(&self, sid: &str) -> Option<String> {
        let events = decode(&self.store.events_after(sid, 0).unwrap());
        events.into_iter().rev().find_map(|event| match event {
            Event::SessionState(change) if change.state == SessionState::Killed => change.reason,
            _ => None,
        })
    }

    /// The sockets of a session that something listens on.
    async fn open_sockets(&self, sid: &str) -> Vec<PathBuf> {
        let run = self.state().join("sessions").join(sid).join("run");
        let mut open = Vec::new();
        for entry in std::fs::read_dir(run).unwrap() {
            let path = entry.unwrap().path();
            if UnixStream::connect(&path).await.is_ok() {
                open.push(path);
            }
        }
        open
    }

    fn revoked(&self) -> String {
        format!("key {} revoked", self.key.key.id)
    }

    /// Starts a daemon as `ctx serve --reattach-all` does, with a live
    /// container `box-<sid>` per named session.
    async fn start(&self, scripts: &[String], containers: &[&str]) -> Daemon {
        let driver = Arc::new(Driver {
            fake: FakeDriver::new(),
            refuses: AtomicBool::new(false),
            gate: Mutex::new(None),
            gated: Mutex::new(None),
            unlisted: AtomicBool::new(false),
            list_gate: Mutex::new(None),
            starts_nothing: AtomicBool::new(false),
            asked: Semaphore::new(0),
            listed: Semaphore::new(0),
        });
        let config = EngineConfig {
            version: Some(VERSION.to_owned()),
            ..EngineConfig::default()
        };
        let engine = ScriptEngine::configured(ENGINE, &[], scripts);
        let ctx = Ctx::builder()
            .config(Config {
                state_dir: self.state(),
                engines: BTreeMap::from([(ENGINE.to_owned(), config)]),
                ..Config::default()
            })
            .engine(engine as Arc<dyn Engine>)
            .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
            .store(Arc::clone(&self.hooks) as Arc<dyn Store>)
            .build()
            .await
            .unwrap();
        let digest = ctx.registry().scope().digest.clone();
        let boxed = containers.iter().map(|sid| SandboxInfo {
            id: SandboxId::new(format!("box-{sid}")),
            session: Some((*sid).to_owned()),
            state_dir: Some(digest.clone()),
            mounts: Vec::new(),
            running: true,
        });
        *driver.fake.listing.lock().unwrap() = boxed.collect();
        let orphans = ctx
            .manager()
            .reconcile_orphans(&ctx.registry())
            .await
            .unwrap();
        let adopted = ctx.adopt_pending_retries().await.unwrap();
        for sid in &orphans {
            let _ = ctx.adopt_session(sid).await;
        }
        let server = Server::with_core(&ctx).with_max_sessions(self.max_sessions);
        // A process that another test forks can hold a dead daemon's listener
        // open for a moment, and a daemon on that path would not start.
        let nth = self.starts.fetch_add(1, Ordering::SeqCst);
        let socket = self.dir.path().join(format!("ctx-{nth}.sock"));
        let task = {
            let socket = socket.clone();
            tokio::spawn(async move { server.serve_unix(&socket).await })
        };
        while UnixStream::connect(&socket).await.is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Daemon {
            ctx,
            socket,
            driver,
            orphans,
            adopted,
            task,
        }
    }
}

struct Daemon {
    ctx: Ctx,
    socket: PathBuf,
    driver: Arc<Driver>,
    orphans: Vec<String>,
    /// The sessions the start adopted for their pending retry.
    adopted: Vec<String>,
    task: JoinHandle<Result<(), ServeError>>,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Daemon {
    /// A connection with host authority, or a key's when `token` is given.
    async fn client(&self, token: Option<&str>) -> Client<UnixStream> {
        let mut client = common_wire::connect(&self.socket).await;
        let hello = Request::Hello(Hello {
            proto: vec![3],
            key: token.map(str::to_owned),
            caps: Vec::new(),
        });
        let res = request(&mut client, &hello).await;
        assert!(res.ok, "hello failed: {res:?}");
        client
    }

    /// Answers one request on a connection of its own.
    async fn ask(&self, req: &Request) -> ResFrame {
        request(&mut self.client(None).await, req).await
    }

    /// Runs `ctx key revoke`; its exit code and what it says on stderr.
    async fn revoke_by_cli(&self, world: &World) -> (Option<i32>, String) {
        let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
            .args(["key", "revoke", &world.key.key.id, "--socket"])
            .arg(&self.socket)
            .output()
            .await
            .unwrap();
        let said = String::from_utf8(output.stderr).unwrap();
        (output.status.code(), said)
    }

    /// Makes every lookup of containers from now on wait at the returned
    /// gate.
    fn gate_lookups(&self) -> Arc<Semaphore> {
        let gate = Arc::new(Semaphore::new(0));
        *self.driver.list_gate.lock().unwrap() = Some(Arc::clone(&gate));
        let listed = self.driver.listed.available_permits();
        self.driver.listed.forget_permits(listed);
        gate
    }

    /// Waits until the first turn's process was started.
    async fn running(&self) {
        self.started(1).await;
    }

    async fn started(&self, turns: usize) {
        let deadline = tokio::time::Instant::now() + WAIT;
        while self.execs() < turns {
            assert!(tokio::time::Instant::now() < deadline, "no turn {turns}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// A reaper that never kills an orphan, unless `orphan_ttl` is given.
    fn reaper(&self, orphan_ttl: Option<Duration>) -> IdleReaper {
        let config = ReaperConfig {
            orphan_ttl,
            poll: Duration::from_millis(10),
            ..ReaperConfig::default()
        };
        IdleReaper::spawn(self.ctx.manager(), self.ctx.registry(), config)
    }

    fn execs(&self) -> usize {
        self.driver.fake.engine_execs()
    }

    fn destroyed(&self) -> Vec<String> {
        let mut ids = self.driver.fake.destroyed_ids();
        ids.sort();
        ids
    }

    /// Makes the binary download of every create wait until the returned
    /// gate closes, then answer `result`.
    fn gate_downloads(&self, fails: bool) -> Arc<Semaphore> {
        let gate = Arc::new(Semaphore::new(0));
        let held = Arc::clone(&gate);
        let manager = self.ctx.manager();
        manager.set_binary_ensurer(Box::new(move |_, _, _| {
            let held = Arc::clone(&held);
            Box::pin(async move {
                let _ = held.acquire().await;
                if fails {
                    return Err(SessionError::Internal {
                        detail: "offline".to_owned(),
                    });
                }
                Ok(())
            })
        }));
        gate
    }
}

/// Moves the clock on, so every wait of up to `by` is over.
async fn pass(by: Duration) {
    tokio::time::pause();
    tokio::time::advance(by).await;
    tokio::time::resume();
}

async fn request(client: &mut Client<UnixStream>, req: &Request) -> ResFrame {
    common_wire::send_req(client, "r", req).await;
    answer(client).await
}

/// The next answer, past the events a created session streams.
async fn answer(client: &mut Client<UnixStream>) -> ResFrame {
    common_wire::next_res_collecting(client, &mut Vec::new(), WAIT).await
}

fn create() -> Request {
    Request::SessionCreate(Box::new(spec()))
}

fn kill(sid: &str) -> Request {
    Request::SessionKill(SessionKill {
        session: sid.to_owned(),
    })
}

fn delete(sid: &str) -> Request {
    Request::SessionDelete(SessionDelete {
        session: sid.to_owned(),
    })
}

fn send(sid: &str) -> Request {
    Request::SessionSend(SessionSend {
        session: sid.to_owned(),
        text: "go on".to_owned(),
        agent: None,
        model: None,
        effort: None,
        engine: None,
        restart: false,
    })
}

fn steer(sid: &str, agent: &str) -> Request {
    Request::SessionSteer(SessionSteer {
        session: sid.to_owned(),
        agent: Some(agent.to_owned()),
        text: "this way".to_owned(),
        restart: false,
    })
}

fn interrupt(sid: &str, agent: &str) -> Request {
    Request::SessionInterrupt(SessionInterrupt {
        session: sid.to_owned(),
        agent: Some(agent.to_owned()),
    })
}

/// Moves a finished root to another model, which starts no turn.
fn rebind(sid: &str) -> Request {
    Request::SessionRun(SessionRun {
        session: sid.to_owned(),
        agent: None,
        messages: Vec::new(),
        model: Some("fake-2".to_owned()),
        effort: None,
        engine: None,
        restart: false,
    })
}

fn fork(sid: &str) -> Request {
    Request::SessionFork(SessionFork {
        session: sid.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    })
}

fn turns_started(world: &World, sid: &str) -> usize {
    let frames = world.store.events_after(sid, 0).unwrap();
    frames.iter().filter(|f| f.r#type == "turn.started").count()
}

fn revoke(world: &World) -> Request {
    Request::KeyRevoke(KeyRevoke {
        key: world.key.key.id.clone(),
    })
}

fn assert_killed(res: &ResFrame, sid: &str) {
    let error = res.error.as_ref().unwrap_or_else(|| panic!("{res:?}"));
    assert_eq!(
        (error.code, error.message.as_str()),
        (
            ErrorCode::Conflict,
            &*format!("session operation failed: session {sid} is killed")
        )
    );
}

fn row(more: &Value) -> Value {
    let mut row = json!({"engine": ENGINE, "model": "fake-1", "depth": 0});
    let fields = row.as_object_mut().unwrap();
    fields.extend(more.as_object().unwrap().clone());
    row
}

/// A pending rate-limit retry, due in so many milliseconds.
fn retry_in(ms: i64) -> Value {
    json!({"kind": "rate_limit", "due_ms": unix_now() * 1000 + ms, "charged_s": 1})
}

/// A failed root over a child with the given fields.
fn failed_over(child: &Value) -> Value {
    let mut child = row(child);
    child["parent_id"] = json!("a1");
    child["depth"] = json!(1);
    json!({"a1": row(&json!({"status": "failed"})), "a2": child})
}

/// The one session a create or a fork has under way.
async fn under_way(world: &World, known: &[&str]) -> String {
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        for (sid, meta) in world.store.list_sessions().unwrap().sessions {
            if meta.state == SessionState::Created && !known.contains(&&*sid) {
                return sid;
            }
        }
        assert!(tokio::time::Instant::now() < deadline, "nothing under way");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_start_ends_the_sessions_of_a_revoked_key() {
    let world = World::new();
    let waits = json!({"a1": row(&json!({"retry": retry_in(-1000)}))});
    world.stored("s1", SessionState::Running, &waits);
    world.stored("s2", SessionState::Running, &json!({"a1": row(&json!({}))}));
    let over = json!({"a1": row(&json!({"status": "completed"}))});
    world.stored("s3", SessionState::Completed, &over);
    world.stored("s4", SessionState::Running, &waits);
    world.edit("s4", |meta| {
        meta.owner = None;
        let root = meta.agents.get_mut("a1").unwrap();
        root.retry.as_mut().unwrap().due_ms += 3_600_000;
    });
    // The daemon died before the revocation reached the sessions.
    let keys = Registry::open(world.state()).unwrap();
    keys.revoke(&world.key.key.id).unwrap();

    let daemon = world.start(&[], &["s1", "s2"]).await;
    tokio::time::sleep(QUIET).await;
    assert_eq!(daemon.adopted, ["s4"]);
    assert_eq!(daemon.execs(), 0);
    for sid in ["s1", "s2"] {
        assert_eq!(world.state_of(sid), SessionState::Killed, "{sid}");
        assert_eq!(world.killed_for(sid), Some(world.revoked()), "{sid}");
        let meta = world.store.read_meta(sid).unwrap();
        assert_eq!(meta.agents["a1"].status, Some(AgentStatus::Killed));
        assert_eq!(meta.agents["a1"].retry, None);
    }
    assert_eq!(world.state_of("s3"), SessionState::Completed);
    assert_eq!(daemon.destroyed(), ["box-s1", "box-s2"]);
}

#[tokio::test]
async fn a_session_of_a_revoked_key_that_cannot_be_killed_runs_nothing() {
    let world = World::new();
    let waits = json!({"a1": row(&json!({"retry": retry_in(-1000)}))});
    world.stored("s1", SessionState::Running, &waits);
    let keys = Registry::open(world.state()).unwrap();
    keys.revoke(&world.key.key.id).unwrap();
    world.hooks.freeze(Some("s1"));

    let daemon = world.start(&[], &[]).await;
    assert!(daemon.adopted.is_empty(), "{:?}", daemon.adopted);
    let sent = daemon.ask(&send("s1")).await;
    assert_eq!(sent.error.unwrap().code, ErrorCode::Conflict);
    assert!(daemon.ctx.adopt_session("s1").await.is_err());
    assert!(!daemon.ctx.manager().has_session("s1"));
    let open = world.open_sockets("s1").await;
    assert!(open.is_empty(), "{open:?}");
    let again = daemon.ask(&revoke(&world)).await;
    assert!(again.ok, "{again:?}");
    assert_eq!(again.data, Some(json!({"failed_sessions": ["s1"]})));
    tokio::time::sleep(QUIET).await;
    assert_eq!(daemon.execs(), 0);
    assert_eq!(world.state_of("s1"), SessionState::Running);
    drop(daemon);

    world.hooks.freeze(None);
    let daemon = world.start(&[], &[]).await;
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    assert_eq!(world.killed_for("s1"), Some(world.revoked()));
    let again = daemon.ask(&revoke(&world)).await;
    assert_eq!((again.ok, again.data), (true, None));
    assert_eq!(daemon.execs(), 0);
}

#[tokio::test]
async fn a_revocation_that_lists_no_sessions_says_so_and_stops_their_turns() {
    let world = World::new();
    let waits = json!({"a1": row(&json!({"retry": retry_in(3_600_000)}))});
    world.stored("s1", SessionState::Running, &waits);
    let daemon = world.start(&[], &[]).await;
    assert_eq!(daemon.adopted, ["s1"]);
    world.hooks.unlisted.store(true, Ordering::SeqCst);
    let revoked = daemon.ask(&revoke(&world)).await.error.unwrap();
    assert_eq!(revoked.code, ErrorCode::Internal);
    let expected = "the key is revoked, but its sessions could not be listed";
    assert!(revoked.message.starts_with(expected), "{revoked:?}");
    // The retry comes due.
    pass(Duration::from_hours(2)).await;
    let retry = || {
        let meta = world.store.read_meta("s1").unwrap();
        meta.agents["a1"].retry.clone()
    };
    let deadline = tokio::time::Instant::now() + WAIT;
    while retry().is_some() {
        assert!(tokio::time::Instant::now() < deadline, "the retry is held");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(world.state_of("s1"), SessionState::Running);
    // The session's task still runs, and refuses.
    assert!(daemon.ctx.manager().has_session("s1"));
    let sent = daemon.ask(&send("s1")).await.error.unwrap();
    assert_eq!(sent.code, ErrorCode::Conflict);
    assert!(sent.message.contains("is revoked"), "{sent:?}");
    assert_eq!(turns_started(&world, "s1"), 0);
    assert_eq!(daemon.execs(), 0);
    world.hooks.unlisted.store(false, Ordering::SeqCst);
    assert!(daemon.ask(&revoke(&world)).await.ok);
    assert_eq!(world.state_of("s1"), SessionState::Killed);
}

#[tokio::test]
async fn a_revocation_names_the_container_it_could_not_remove_and_the_next_removes_it() {
    for restart in [false, true] {
        let world = World::new();
        let idle = json!({"a1": row(&json!({}))});
        world.stored("s1", SessionState::Running, &idle);
        let mut daemon = world.start(&[], &["s1"]).await;
        daemon.driver.refuses.store(true, Ordering::SeqCst);
        let first = daemon.ask(&revoke(&world)).await;
        assert!(first.ok, "{first:?}");
        assert_eq!(first.data, Some(json!({"failed_sessions": ["s1"]})));
        assert_eq!(world.state_of("s1"), SessionState::Killed);
        assert!(daemon.destroyed().is_empty());
        let (code, said) = daemon.revoke_by_cli(&world).await;
        assert_eq!(code, Some(1), "{said}");
        assert!(said.contains("not ended: s1;"), "{said}");

        if restart {
            drop(daemon);
            daemon = world.start(&[], &["s1"]).await;
        } else {
            daemon.driver.refuses.store(false, Ordering::SeqCst);
            let second = daemon.ask(&revoke(&world)).await;
            assert_eq!((second.ok, second.data), (true, None));
        }
        assert_eq!(daemon.destroyed(), ["box-s1"], "restart: {restart}");
        let (code, said) = daemon.revoke_by_cli(&world).await;
        assert_eq!((code, said.as_str()), (Some(0), ""));
    }
}

#[tokio::test]
async fn a_revocation_ends_a_failed_session_with_a_live_child() {
    let world = World::new();
    let agents = failed_over(&json!({"retry": retry_in(3_600_000)}));
    world.stored("s1", SessionState::Failed, &agents);
    let daemon = world.start(&[], &[]).await;
    assert_eq!(daemon.adopted, ["s1"]);
    assert!(daemon.ask(&revoke(&world)).await.ok);
    let meta = world.store.read_meta("s1").unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    let child = &meta.agents["a2"];
    assert_eq!(child.status, Some(AgentStatus::Killed));
    assert_eq!(child.retry, None);
    assert_eq!(world.killed_for("s1"), Some(world.revoked()));
}

#[tokio::test]
async fn a_revocation_kills_what_runs_while_docker_does_not_answer() {
    let world = World::new();
    let ended = json!({"a1": row(&json!({"status": "killed"}))});
    world.stored("s1", SessionState::Killed, &ended);
    let due = json!({"a1": row(&json!({"retry": retry_in(-1000)}))});
    world.stored("s2", SessionState::Running, &due);
    let daemon = world.start(&[lines(&[sleep_line(60_000)])], &[]).await;
    daemon.running().await;

    let gate = daemon.gate_lookups();
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "v", &revoke(&world)).await;
    wait_state(&world.store, "s2", SessionState::Killed).await;
    let _listed = daemon.driver.listed.acquire().await.unwrap();
    assert!(!gate.is_closed());
    pass(Duration::from_secs(16)).await;
    let revoked = answer(&mut host).await;
    assert_eq!(revoked.data, Some(json!({"failed_sessions": ["s1"]})));
    assert_eq!(world.state_of("s2"), SessionState::Killed);
    assert_eq!(daemon.destroyed().len(), 1);
}

#[tokio::test]
async fn a_kill_waits_for_docker_only_so_long() {
    let world = World::new();
    world.stored("s1", SessionState::Running, &json!({"a1": row(&json!({}))}));
    let daemon = world.start(&[], &[]).await;
    let gate = daemon.gate_lookups();
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "k", &kill("s1")).await;
    let _listed = daemon.driver.listed.acquire().await.unwrap();
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    pass(Duration::from_secs(16)).await;
    let error = answer(&mut host).await.error.unwrap();
    assert_eq!(error.code, ErrorCode::Sandbox);
    assert!(error.message.contains("within 15 s"), "{error:?}");
    gate.close();
    assert!(daemon.ask(&kill("s1")).await.ok);
}

#[tokio::test]
async fn a_revocation_kills_beside_a_removal_that_hangs() {
    let world = World::new();
    let idle = json!({"a1": row(&json!({}))});
    for sid in ["s1", "s2", "s3"] {
        world.stored(sid, SessionState::Running, &idle);
    }
    let daemon = world.start(&[], &["s1", "s2", "s3"]).await;
    let gate = Arc::new(Semaphore::new(0));
    *daemon.driver.gate.lock().unwrap() = Some(Arc::clone(&gate));
    *daemon.driver.gated.lock().unwrap() = Some("box-s2");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "v", &revoke(&world)).await;
    let deadline = tokio::time::Instant::now() + WAIT;
    while daemon.destroyed() != ["box-s1", "box-s3"] {
        assert!(tokio::time::Instant::now() < deadline, "held up");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for sid in ["s1", "s2", "s3"] {
        assert_eq!(world.state_of(sid), SessionState::Killed, "{sid}");
    }
    gate.close();
    let revoked = answer(&mut host).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
}

#[tokio::test]
async fn a_revocation_sees_a_session_its_task_has_just_reopened() {
    let world = World::new();
    let over = json!({"a1": row(&json!({"status": "completed"}))});
    world.stored("s1", SessionState::Completed, &over);
    let daemon = world.start(&[done("ran")], &[]).await;
    daemon.ctx.adopt_session("s1").await.unwrap();
    let mut park = world.hooks.park(Call::WriteMeta, "s1");
    let mut sender = daemon.client(None).await;
    common_wire::send_req(&mut sender, "s", &send("s1")).await;
    park.reached().await;
    assert_eq!(world.state_of("s1"), SessionState::Completed);

    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "v", &revoke(&world)).await;
    let early = tokio::time::timeout(QUIET, answer(&mut host)).await;
    assert!(early.is_err(), "answered ahead of the task: {early:?}");
    park.release();
    let revoked = answer(&mut host).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    assert_eq!(world.killed_for("s1"), Some(world.revoked()));
    assert_eq!(daemon.execs(), 0);
}

#[tokio::test]
async fn the_reaper_removes_the_container_of_a_killed_session() {
    #[derive(Debug, PartialEq)]
    enum Left {
        /// The removal of a kill failed.
        Kill,
        /// It failed for a session that a task runs.
        Adopted,
        /// The daemon died between a kill and its removal.
        Death,
        /// The removal of an orphan's reaping failed.
        Reap,
    }
    for left in [Left::Kill, Left::Adopted, Left::Death, Left::Reap] {
        let world = World::new();
        let ended = left == Left::Death;
        let status = if ended { json!("killed") } else { Value::Null };
        let state = if ended {
            SessionState::Killed
        } else {
            SessionState::Orphaned
        };
        world.stored("s1", state, &json!({"a1": row(&json!({"status": status}))}));
        let daemon = world.start(&[], &["s1"]).await;
        if left == Left::Adopted {
            daemon.ctx.adopt_session("s1").await.unwrap();
        }
        daemon.driver.refuses.store(true, Ordering::SeqCst);
        if matches!(left, Left::Kill | Left::Adopted) {
            assert!(!daemon.ask(&kill("s1")).await.ok);
        }
        let ttl = (left == Left::Reap).then_some(Duration::from_millis(20));
        let reaper = daemon.reaper(ttl);
        // One removal more than the kill or the reaping asks for.
        let tried = daemon.driver.asked.acquire_many(3);
        tokio::time::timeout(WAIT, tried)
            .await
            .unwrap()
            .unwrap()
            .forget();
        assert_eq!(world.state_of("s1"), SessionState::Killed, "{left:?}");
        assert!(daemon.ctx.registry().binding("s1").is_some(), "{left:?}");
        daemon.driver.refuses.store(false, Ordering::SeqCst);
        let deadline = tokio::time::Instant::now() + WAIT;
        while daemon.ctx.registry().binding("s1").is_some() {
            assert!(tokio::time::Instant::now() < deadline, "{left:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        reaper.stop().await;
        assert_eq!(daemon.destroyed(), ["box-s1"], "{left:?}");
    }
}

#[tokio::test]
async fn the_reaper_does_not_remove_a_container_beside_its_kill() {
    let world = World::new();
    world.stored("s1", SessionState::Running, &json!({"a1": row(&json!({}))}));
    let daemon = world.start(&[], &["s1"]).await;
    let gate = Arc::new(Semaphore::new(0));
    *daemon.driver.gate.lock().unwrap() = Some(Arc::clone(&gate));
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "k", &kill("s1")).await;
    let asked = daemon.driver.asked.acquire().await.unwrap();
    let reaper = daemon.reaper(None);
    tokio::time::sleep(QUIET).await;
    assert_eq!(daemon.driver.asked.available_permits(), 0, "asked twice");
    drop(asked);
    gate.close();
    assert!(answer(&mut host).await.ok);
    reaper.stop().await;
    assert_eq!(daemon.destroyed(), ["box-s1"]);
}

#[tokio::test]
async fn a_task_that_is_forgotten_does_not_write_over_a_kill() {
    let world = World::new();
    let over = json!({"a1": row(&json!({"status": "completed"}))});
    world.stored("s1", SessionState::Completed, &over);
    let daemon = world.start(&[], &[]).await;
    daemon.ctx.adopt_session("s1").await.unwrap();
    let mut park = world.hooks.park(Call::WriteMeta, "s1");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "b", &rebind("s1")).await;
    park.reached().await;
    let manager = daemon.ctx.manager();
    let mut forgetting = Box::pin(manager.forget_session("s1"));
    let forgotten = poll!(&mut forgetting).is_ready();
    let mut killing = Box::pin(manager.kill("s1"));
    if poll!(&mut killing).is_pending() && forgotten {
        // Nothing holds the kill back: let it be stored first.
        wait_state(&world.store, "s1", SessionState::Killed).await;
    }
    park.release();
    if !forgotten {
        forgetting.await;
    }
    killing.await.unwrap();
    answer(&mut host).await;
    assert!(!manager.has_session("s1"));
    assert_eq!(world.state_of("s1"), SessionState::Killed);
}

#[tokio::test]
async fn a_kill_that_breaks_the_log_stays_a_kill() {
    let world = World::new();
    let waits = json!({"a1": row(&json!({"retry": retry_in(3_600_000)}))});
    world.stored("s1", SessionState::Running, &waits);
    world.edit("s1", |meta| meta.owner = None);
    let daemon = world.start(&[], &[]).await;
    assert_eq!(daemon.adopted, ["s1"]);
    world.hooks.unlogged.store(true, Ordering::SeqCst);
    assert!(daemon.ask(&kill("s1")).await.ok);
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    assert_eq!(world.killed_for("s1"), None);
    drop(daemon);
    world.hooks.unlogged.store(false, Ordering::SeqCst);
    let _daemon = world.start(&[], &[]).await;
    assert_eq!(world.killed_for("s1").as_deref(), Some("killed by caller"));
}

#[tokio::test]
async fn a_hold_counts_only_the_entries_an_adoption_keeps() {
    let world = World::new();
    // The binding entry goes with its engine, which this daemon lacks.
    let queue = json!([
        {"text": "", "binding": {"engine": "gone", "model": "m"}},
        {"text": "more"},
    ]);
    let agents = json!({"a1": row(&json!({"queue": queue, "held": 2}))});
    world.stored("s1", SessionState::WaitingInput, &agents);
    let daemon = world.start(&[done("ran")], &[]).await;
    assert!(daemon.ask(&send("s1")).await.ok);
    wait_state(&world.store, "s1", SessionState::Completed).await;
    assert_eq!(daemon.execs(), 1);
    let left = world.store.read_meta("s1").unwrap().agents["a1"]
        .queue
        .len();
    assert_eq!(left, 0);
}

#[tokio::test]
async fn a_create_passes_over_the_ids_of_stored_sessions() {
    let world = World::new();
    world.stored("s1", SessionState::Running, &json!({"a1": row(&json!({}))}));
    let daemon = world.start(&[done("ran")], &[]).await;
    // Asked for a stored id, the store would refuse it, and requests for
    // that session would find it under creation until then.
    let asked = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&asked);
    world
        .hooks
        .at(Call::Mint, "s1", move || seen.store(true, Ordering::SeqCst));
    let created = daemon.ask(&create()).await;
    assert_eq!(created.data.unwrap()["session"], "s2");
    assert!(!asked.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_create_keeps_its_place_when_its_caller_leaves() {
    let mut world = World::new();
    world.max_sessions = Some(1);
    let daemon = world.start(&[], &[]).await;
    let mut park = world.hooks.park(Call::Mint, "s1");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "c", &create()).await;
    park.reached().await;
    drop(host);
    tokio::time::sleep(QUIET).await;
    let refused = daemon.ask(&create()).await.error.unwrap();
    assert_eq!(refused.reason.as_deref(), Some("at_capacity"));
    park.release();
    // Without its caller the create fails, and its place is free.
    wait_failed(&world, "s1").await;
    let created = daemon.ask(&create()).await;
    assert!(created.ok, "{created:?}");
}

async fn wait_failed(world: &World, sid: &str) {
    let deadline = tokio::time::Instant::now() + WAIT;
    while !matches!(world.store.read_meta(sid), Ok(m) if m.state == SessionState::Failed) {
        assert!(tokio::time::Instant::now() < deadline, "{sid} did not fail");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_fork_keeps_its_place_when_its_caller_leaves() {
    let mut world = World::new();
    world.max_sessions = Some(1);
    let daemon = world.start(&[done("ready")], &[]).await;
    assert!(daemon.ask(&create()).await.ok);
    wait_state(&world.store, "s1", SessionState::Completed).await;
    let mut park = world.hooks.park(Call::Mint, "s2");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "f", &fork("s1")).await;
    park.reached().await;
    drop(host);
    tokio::time::sleep(QUIET).await;
    let refused = daemon.ask(&create()).await.error.unwrap();
    assert_eq!(refused.reason.as_deref(), Some("at_capacity"));
    park.release();
    // The fork goes on to its end.
    let deadline = tokio::time::Instant::now() + WAIT;
    while !matches!(world.store.read_meta("s2"), Ok(m) if m.state == SessionState::WaitingInput) {
        assert!(tokio::time::Instant::now() < deadline, "no fork");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_failed_session_with_a_live_child_counts_against_the_ceiling() {
    let later = retry_in(3_600_000);
    let live = failed_over(&json!({"retry": later}));
    let ended = failed_over(&json!({"status": "completed"}));
    // The log of the third broke, which ends no agent and stops every turn.
    let mut broken = failed_over(&json!({}));
    broken["a1"] = row(&json!({"queue": [{"text": "more"}]}));
    for (agents, live) in [(live, true), (ended, false), (broken, false)] {
        let mut world = World::new();
        world.max_sessions = Some(1);
        world.stored("s1", SessionState::Failed, &agents);
        let daemon = world.start(&[], &[]).await;
        let created = daemon.ask(&create()).await;
        assert_eq!(created.ok, !live, "{agents}: {created:?}");
        let reason = created.error.and_then(|error| error.reason);
        assert_eq!(reason.as_deref(), live.then_some("at_capacity"));
    }
}

#[tokio::test]
async fn the_container_of_a_failed_session_with_a_live_child_can_be_reaped() {
    let world = World::new();
    // The child's turn was running when the daemon died.
    let agents = failed_over(&json!({}));
    world.stored("s1", SessionState::Failed, &agents);
    let over = failed_over(&json!({"status": "completed"}));
    world.stored("s2", SessionState::Failed, &over);
    let daemon = world.start(&[], &["s1", "s2"]).await;
    assert_eq!(daemon.orphans, ["s1"]);
    drop(daemon);

    // A daemon that adopts no orphan.
    world.edit("s1", |meta| meta.state = SessionState::Orphaned);
    let daemon = world.start(&[], &[]).await;
    daemon.ctx.manager().forget_session("s1").await;
    let registry = daemon.ctx.registry();
    registry.bind("s1", SandboxId::new("box-s1"));
    let reaper = daemon.reaper(Some(Duration::from_millis(50)));
    wait_state(&world.store, "s1", SessionState::Killed).await;
    reaper.stop().await;
    assert_eq!(daemon.destroyed(), ["box-s1"]);
    assert_eq!(daemon.execs(), 0);
}

#[tokio::test]
async fn deleting_a_failed_session_ends_its_running_child() {
    let world = World::new();
    let fails = lines(&[&*sleep_line(500), r#"{"exit":"failed"}"#]);
    let daemon = world.start(&[fails, sleep_line(60_000)], &[]).await;
    let policies = Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    };
    let spec = SessionCreate {
        policies: Some(policies),
        ..spec()
    };
    let sid = create_owned(&daemon.ctx, spec, None).await.unwrap();
    daemon.running().await;
    let child = SpawnSpec {
        engine: Some(ENGINE.to_owned()),
        ..spawn_spec("child work")
    };
    let manager = daemon.ctx.manager();
    manager.spawn_agent(&sid, "a1", child).await.unwrap();
    daemon.started(2).await;
    // The root's failure is the session's, and leaves the child as it is.
    wait_state(&world.store, &sid, SessionState::Failed).await;
    let deleted = daemon.ask(&delete(&sid)).await;
    assert!(deleted.ok, "{deleted:?}");
    tokio::time::sleep(QUIET).await;
    assert_eq!(daemon.execs(), 2);
    assert_eq!(daemon.destroyed().len(), 1);
    assert!(daemon.ctx.registry().bindings().is_empty());
    assert!(!world.state().join("sessions").join(&sid).exists());
}

/// A session whose root completed, with a turn of its child that a steer
/// started: the child was sent to, interrupted, and then steered. `scripts`
/// play from the steered turn on. Returns the last seq ahead of the steer.
async fn steered(world: &World, scripts: &[String], breaks: bool) -> (Daemon, u64) {
    let mut agents = failed_over(&json!({"status": "completed"}));
    agents["a1"]["status"] = json!("completed");
    world.stored("s1", SessionState::Completed, &agents);
    let mut all = vec![sleep_line(60_000)];
    all.extend_from_slice(scripts);
    let daemon = world.start(&all, &[]).await;
    let mut sent = send("s1");
    if let Request::SessionSend(send) = &mut sent {
        send.agent = Some("a2".to_owned());
    }
    assert!(daemon.ask(&sent).await.ok);
    daemon.running().await;
    assert!(daemon.ask(&interrupt("s1", "a2")).await.ok);
    wait_state(&world.store, "s1", SessionState::Completed).await;
    // The answer comes behind the write of that state.
    daemon.ctx.manager().session_state("s1").await.unwrap();
    assert_eq!(world.state_of("s1"), SessionState::Completed);
    let before = world.store.last_seq("s1").unwrap();
    daemon.driver.starts_nothing.store(breaks, Ordering::SeqCst);
    let answer = daemon.ask(&steer("s1", "a2")).await;
    assert!(answer.ok, "{answer:?}");
    if !breaks {
        daemon.started(2).await;
    }
    (daemon, before)
}

/// The state changes, turn starts and results on the log past `seq`.
fn steps_after(world: &World, seq: u64) -> Vec<String> {
    let events = decode(&world.store.events_after("s1", seq).unwrap());
    let steps = events.into_iter().filter_map(|event| match event {
        Event::SessionState(change) => Some(format!("{:?}", change.state)),
        Event::TurnStarted(turn) => Some(format!("turn of {}", turn.agent_id)),
        Event::SessionResult(result) => Some(format!("result {}", result.text)),
        _ => None,
    });
    steps.collect()
}

#[tokio::test]
async fn a_revocation_ends_a_turn_that_a_steer_started() {
    let world = World::new();
    let (daemon, _) = steered(&world, &[sleep_line(60_000)], false).await;
    let revoked = daemon.ask(&revoke(&world)).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    assert_eq!(world.killed_for("s1"), Some(world.revoked()));
    assert_eq!(daemon.destroyed().len(), 1);
}

#[tokio::test]
async fn a_revocation_ends_a_steered_turn_of_a_session_whose_log_broke() {
    let world = World::new();
    let due = json!({"a1": row(&json!({"retry": retry_in(-1000)}))});
    world.stored("s1", SessionState::Running, &due);
    let daemon = world.start(&[sleep_line(60_000)], &[]).await;
    daemon.running().await;
    world.hooks.unlogged.store(true, Ordering::SeqCst);
    assert!(!daemon.ask(&send("s1")).await.ok);
    assert_eq!(world.state_of("s1"), SessionState::Failed);
    drop(daemon);
    world.hooks.unlogged.store(false, Ordering::SeqCst);

    let daemon = world.start(&[sleep_line(60_000)], &[]).await;
    assert!(daemon.adopted.is_empty());
    assert!(daemon.ask(&steer("s1", "a1")).await.ok);
    daemon.running().await;
    let revoked = daemon.ask(&revoke(&world)).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    assert_eq!(world.killed_for("s1"), Some(world.revoked()));
    assert_eq!(daemon.destroyed().len(), 1);
}

#[tokio::test]
async fn a_steered_turn_keeps_its_session_and_its_place() {
    let mut world = World::new();
    world.max_sessions = Some(1);
    let (daemon, _) = steered(&world, &[sleep_line(60_000)], false).await;
    let created = daemon.ask(&create()).await.error.unwrap();
    assert_eq!(created.reason.as_deref(), Some("at_capacity"));
    let deleted = daemon.ask(&delete("s1")).await.error.unwrap();
    assert_eq!(deleted.code, ErrorCode::Conflict);
    assert!(deleted.message.contains("not finished"), "{deleted:?}");
    assert_eq!(world.state_of("s1"), SessionState::Running);
}

#[tokio::test]
async fn a_steered_turn_shows_a_running_session_until_it_ends() {
    // The child's answer wakes the root, whose result supersedes the last.
    let world = World::new();
    let scripts = [done("child"), done("root again")];
    let (_daemon, before) = steered(&world, &scripts, false).await;
    wait_steps(&world, before, "Completed").await;
    assert_eq!(
        steps_after(&world, before),
        [
            "Running",
            "turn of a2",
            "turn of a1",
            "result root again",
            "Completed"
        ]
    );

    let world = World::new();
    let (daemon, before) = steered(&world, &[sleep_line(60_000)], false).await;
    assert!(daemon.ask(&interrupt("s1", "a2")).await.ok);
    wait_steps(&world, before, "Completed").await;
    let steps = steps_after(&world, before);
    assert_eq!(steps, ["Running", "turn of a2", "Completed"]);

    // No process starts: the child fails, and so does the root it wakes.
    let world = World::new();
    let scripts = vec![done("never"); 8];
    let (daemon, before) = steered(&world, &scripts, true).await;
    wait_steps(&world, before, "Failed").await;
    let steps = steps_after(&world, before);
    assert_eq!(steps[..2], ["Running", "turn of a2"], "{steps:?}");
    let states = steps.iter().filter(|step| !step.starts_with("turn"));
    assert_eq!(states.collect::<Vec<_>>(), ["Running", "Failed"]);
    // The answer comes behind the write of that state.
    daemon.ctx.manager().session_state("s1").await.unwrap();
    assert!(world.store.read_meta("s1").unwrap().is_over());
    assert_eq!(daemon.execs(), 1);
}

/// Waits until the last step past `seq` is `last`.
async fn wait_steps(world: &World, seq: u64, last: &str) {
    let deadline = tokio::time::Instant::now() + WAIT;
    while steps_after(world, seq).last().map(String::as_str) != Some(last) {
        let steps = steps_after(world, seq);
        assert!(tokio::time::Instant::now() < deadline, "{steps:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_retry_in_a_failed_session_runs_as_a_running_one() {
    let world = World::new();
    let agents = failed_over(&json!({"retry": retry_in(-1000)}));
    world.stored("s1", SessionState::Failed, &agents);
    let daemon = world.start(&[sleep_line(60_000)], &[]).await;
    daemon.running().await;
    assert_eq!(world.state_of("s1"), SessionState::Running);
    assert!(!daemon.ask(&delete("s1")).await.ok);
    assert!(daemon.ask(&interrupt("s1", "a2")).await.ok);
    wait_state(&world.store, "s1", SessionState::Failed).await;
}

#[tokio::test]
async fn a_log_that_breaks_at_the_start_of_a_turn_starts_none() {
    let world = World::new();
    let agents = failed_over(&json!({"retry": retry_in(3_600_000)}));
    world.stored("s1", SessionState::Failed, &agents);
    let daemon = world.start(&[done("never")], &[]).await;
    assert_eq!(daemon.adopted, ["s1"]);
    world.hooks.unlogged.store(true, Ordering::SeqCst);
    pass(Duration::from_hours(2)).await;
    let manager = daemon.ctx.manager();
    let deadline = tokio::time::Instant::now() + WAIT;
    while manager.session_broken("s1").await.unwrap().is_none() {
        assert!(tokio::time::Instant::now() < deadline, "not broken");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The answer comes once the task is through with the retry.
    assert!(manager.session_idle("s1").await.unwrap());
    let state = manager.session_state("s1").await.unwrap();
    assert_eq!(state, SessionState::Failed);
    assert_eq!(daemon.execs(), 0);
}

#[tokio::test]
async fn a_late_answer_that_starts_a_turn_runs_in_a_running_session() {
    let world = World::new();
    let scripts = vec![sleep_line(60_000); 2];
    let (daemon, _) = steered(&world, &scripts, false).await;
    let manager = daemon.ctx.manager();
    // The wait outlives the interrupted turn of the child.
    let question = PendingKind::Question;
    let asked = manager.register_pending("s1", "a2", question, "q1");
    asked.await.unwrap();
    manager.detach_pending("s1", "q1").await.unwrap();
    assert!(daemon.ask(&interrupt("s1", "a2")).await.ok);
    manager.resolve_pending("s1", "q1", "blue").await.unwrap();
    daemon.started(3).await;
    assert_eq!(world.state_of("s1"), SessionState::Running);
}

/// What reaches a session while its create or fork is under way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    Kill,
    KillThenDelete,
    Revoke,
}

impl Ending {
    async fn reach(self, world: &World, daemon: &Daemon, sid: &str) {
        match self {
            Self::Kill | Self::KillThenDelete => {
                let killed = daemon.ask(&kill(sid)).await;
                assert!(killed.ok, "{killed:?}");
                assert_eq!(world.state_of(sid), SessionState::Killed);
                if self == Self::KillThenDelete {
                    let deleted = daemon.ask(&delete(sid)).await;
                    assert!(deleted.ok, "{deleted:?}");
                }
            }
            Self::Revoke => {
                let revoked = daemon.ask(&revoke(world)).await;
                assert_eq!((revoked.ok, revoked.data), (true, None));
                assert_eq!(world.state_of(sid), SessionState::Killed);
            }
        }
    }

    /// Asserts what is left of the session once its create or fork is over.
    fn assert_left(self, world: &World, daemon: &Daemon, sid: &str) {
        assert_eq!(daemon.execs(), 0, "{self:?}");
        assert!(!daemon.ctx.manager().has_session(sid), "{self:?}");
        assert!(daemon.ctx.registry().binding(sid).is_none(), "{self:?}");
        let dir = world.state().join("sessions").join(sid);
        if self == Self::KillThenDelete {
            assert!(!dir.exists(), "{self:?}");
            return;
        }
        assert_eq!(world.state_of(sid), SessionState::Killed, "{self:?}");
        let reason = match self {
            Self::Kill => "killed by caller".to_owned(),
            Self::KillThenDelete | Self::Revoke => world.revoked(),
        };
        assert_eq!(world.killed_for(sid), Some(reason), "{self:?}");
    }
}

#[tokio::test]
async fn a_session_ended_while_its_binary_downloads_never_starts() {
    for ending in [Ending::Kill, Ending::KillThenDelete, Ending::Revoke] {
        for fails in [false, true] {
            let world = World::new();
            let daemon = world.start(&[done("ran")], &[]).await;
            let gate = daemon.gate_downloads(fails);
            // A create of the key itself would end with its connection.
            let ctx = daemon.ctx.clone();
            let owner = Some(world.key.key.id.clone());
            let creating = tokio::spawn(async move { create_owned(&ctx, spec(), owner).await });
            let sid = under_way(&world, &[]).await;
            ending.reach(&world, &daemon, &sid).await;
            gate.close();
            let created = tokio::time::timeout(WAIT, creating).await.unwrap().unwrap();
            assert_ended(created, &sid);
            tokio::time::sleep(QUIET).await;
            ending.assert_left(&world, &daemon, &sid);
        }
    }
}

/// Creates a session a key owns, without a connection of that key.
async fn create_owned(
    ctx: &Ctx,
    spec: SessionCreate,
    owner: Option<String>,
) -> Result<String, CtxError> {
    let manager = ctx.manager();
    Ok(manager.create_session_owned(spec, owner).await?)
}

fn assert_ended<T: std::fmt::Debug>(result: Result<T, CtxError>, sid: &str) {
    match result {
        Err(CtxError::Session(SessionError::Killed { sid: killed })) => assert_eq!(killed, sid),
        other => panic!("not ended: {other:?}"),
    }
}

/// A create or a fork that was let in before its key was revoked, and
/// stores its session after the revocation listed the sessions.
#[tokio::test]
async fn a_session_stored_after_its_key_was_revoked_never_starts() {
    let world = World::new();
    let daemon = world.start(&[done("ready"), done("ran")], &[]).await;
    let owner = Some(world.key.key.id.clone());
    let parent = create_owned(&daemon.ctx, spec(), None).await.unwrap();
    wait_state(&world.store, &parent, SessionState::Completed).await;
    assert!(daemon.ask(&revoke(&world)).await.ok);

    let created = create_owned(&daemon.ctx, spec(), owner.clone()).await;
    let parent_meta = world.store.read_meta(&parent).unwrap();
    let parent_frames = world.store.events_after(&parent, 0).unwrap();
    let anchor = ctx::fork::resolve(&parent_meta, &parent_frames, None).unwrap();
    let seed = ForkSeed {
        parent: parent.clone(),
        profiles: parent_meta.config.profiles.clone(),
        parent_meta,
        parent_frames,
        anchor,
        requested_seq: None,
        engine: ENGINE.to_owned(),
        model: "fake-1".to_owned(),
        effort: None,
        mechanism: ForkMechanism::Carry,
        workspace: ForkWorkspace::Fresh,
        owner,
    };
    let forked = daemon.ctx.manager().fork_session(seed).await;
    tokio::time::sleep(QUIET).await;
    assert_eq!(daemon.execs(), 1);
    for ended in [created, forked.map(|(sid, _)| sid).map_err(CtxError::from)] {
        let Err(CtxError::Session(SessionError::Killed { sid })) = ended else {
            panic!("not ended: {ended:?}");
        };
        assert_eq!(world.state_of(&sid), SessionState::Killed);
        assert_eq!(world.killed_for(&sid), Some(world.revoked()));
        assert!(!daemon.ctx.manager().has_session(&sid));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_create_whose_caller_reads_no_answers_ends_with_the_revoked_key() {
    let world = World::new();
    let daemon = world.start(&[done("ran")], &[]).await;
    let gate = daemon.gate_downloads(false);
    let mut tenant = daemon.client(Some(&world.key.token)).await;
    common_wire::send_req(&mut tenant, "c", &create()).await;
    let sid = under_way(&world, &[]).await;
    // Answers nobody reads fill the socket, and the connection waits in a
    // write that its revocation does not end.
    let list = Request::SessionList(SessionList { filter: None });
    let mut full = false;
    for _ in 0..50_000 {
        let sent = common_wire::send_req(&mut tenant, "l", &list);
        full = tokio::time::timeout(Duration::from_millis(500), sent)
            .await
            .is_err();
        if full {
            break;
        }
    }
    assert!(full, "the connection still takes requests");
    assert!(daemon.ask(&revoke(&world)).await.ok);
    assert_eq!(world.state_of(&sid), SessionState::Killed);
    gate.close();
    tokio::time::sleep(QUIET).await;
    Ending::Revoke.assert_left(&world, &daemon, &sid);
}

#[tokio::test]
async fn a_session_ended_while_it_is_forked_never_starts() {
    for ending in [Ending::Kill, Ending::KillThenDelete, Ending::Revoke] {
        let world = World::new();
        let daemon = world.start(&[done("ready"), done("ran")], &[]).await;
        let mut host = daemon.client(None).await;
        let created = request(&mut host, &create()).await;
        let parent = created.data.unwrap()["session"]
            .as_str()
            .unwrap()
            .to_owned();
        wait_state(&world.store, &parent, SessionState::Completed).await;
        let parent_box = daemon.ctx.registry().binding(&parent);

        let mut park = world.hooks.park(Call::Minted, "");
        let mut tenant = daemon.client(Some(&world.key.token)).await;
        common_wire::send_req(&mut tenant, "f", &fork(&parent)).await;
        park.reached().await;
        let sid = under_way(&world, &[&parent]).await;
        ending.reach(&world, &daemon, &sid).await;
        park.release();
        // A revocation closes the connection that would take the answer.
        if ending != Ending::Revoke {
            assert_killed(&answer(&mut tenant).await, &sid);
        }
        tokio::time::sleep(QUIET).await;
        assert_eq!(daemon.execs(), 1, "{ending:?}");
        assert!(!daemon.ctx.manager().has_session(&sid), "{ending:?}");
        assert_eq!(daemon.ctx.registry().binding(&parent), parent_box);
        if ending == Ending::KillThenDelete {
            assert!(!world.state().join("sessions").join(&sid).exists());
        } else {
            assert_eq!(world.state_of(&sid), SessionState::Killed, "{ending:?}");
            assert_log_ends_killed(&world, &sid);
        }
        assert_eq!(world.state_of(&parent), SessionState::Completed);
    }
}

/// Asserts that the last state on the log is `killed`, and that no agent
/// starts behind it.
fn assert_log_ends_killed(world: &World, sid: &str) {
    let events = decode(&world.store.events_after(sid, 0).unwrap());
    let state = events
        .iter()
        .rposition(|e| matches!(e, Event::SessionState(_)));
    let (before, after) = events.split_at(state.unwrap());
    let killed = |e: &Event| matches!(e, Event::SessionState(s) if s.state == SessionState::Killed);
    assert!(killed(&after[0]), "{events:?}");
    assert!(!before.iter().any(killed), "{events:?}");
    let starts = |e: &Event| matches!(e, Event::AgentStarted(_));
    assert!(!after.iter().any(starts), "{events:?}");
}

#[tokio::test]
async fn a_kill_that_meets_a_fork_being_stored_waits_for_it() {
    let world = World::new();
    let daemon = world.start(&[done("ready")], &[]).await;
    assert!(daemon.ask(&create()).await.ok);
    wait_state(&world.store, "s1", SessionState::Completed).await;
    let mut park = world.hooks.park(Call::Lineage, "s2");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "f", &fork("s1")).await;
    park.reached().await;
    let session = daemon.ctx.session("s2").await.unwrap();
    let mut killing = Box::pin(session.kill());
    assert!(poll!(&mut killing).is_pending());
    let early = tokio::time::timeout(QUIET, &mut killing).await;
    assert!(early.is_err(), "the kill did not wait: {early:?}");
    park.release();
    killing.await.unwrap();
    // The fork was whole for a moment, or is reported as killed.
    answer(&mut host).await;
    assert_eq!(world.state_of("s2"), SessionState::Killed);
    assert_log_ends_killed(&world, "s2");
}

#[tokio::test]
async fn a_create_killed_before_its_sockets_are_bound_answers_killed() {
    let world = World::new();
    let daemon = world.start(&[lines(&[sleep_line(60_000)])], &[]).await;
    let mut park = world.hooks.park(Call::RunDir, "");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "c", &create()).await;
    park.reached().await;
    let sessions = world.store.list_sessions().unwrap().sessions;
    let sid = sessions[0].0.clone();
    assert!(daemon.ask(&kill(&sid)).await.ok);
    park.release();
    assert_killed(&answer(&mut host).await, &sid);
    assert_eq!(world.state_of(&sid), SessionState::Killed);
    let open = world.open_sockets(&sid).await;
    assert!(open.is_empty(), "{open:?}");
    assert!(daemon.ctx.registry().binding(&sid).is_none());
}

#[tokio::test]
async fn a_session_under_way_cannot_be_deleted_or_picked_up() {
    let world = World::new();
    let daemon = world.start(&[done("ran")], &[]).await;
    let gate = daemon.gate_downloads(false);
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "c", &create()).await;
    let sid = under_way(&world, &[]).await;
    for req in [delete(&sid), send(&sid)] {
        assert!(!daemon.ask(&req).await.ok, "{req:?}");
    }
    gate.close();
    let created = answer(&mut host).await;
    assert!(created.ok, "{created:?}");
    wait_state(&world.store, &sid, SessionState::Completed).await;
    assert_eq!(daemon.execs(), 1);
}

/// Runs `request` until `there`, then drops it, as a connection that closes
/// drops the requests it has under way.
async fn leave<T: Send + 'static>(
    request: impl Future<Output = T> + Send + 'static,
    there: impl Future<Output = ()>,
) {
    let running = tokio::spawn(request);
    there.await;
    running.abort();
    assert!(running.await.is_err_and(|e| e.is_cancelled()));
}

#[tokio::test]
async fn a_create_whose_caller_leaves_during_the_download_fails_its_session() {
    let world = World::new();
    let daemon = world.start(&[], &[]).await;
    let _gate = daemon.gate_downloads(false);
    let ctx = daemon.ctx.clone();
    let creating = async move { ctx.create_session(spec()).await.map(|_| ()) };
    leave(creating, async {
        under_way(&world, &[]).await;
    })
    .await;
    let events = wait_state(&world.store, "s1", SessionState::Failed).await;
    let Some(Event::SessionState(end)) = events.last() else {
        panic!("the log ends on another event: {events:?}");
    };
    let expected = "the caller of session s1 left before it started";
    assert_eq!(end.reason.as_deref(), Some(expected));
    let deleted = daemon.ask(&delete("s1")).await;
    assert!(deleted.ok, "{deleted:?}");
    assert_eq!(daemon.execs(), 0);
}

#[tokio::test]
async fn a_create_whose_caller_leaves_once_it_started_is_whole() {
    let world = World::new();
    let daemon = world.start(&[done("ran")], &[]).await;
    let mut park = world.hooks.park(Call::RunDir, "s1");
    let ctx = daemon.ctx.clone();
    let creating = async move { ctx.create_session(spec()).await.map(|_| ()) };
    leave(creating, park.reached()).await;
    park.release();
    wait_state(&world.store, "s1", SessionState::Completed).await;
    wait_sockets(&world, "s1").await;
}

/// Waits until both sockets of a session are bound.
async fn wait_sockets(world: &World, sid: &str) {
    let deadline = tokio::time::Instant::now() + WAIT;
    while world.open_sockets(sid).await.len() < 2 {
        assert!(tokio::time::Instant::now() < deadline, "sockets missing");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_fork_whose_caller_leaves_is_whole() {
    for at in [Call::Minted, Call::Lineage, Call::RunDir] {
        let world = World::new();
        let daemon = world.start(&[done("ready"), done("ran")], &[]).await;
        assert!(daemon.ask(&create()).await.ok);
        wait_state(&world.store, "s1", SessionState::Completed).await;
        wait_sockets(&world, "s1").await;

        let mut park = world.hooks.park(at, "s2");
        let ctx = daemon.ctx.clone();
        let Request::SessionFork(spec) = fork("s1") else {
            panic!("not a fork");
        };
        let forking = async move { ctx.fork_session(spec).await.map(|_| ()) };
        leave(forking, park.reached()).await;
        park.release();

        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            let meta = world.store.read_meta("s2").unwrap();
            let found = (meta.state, meta.agents.len());
            if found == (SessionState::WaitingInput, 1) {
                break;
            }
            let left = tokio::time::Instant::now() < deadline;
            assert!(left, "{at:?}: {found:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        wait_sockets(&world, "s2").await;
        let parent = world.store.events_after("s1", 0).unwrap();
        assert!(parent.iter().any(|f| f.r#type == "session.forked"));
        let sent = daemon.ask(&send("s2")).await;
        assert!(sent.ok, "{at:?}: {sent:?}");
        wait_state(&world.store, "s2", SessionState::Completed).await;
        assert_eq!(daemon.execs(), 2, "{at:?}");
    }
}

#[tokio::test]
async fn a_completed_session_counts_only_with_work_left() {
    let queued = |held: usize| json!({"queue": [{"text": "more"}], "held": held});
    for (child, over) in [
        (json!({}), true),
        (queued(1), true),
        (queued(0), false),
        (json!({"retry": retry_in(3_600_000)}), false),
    ] {
        let mut world = World::new();
        world.max_sessions = Some(1);
        let mut agents = failed_over(&child);
        agents["a1"]["status"] = json!("completed");
        world.stored("s1", SessionState::Completed, &agents);
        let daemon = world.start(&[done("ran")], &["s1"]).await;
        assert_eq!(daemon.orphans.is_empty(), over, "{child}");
        let created = daemon.ask(&create()).await;
        assert_eq!(created.ok, over, "{child}: {created:?}");
        assert_eq!(daemon.ask(&delete("s1")).await.ok, over, "{child}");
    }
}

#[tokio::test]
async fn a_revocation_does_not_name_a_session_deleted_meanwhile() {
    let world = World::new();
    world.stored("s1", SessionState::Failed, &failed_over(&json!({})));
    let daemon = world.start(&[], &[]).await;
    let mut park = world.hooks.park(Call::Read, "s1");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "v", &revoke(&world)).await;
    park.reached().await;
    assert!(daemon.ask(&delete("s1")).await.ok);
    park.release();
    let revoked = answer(&mut host).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
}

#[tokio::test]
async fn a_revocation_finds_the_container_an_earlier_one_could_not() {
    let world = World::new();
    let idle = json!({"a1": row(&json!({}))});
    world.stored("s1", SessionState::Running, &idle);
    let daemon = world.start(&[], &[]).await;
    let digest = daemon.ctx.registry().scope().digest.clone();
    daemon
        .driver
        .fake
        .listing
        .lock()
        .unwrap()
        .push(SandboxInfo {
            id: SandboxId::new("box-s1"),
            session: Some("s1".to_owned()),
            state_dir: Some(digest),
            mounts: Vec::new(),
            running: true,
        });
    daemon.driver.unlisted.store(true, Ordering::SeqCst);
    for _ in 0..2 {
        let revoked = daemon.ask(&revoke(&world)).await;
        assert_eq!(revoked.data, Some(json!({"failed_sessions": ["s1"]})));
        assert_eq!(world.state_of("s1"), SessionState::Killed);
    }
    daemon.driver.unlisted.store(false, Ordering::SeqCst);
    let revoked = daemon.ask(&revoke(&world)).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
    assert_eq!(daemon.destroyed(), ["box-s1"]);
}

#[tokio::test]
async fn a_kill_behind_a_deletion_finds_no_session() {
    let world = World::new();
    let over = json!({"a1": row(&json!({"status": "completed"}))});
    world.stored("s1", SessionState::Completed, &over);
    let daemon = world.start(&[], &[]).await;
    daemon.ctx.adopt_session("s1").await.unwrap();
    // The session's task stays in this request while the two arrive.
    let mut park = world.hooks.park(Call::WriteMeta, "s1");
    let mut host = daemon.client(None).await;
    common_wire::send_req(&mut host, "b", &rebind("s1")).await;
    park.reached().await;
    let session = daemon.ctx.session("s1").await.unwrap();
    let mut deleting = Box::pin(daemon.ctx.delete_session("s1"));
    assert!(poll!(&mut deleting).is_pending());
    let mut killing = Box::pin(session.kill());
    assert!(poll!(&mut killing).is_pending());
    park.release();
    let (deleted, killed) = tokio::join!(deleting, killing);
    deleted.unwrap();
    match killed {
        Err(CtxError::Session(e)) => assert_eq!(e.wire_code(), ErrorCode::NotFound, "{e}"),
        other => panic!("not found expected: {other:?}"),
    }
}

/// The daemon dies after each number of writes a kill makes in turn.
#[tokio::test]
async fn a_kill_cut_by_a_daemon_death_is_whole_after_the_next_start() {
    const REASON: &str = "killed by the test";
    for live in [true, false] {
        for writes in 0.. {
            let at = format!("live: {live}, writes: {writes}");
            let world = World::new();
            let mut agents = failed_over(&json!({}));
            agents["a1"] = row(&json!({
                "queue": [{"text": "more"}],
                "retry": retry_in(3_600_000),
            }));
            world.stored("s1", SessionState::Running, &agents);
            world.edit("s1", |meta| meta.owner = None);
            let daemon = world.start(&[], &["s1"]).await;
            assert_eq!(daemon.adopted, ["s1"]);
            if !live {
                daemon.ctx.manager().forget_session("s1").await;
            }
            world.hooks.die_after(Some(writes));
            let killed = daemon.ctx.manager().kill_with_reason("s1", REASON).await;
            let whole = !world.hooks.died();
            assert!(killed.is_ok() || !whole, "{at}: {killed:?}");
            drop(daemon);
            world.hooks.die_after(None);
            if writes == 0 {
                // Nothing of the kill was stored.
                assert!(killed.is_err(), "{at}");
                assert_ne!(world.state_of("s1"), SessionState::Killed, "{at}");
                assert_eq!(world.killed_for("s1"), None, "{at}");
                continue;
            }
            assert_eq!(world.state_of("s1"), SessionState::Killed, "{at}");

            let daemon = world.start(&[], &["s1"]).await;
            assert!(daemon.adopted.is_empty(), "{at}");
            assert_eq!(daemon.execs(), 0, "{at}");
            let boxes: &[&str] = if whole { &[] } else { &["box-s1"] };
            assert_eq!(daemon.destroyed(), boxes, "{at}");
            let events = decode(&world.store.events_after("s1", 0).unwrap());
            let mut ended = Vec::new();
            let mut kills = 0;
            for event in &events {
                match event {
                    Event::AgentFinished(end) => {
                        assert_eq!(end.status, AgentStatus::Killed, "{at}");
                        ended.push(&*end.agent_id);
                    }
                    Event::SessionState(change) if change.state == SessionState::Killed => {
                        kills += 1;
                    }
                    _ => {}
                }
            }
            ended.sort_unstable();
            assert_eq!((ended, kills), (vec!["a1", "a2"], 1), "{at}");
            assert_eq!(world.killed_for("s1").as_deref(), Some(REASON), "{at}");
            for (id, agent) in world.store.read_meta("s1").unwrap().agents {
                assert_eq!(agent.status, Some(AgentStatus::Killed), "{at} {id}");
                assert!(agent.retry.is_none() && agent.queue.is_empty(), "{at} {id}");
            }
            if whole {
                break;
            }
        }
    }
}

#[tokio::test]
async fn a_kill_wins_over_an_adoption_that_read_the_session_before_it() {
    let world = World::new();
    let idle = json!({"a1": row(&json!({}))});
    world.stored("s1", SessionState::WaitingInput, &idle);
    let daemon = world.start(&[done("ran")], &[]).await;
    let mut park = world.hooks.park(Call::RawTurnCount, "s1");
    let mut sender = daemon.client(None).await;
    common_wire::send_req(&mut sender, "s", &send("s1")).await;
    park.reached().await;
    let session = daemon.ctx.session("s1").await.unwrap();
    let mut killing = Box::pin(session.kill());
    assert!(poll!(&mut killing).is_pending(), "the adoption holds it");
    park.release();
    killing.await.unwrap();
    let _ = answer(&mut sender).await;
    tokio::time::sleep(QUIET).await;
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    // The adoption may have come first, and its send with it.
    let bound = daemon.ctx.registry().binding("s1");
    assert!(bound.is_none(), "{bound:?}");
}

#[tokio::test]
async fn a_send_during_a_deletion_does_not_bring_the_session_back() {
    let world = World::new();
    let over = json!({"a1": row(&json!({"status": "completed"}))});
    world.stored("s1", SessionState::Completed, &over);
    let daemon = world.start(&[done("ran")], &["s1"]).await;
    let gate = Arc::new(Semaphore::new(0));
    *daemon.driver.gate.lock().unwrap() = Some(Arc::clone(&gate));
    let mut remover = daemon.client(None).await;
    common_wire::send_req(&mut remover, "d", &delete("s1")).await;
    let _asked = daemon.driver.asked.acquire().await.unwrap();
    let mut sender = daemon.client(None).await;
    common_wire::send_req(&mut sender, "s", &send("s1")).await;
    tokio::time::sleep(QUIET).await;
    gate.close();
    let deleted = answer(&mut remover).await;
    assert!(deleted.ok, "{deleted:?}");
    let sent = answer(&mut sender).await;
    assert_eq!(sent.error.unwrap().code, ErrorCode::NotFound);
    assert_eq!(daemon.execs(), 0);
    assert!(!daemon.ctx.manager().has_session("s1"));
    assert!(!world.state().join("sessions/s1").exists());
}

#[tokio::test]
async fn a_second_kill_finishes_the_first() {
    let world = World::new();
    let ended = json!({"a1": row(&json!({"status": "killed"}))});
    world.stored("s1", SessionState::Killed, &ended);
    let daemon = world.start(&[], &["s1"]).await;
    let events = world.store.last_seq("s1").unwrap();
    for _ in 0..2 {
        assert!(daemon.ask(&kill("s1")).await.ok);
        assert_eq!(daemon.destroyed(), ["box-s1"]);
    }
    assert!(daemon.ctx.registry().binding("s1").is_none());
    assert_eq!(world.store.last_seq("s1").unwrap(), events);
}

#[tokio::test]
async fn a_session_on_an_engine_without_an_adapter_can_be_ended() {
    let world = World::new();
    let agents = json!({
        "a1": row(&json!({
            "engine": "later",
            "queue": [{"text": "more"}],
            "retry": retry_in(-1000),
        })),
        "a2": row(&json!({"engine": "later", "depth": 1, "native": {}})),
        "a3": row(&json!({"engine": "later", "depth": 1, "status": "completed"})),
    });
    for sid in ["s1", "s2", "s3"] {
        world.stored(sid, SessionState::Running, &agents);
        world.edit(sid, |meta| {
            "later".clone_into(&mut meta.config.engine);
            meta.config.profiles = BTreeMap::from([("later".to_owned(), "x".to_owned())]);
            meta.pins = BTreeMap::from([("later".to_owned(), VERSION.to_owned())]);
        });
    }
    world.edit("s1", |meta| meta.owner = None);
    world.edit("s3", |meta| meta.owner = None);
    let daemon = world.start(&[], &["s1", "s2", "s3"]).await;

    let killed = daemon.ask(&kill("s1")).await;
    assert!(killed.ok, "{killed:?}");
    let revoked = daemon.ask(&revoke(&world)).await;
    assert_eq!((revoked.ok, revoked.data), (true, None));
    let manager = daemon.ctx.manager();
    assert!(manager.reap_orphan("s3", "unadopted").await.unwrap());
    assert_eq!(daemon.destroyed(), ["box-s1", "box-s2"]);
    for sid in ["s1", "s2", "s3"] {
        let meta = world.store.read_meta(sid).unwrap();
        assert_eq!(meta.state, SessionState::Killed, "{sid}");
        let left = meta.agents.values().map(|agent| {
            let idle = agent.queue.is_empty() && agent.retry.is_none();
            (&*agent.engine, agent.status.unwrap(), idle)
        });
        assert_eq!(
            left.collect::<Vec<_>>(),
            [
                ("later", AgentStatus::Killed, true),
                ("later", AgentStatus::Orphaned, true),
                ("later", AgentStatus::Completed, true),
            ],
            "{sid}"
        );
        let deleted = daemon.ask(&delete(sid)).await;
        assert!(deleted.ok, "{sid}: {deleted:?}");
        assert!(!world.state().join("sessions").join(sid).exists(), "{sid}");
    }
    assert_eq!(daemon.destroyed(), ["box-s1", "box-s2", "box-s3"]);
}

#[tokio::test]
async fn a_kill_needs_no_docker_to_stop_a_stored_session() {
    let world = World::new();
    let waits = json!({"a1": row(&json!({"retry": retry_in(3_600_000)}))});
    world.stored("s1", SessionState::Running, &waits);
    let daemon = world.start(&[], &["s1"]).await;
    daemon.ctx.manager().forget_session("s1").await;
    daemon.driver.refuses.store(true, Ordering::SeqCst);
    let killed = daemon.ask(&kill("s1")).await;
    assert_eq!(killed.error.unwrap().code, ErrorCode::Sandbox);
    assert_eq!(world.state_of("s1"), SessionState::Killed);
    daemon.driver.refuses.store(false, Ordering::SeqCst);
    assert!(daemon.ask(&kill("s1")).await.ok);
    assert_eq!(daemon.destroyed(), ["box-s1"]);
}

#[tokio::test]
async fn a_kill_that_cannot_be_stored_says_so_and_the_next_one_stores_it() {
    for live in [true, false] {
        let world = World::new();
        let waits = json!({"a1": row(&json!({"retry": retry_in(3_600_000)}))});
        world.stored("s1", SessionState::Running, &waits);
        let daemon = world.start(&[], &["s1"]).await;
        if !live {
            daemon.ctx.manager().forget_session("s1").await;
        }
        world.hooks.freeze(Some("s1"));
        assert!(!daemon.ask(&kill("s1")).await.ok, "live: {live}");
        assert_eq!(world.state_of("s1"), SessionState::Running);
        assert_eq!(daemon.destroyed(), ["box-s1"], "live: {live}");
        if live {
            assert!(!daemon.ask(&send("s1")).await.ok);
        }
        world.hooks.freeze(None);
        assert!(daemon.ask(&kill("s1")).await.ok, "live: {live}");
        assert_eq!(world.state_of("s1"), SessionState::Killed);
        assert_eq!(daemon.execs(), 0);
    }
}

#[tokio::test]
async fn a_fork_racing_the_end_of_an_undelivered_turn_takes_no_boundary_at_it() {
    let world = World::new();
    let daemon = world.start(&[done("ready")], &[]).await;
    let mut host = daemon.client(None).await;
    let created = request(&mut host, &create()).await;
    let sid = created.data.unwrap()["session"]
        .as_str()
        .unwrap()
        .to_owned();
    wait_state(&world.store, &sid, SessionState::Completed).await;
    let anchored = world.store.read_meta(&sid).unwrap().agents["a1"].anchors[0].seq;

    // The turn ends between the fork's two reads: its row, then its event.
    let store = Arc::clone(&world.store);
    let parent = sid.clone();
    world.hooks.at(Call::Read, &sid, move || {
        let mut meta = store.read_meta(&parent).unwrap();
        let usage = store.last_seq(&parent).unwrap() + 1;
        meta.agents.get_mut("a1").unwrap().unanchored = vec![usage];
        store.write_meta(&parent, &meta).unwrap();
        let spent = Event::Usage(Usage {
            agent_id: "a1".to_owned(),
            input_tokens: 1,
            cached_input_tokens: None,
            output_tokens: 0,
            cost_usd: None,
        });
        assert_eq!(store.append_event(&parent, &spent).unwrap().seq, usage);
    });
    let forked = request(&mut host, &fork(&sid)).await;
    assert!(forked.ok, "{forked:?}");
    let forked: SessionForkOk = serde_json::from_value(forked.data.unwrap()).unwrap();
    assert_eq!(forked.seq, anchored);
}
