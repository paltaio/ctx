//! A state directory written by a release binary opens through the same
//! recovery steps `ctx serve` runs at start: its sessions, fork lineage,
//! key ownership, pending retry, and profile links read back as stored.
//! Under adapters that no longer support the versions it ran, its sessions
//! can be read, forked, killed, and deleted, and start no turn.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ctx::config::{Config, EngineConfig};
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, ForkPrefix, HealthReport,
    InputCap, LoginCtx, LoginFlow, ModelInfo, Profile, ProfileAuth, Sandbox, SessionFile,
    ShadowEntry, TurnParser, TurnSpec, TurnUsage, UsageInfo,
};
use ctx::history::{self, PageQuery};
use ctx::image::cache::{BinaryCache, CLAUDE_PIN, CODEX_PIN, GROK_PIN, OPENCODE_PIN};
use ctx::kits::ResolvedKit;
use ctx::profiles::{self, ProfileEnv, ProfileKind};
use ctx::sandbox::{SandboxDriver, SandboxId, SandboxInfo};
use ctx::server::{ServeError, Server};
use ctx::session::SpawnSpec;
use ctx::store::{FsStore, RetryMeta, SessionMeta, Store};
use ctx::wire::{
    ErrorCode, Event, ForkInitiator, ForkMechanism, ForkWorkspace, Frame, FsList, FsListOk, FsRead,
    FsReadOk, Hello, KeyList, KeyListOk, KeyRevoke, Lineage, Request, ResFrame, SessionAttach,
    SessionDelete, SessionFork, SessionForkOk, SessionInterrupt, SessionKill, SessionList,
    SessionListOk, SessionRun, SessionSend, SessionSetProfile, SessionState, SessionSteer,
    SessionSummary, ToolRegister, ToolSpec,
};
use ctx::{Ctx, CtxError};
use serde_json::json;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/release_state.rs"]
mod common_release_state;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;
use common_fake::{GateStore, ScriptEngine, wait_state};
use common_release_state::{
    ENGINE_SESSIONS, FORK, KEY_ID, KEY_TOKEN, KEYED, RETRY_DUE_MS, fixture, hold_retry, layout,
    materialize,
};
use common_wire::Client;

const WAIT: Duration = Duration::from_secs(10);

/// The shipped adapter `real` with a minimum version of its own, whose
/// turns play on the fake engine.
struct Pinned {
    real: Arc<dyn Engine>,
    turns: Arc<ScriptEngine>,
    min: Option<&'static str>,
    /// The version new sessions pin.
    version: String,
}

impl Pinned {
    fn new(engine: &str, min: Option<&'static str>, version: &str) -> Arc<Self> {
        let real: Arc<dyn Engine> = match engine {
            "claude" => Arc::new(ClaudeEngine::new()),
            "codex" => Arc::new(CodexEngine::new()),
            "opencode" => Arc::new(OpencodeEngine::new()),
            "grok" => Arc::new(GrokEngine::new()),
            other => panic!("no adapter {other}"),
        };
        Arc::new(Self {
            real,
            turns: ScriptEngine::new(&[]),
            min,
            version: version.to_owned(),
        })
    }
}

#[async_trait]
impl Engine for Pinned {
    fn id(&self) -> EngineId {
        self.real.id()
    }

    fn min_version(&self) -> Option<&'static str> {
        self.min
    }

    fn provider_domains(&self) -> Vec<String> {
        self.real.provider_domains()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        self.turns.turn_command(t)
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        self.turns.parser()
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        self.real.context_window(model)
    }

    fn input_cap(&self) -> Option<InputCap> {
        self.real.input_cap()
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        self.real.reserved_env_keys()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        self.real.required_auth_keys()
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        self.real.shadow_entries()
    }

    fn session_files(
        &self,
        prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        self.real.session_files(prologue, kit, auth)
    }

    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        self.real.fork_transcript(state_dir, native_id)
    }

    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        self.real.plant_fork(prefix, dst_state_dir)
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        self.real.login(l).await
    }

    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        self.real.auth_status(p).await
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        self.real.account(p).await
    }

    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        self.real.models(p).await
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        self.real.usage(p).await
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        self.real.logout(p).await
    }

    async fn health(&self, s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        self.real.health(s).await
    }
}

/// What a daemon starts with beside the shipped adapters.
#[derive(Default)]
struct Setup {
    engines: Vec<Arc<Pinned>>,
    /// The sessions with a live container, `box-<sid>`.
    containers: Vec<&'static str>,
    store: Option<Arc<dyn Store>>,
}

/// A core over a fake sandbox driver, recovered and serving on a unix
/// socket.
struct Daemon {
    ctx: Ctx,
    socket: PathBuf,
    driver: Arc<FakeDriver>,
    /// The sessions the start sweep adopted for their pending retry.
    adopted: Vec<String>,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn start(state_dir: &Path, socket: PathBuf) -> Daemon {
    start_with(state_dir, socket, Setup::default()).await
}

/// A core over `state_dir` with `engines` in place of the shipped
/// adapters, each at its version.
async fn build(
    state_dir: &Path,
    driver: &Arc<FakeDriver>,
    engines: &[Arc<Pinned>],
    store: Option<Arc<dyn Store>>,
) -> Result<Ctx, CtxError> {
    let versions = engines.iter().map(|engine| {
        let config = EngineConfig {
            version: Some(engine.version.clone()),
            ..EngineConfig::default()
        };
        (engine.id().as_str().to_owned(), config)
    });
    let mut builder = Ctx::builder()
        .config(Config {
            state_dir: state_dir.to_owned(),
            engines: versions.collect(),
            ..Config::default()
        })
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>);
    for engine in engines {
        builder = builder.engine(Arc::clone(engine) as Arc<dyn Engine>);
    }
    if let Some(store) = store {
        builder = builder.store(store);
    }
    builder.build().await
}

async fn start_with(state_dir: &Path, socket: PathBuf, setup: Setup) -> Daemon {
    let driver = Arc::new(FakeDriver::new());
    let ctx = build(state_dir, &driver, &setup.engines, setup.store)
        .await
        .unwrap();
    let digest = ctx.registry().scope().digest.clone();
    *driver.listing.lock().unwrap() = setup
        .containers
        .iter()
        .map(|sid| SandboxInfo {
            id: SandboxId::new(format!("box-{sid}")),
            session: Some((*sid).to_owned()),
            state_dir: Some(digest.clone()),
            mounts: Vec::new(),
            running: true,
        })
        .collect();
    ctx.manager()
        .reconcile_orphans(&ctx.registry())
        .await
        .unwrap();
    let adopted = ctx.adopt_pending_retries().await.unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    for _ in 0..1000 {
        if socket.exists() {
            return Daemon {
                ctx,
                socket,
                driver,
                adopted,
                _task: task,
            };
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("server socket never appeared");
}

/// A connection with host authority, or a key's when `key` is given.
async fn client(daemon: &Daemon, key: Option<&str>) -> Client<UnixStream> {
    let mut client = common_wire::connect(&daemon.socket).await;
    let hello = Request::Hello(Hello {
        proto: vec![3],
        key: key.map(str::to_owned),
        caps: Vec::new(),
    });
    let res = request(&mut client, &hello).await;
    assert!(res.ok, "hello failed: {res:?}");
    client
}

async fn request(client: &mut Client<UnixStream>, req: &Request) -> ResFrame {
    common_wire::send_req(client, "r", req).await;
    common_wire::next_res(client, WAIT).await
}

async fn sessions(client: &mut Client<UnixStream>) -> Vec<SessionSummary> {
    let res = request(client, &Request::SessionList(SessionList { filter: None })).await;
    assert!(res.ok, "session.list failed: {res:?}");
    let listed: SessionListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    listed.sessions
}

fn row(sid: &str, state: SessionState, engine: &str, pin: &str, profile: &str) -> SessionSummary {
    SessionSummary {
        session: sid.to_owned(),
        state,
        stop_cause: None,
        engine: engine.to_owned(),
        pins: BTreeMap::from([(engine.to_owned(), pin.to_owned())]),
        profiles: BTreeMap::from([(engine.to_owned(), profile.to_owned())]),
        kit: None,
        lineage: None,
    }
}

/// Every symlink under `dir`, as its path below `root` and its target.
fn links(root: &Path, dir: &Path, into: &mut BTreeMap<PathBuf, PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let (path, kind) = (entry.path(), entry.file_type().unwrap());
        if kind.is_symlink() {
            let name = path.strip_prefix(root).unwrap().to_owned();
            into.insert(name, fs::read_link(&path).unwrap());
        } else if kind.is_dir() {
            links(root, &path, into);
        }
    }
}

#[tokio::test]
async fn a_release_state_dir_opens_with_its_sessions_keys_and_links() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let stored = FsStore::open(&state_dir).unwrap().read_meta(KEYED).unwrap();
    assert_eq!(stored.owner.as_deref(), Some(KEY_ID));
    assert_eq!(
        stored.agents["a1"].retry,
        Some(RetryMeta {
            kind: "rate_limit".to_owned(),
            due_ms: RETRY_DUE_MS,
            charged_s: 60,
            undelivered: 0,
            nudge: None,
        })
    );
    hold_retry(&state_dir);

    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let mut expected: Vec<SessionSummary> = ENGINE_SESSIONS
        .iter()
        .map(|&(sid, engine, pin)| {
            let state = if engine == "opencode" {
                SessionState::Failed
            } else {
                SessionState::Completed
            };
            row(sid, state, engine, pin, "default")
        })
        .collect();
    let (parent, _, claude_pin) = ENGINE_SESSIONS[0];
    expected.push(SessionSummary {
        lineage: Some(Lineage {
            parent: parent.to_owned(),
            seq: 11,
            initiator: ForkInitiator::Operator,
        }),
        ..row(
            FORK,
            SessionState::Completed,
            "claude",
            claude_pin,
            "default",
        )
    });
    let keyed = row(
        KEYED,
        SessionState::Running,
        "claude",
        claude_pin,
        "limited",
    );
    expected.push(keyed.clone());
    assert_eq!(sessions(&mut host).await, expected);

    // The key authenticates and sees the session it owns, and only that.
    let res = request(&mut host, &Request::KeyList(KeyList {})).await;
    let keys: KeyListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(keys.keys.len(), 1);
    assert_eq!(keys.keys[0].id, KEY_ID);
    assert_eq!(keys.keys[0].profile.as_deref(), Some("tenant"));
    assert_eq!(keys.keys[0].revoked, None);
    let mut tenant = client(&daemon, Some(KEY_TOKEN)).await;
    assert_eq!(sessions(&mut tenant).await, vec![keyed]);

    for (engine, name, count) in [
        ("claude", "default", 10),
        ("claude", "limited", 10),
        ("codex", "default", 14),
        ("opencode", "default", 9),
        ("grok", "default", 12),
    ] {
        let profile = state_dir.join("profiles").join(engine).join(name);
        let mut planted = BTreeMap::new();
        links(&profile, &profile, &mut planted);
        assert_eq!(planted.len(), count, "{engine}/{name}: {planted:?}");
        for (link, target) in planted {
            assert_eq!(target, Path::new("/ctx/engine").join(engine).join(link));
        }
    }
}

#[tokio::test]
async fn a_fork_over_an_occupied_shadow_path_fails_naming_the_path() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let occupied = state_dir.join("profiles/claude/default/projects");
    fs::remove_file(&occupied).unwrap();
    fs::create_dir(&occupied).unwrap();

    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let before = sessions(&mut host).await;
    let (parent, _, _) = ENGINE_SESSIONS[0];
    let fork = Request::SessionFork(SessionFork {
        session: parent.to_owned(),
        seq: None,
        workspace: ForkWorkspace::Fresh,
        engine: None,
        model: None,
        effort: None,
        profiles: BTreeMap::new(),
    });
    let error = request(&mut host, &fork).await.error.unwrap();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(
        error.message.contains(occupied.to_str().unwrap()),
        "{error:?}"
    );
    assert_eq!(sessions(&mut host).await, before);
    assert!(occupied.is_dir());
}

#[tokio::test]
async fn the_start_sweep_adopts_the_stored_retry_and_leaves_it_pending() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let due_ms = hold_retry(&state_dir);

    let setup = Setup {
        engines: vec![Pinned::new("claude", None, "2.1.286")],
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    assert_eq!(daemon.adopted, [KEYED]);
    let store = FsStore::open(&state_dir).unwrap();
    let turns = store
        .events_after(KEYED, 0)
        .unwrap()
        .iter()
        .filter(|frame| frame.r#type == "turn.started")
        .count();
    assert_eq!(turns, 2, "the sweep started a turn");
    let meta = store.read_meta(KEYED).unwrap();
    assert_eq!(meta.agents["a1"].retry.as_ref().unwrap().due_ms, due_ms);
    assert!(daemon.driver.created.lock().unwrap().is_empty());
}

#[test]
fn materialized_files_keep_the_stored_bytes_and_modes() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let layout = layout();
    for file in layout.files.keys() {
        assert_eq!(
            fs::read(dir.path().join(file)).unwrap(),
            fs::read(fixture().join("state").join(file)).unwrap(),
            "{}",
            file.display()
        );
    }
    for (path, mode) in layout.files.iter().chain(&layout.dirs) {
        let found = fs::metadata(dir.path().join(path)).unwrap().permissions();
        assert_eq!(
            format!("{:04o}", found.mode() & 0o7777),
            *mode,
            "{}",
            path.display()
        );
    }
}

#[test]
fn stored_usage_baselines_load_without_a_cached_total() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let store = FsStore::open(dir.path()).unwrap();
    for (sid, input_tokens, output_tokens, cost_usd) in [
        ("s1", 22_190, 4, 0.004_481_6),
        (FORK, 44_427, 8, 0.008_972_6),
    ] {
        let root = &store.read_meta(sid).unwrap().agents["a1"];
        let expected = TurnUsage {
            input_tokens,
            cached_input_tokens: None,
            output_tokens,
            cost_usd: Some(cost_usd),
        };
        assert_eq!(root.usage_baselines["claude"].totals, expected, "{sid}");
        let anchor = root.anchors.last().unwrap();
        assert_eq!(anchor.usage_baseline.as_ref(), Some(&expected), "{sid}");
    }
}

#[test]
fn every_session_log_reads_back_whole() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let store = FsStore::open(dir.path()).unwrap();
    for (sid, last_seq) in [
        ("s1", 15),
        ("s2", 12),
        ("s3", 17),
        ("s4", 15),
        (FORK, 16),
        (KEYED, 24),
    ] {
        let frames = store.events_after(sid, 0).unwrap();
        let seqs: Vec<u64> = frames.iter().map(|frame| frame.seq).collect();
        assert_eq!(seqs, (1..=last_seq).collect::<Vec<u64>>(), "{sid}");
        for frame in &frames {
            Event::decode(&frame.r#type, &frame.data).unwrap();
        }
    }
}

#[test]
fn every_anchored_transcript_matches_its_digest() {
    let dir = TempDir::new().unwrap();
    materialize(dir.path());
    let listing = FsStore::open(dir.path()).unwrap().list_sessions().unwrap();
    assert!(listing.errors.is_empty(), "{:?}", listing.errors);
    let mut checked = Vec::new();
    for (sid, meta) in listing.sessions {
        for anchor in &meta.agents["a1"].anchors {
            let Some(path) = &anchor.path else { continue };
            let state = dir.path().join("sessions").join(&sid).join("engine");
            let transcript = fs::read(state.join(&anchor.engine).join(path)).unwrap();
            let len = usize::try_from(anchor.bytes.unwrap()).unwrap();
            let digest = ring::digest::digest(&ring::digest::SHA256, &transcript[..len]);
            let hex = digest.as_ref().iter().fold(String::new(), |mut hex, b| {
                let _ = write!(hex, "{b:02x}");
                hex
            });
            assert_eq!(
                anchor.sha256.as_ref(),
                Some(&hex),
                "{sid} seq {}",
                anchor.seq
            );
            checked.push(sid.clone());
        }
    }
    assert_eq!(checked, ["s1", "s2", FORK, FORK, KEYED]);
}

/// Every fixture session with its engine and the version it ran.
const SESSIONS: [(&str, &str, &str); 6] = [
    ENGINE_SESSIONS[0],
    ENGINE_SESSIONS[1],
    ENGINE_SESSIONS[2],
    ENGINE_SESSIONS[3],
    (FORK, "claude", "2.1.286"),
    (KEYED, "claude", "2.1.286"),
];

const ALL: [&str; 6] = ["s1", "s2", "s3", "s4", FORK, KEYED];

/// Per engine, a minimum above what the fixture ran and the version pinned
/// for new sessions. Every shipped adapter sets this minimum.
const RAISED: [(&str, &str, &str); 4] = [
    ("claude", CLAUDE_PIN, CLAUDE_PIN),
    ("codex", CODEX_PIN, CODEX_PIN),
    ("opencode", OPENCODE_PIN, OPENCODE_PIN),
    ("grok", GROK_PIN, GROK_PIN),
];

/// The four engines the previous release's fixture ran, each with its
/// [`RAISED`] minimum, the pinned versions cached under `state_dir`.
fn raised(state_dir: &Path) -> Vec<Arc<Pinned>> {
    RAISED
        .iter()
        .map(|&(engine, min, version)| {
            cache_binary(state_dir, engine, version);
            Pinned::new(engine, Some(min), version)
        })
        .collect()
}

/// Puts a complete cache entry for an engine version under `state_dir`, so
/// a sandbox mounts it without a download.
fn cache_binary(state_dir: &Path, engine: &str, version: &str) {
    let dir = BinaryCache::new(state_dir).version_dir(engine, version);
    fs::create_dir_all(&dir).unwrap();
    let companions: &[&str] = match engine {
        "codex" => &["codex-code-mode-host"],
        _ => &[],
    };
    for name in companions.iter().chain([&engine]) {
        fs::write(dir.join(name), "bin").unwrap();
    }
    let companions: Vec<_> = companions
        .iter()
        .map(|name| json!({"name": name, "size": 3, "checksum": "seeded"}))
        .collect();
    let record = json!({
        "version": version,
        "size": 3,
        "checksum": "seeded",
        "companions": companions,
    });
    fs::write(dir.join("meta.json"), record.to_string()).unwrap();
}

/// The answer to every request that would run the fixture session `sid`
/// under the [`RAISED`] minimums.
fn refusal(sid: &str) -> String {
    let (_, engine, version) = SESSIONS.into_iter().find(|row| row.0 == sid).unwrap();
    let (_, min, _) = RAISED.into_iter().find(|row| row.0 == engine).unwrap();
    refusal_naming(sid, engine, version, min)
}

fn refusal_naming(sid: &str, engine: &str, version: &str, min: &str) -> String {
    format!(
        "session {sid} uses {engine} {version}; this ctx supports {min} and later; \
         fork the session to continue"
    )
}

/// One request of every kind that starts a turn or adopts a session.
fn turn_requests(sid: &str, engine: &str) -> Vec<Request> {
    let session = sid.to_owned();
    let run = |messages: &[&str]| {
        Request::SessionRun(SessionRun {
            session: session.clone(),
            agent: None,
            messages: messages.iter().map(|text| (*text).to_owned()).collect(),
            model: None,
            effort: None,
            engine: None,
            restart: false,
        })
    };
    vec![
        send(sid, false),
        send(sid, true),
        run(&["go on"]),
        run(&[]),
        Request::SessionSteer(SessionSteer {
            session: session.clone(),
            agent: None,
            text: "go on".to_owned(),
            restart: true,
        }),
        Request::SessionInterrupt(SessionInterrupt {
            session: session.clone(),
            agent: None,
        }),
        Request::ToolRegister(ToolRegister {
            session: session.clone(),
            tools: vec![ToolSpec {
                name: "lookup".to_owned(),
                description: "looks up".to_owned(),
                json_schema: json!({"type": "object"}),
                ask_first: None,
            }],
        }),
        Request::SessionSetProfile(SessionSetProfile {
            session: session.clone(),
            engine: engine.to_owned(),
            profile: "default".to_owned(),
        }),
    ]
}

fn send(sid: &str, restart: bool) -> Request {
    Request::SessionSend(SessionSend {
        session: sid.to_owned(),
        text: "go on".to_owned(),
        agent: None,
        model: None,
        effort: None,
        engine: None,
        restart,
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

fn assert_refused(res: ResFrame, expected: &str) {
    let error = res.error.unwrap();
    assert_eq!(
        (error.code, error.message.as_str()),
        (ErrorCode::Unsupported, expected)
    );
}

/// The text of an outdated engine's refusal from the crate API.
fn refused<T>(result: Result<T, impl Into<CtxError>>) -> String {
    match result.err().map(Into::into) {
        Some(CtxError::Session(error)) => {
            assert_eq!(error.wire_code(), ErrorCode::Unsupported);
            error.to_string()
        }
        Some(other) => panic!("not refused: {other:?}"),
        None => panic!("not refused"),
    }
}

/// Every path below `dir`, with the bytes of a regular file.
fn tree(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut found = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            found.extend(tree(&entry.path()));
        }
        let bytes = kind.is_file().then(|| fs::read(entry.path()).unwrap());
        found.insert(entry.path(), bytes);
    }
    found
}

/// Asserts that `dir` holds what `before` recorded.
fn assert_untouched(dir: &Path, before: &BTreeMap<PathBuf, Option<Vec<u8>>>) {
    let now = tree(dir);
    let paths: BTreeSet<&PathBuf> = now.keys().chain(before.keys()).collect();
    let changed: Vec<_> = paths
        .into_iter()
        .filter(|path| now.get(*path) != before.get(*path))
        .collect();
    assert!(changed.is_empty(), "changed: {changed:?}");
}

/// The payload of an ok response.
fn payload<T: serde::de::DeserializeOwned>(res: ResFrame) -> T {
    assert!(res.ok, "{res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

fn edit_meta(state_dir: &Path, sid: &str, edit: impl FnOnce(&mut SessionMeta)) {
    let store = FsStore::open(state_dir).unwrap();
    let mut meta = store.read_checkpoint(sid).unwrap();
    edit(&mut meta);
    store.write_meta(sid, &meta).unwrap();
}

/// Asserts that an attach replays the whole stored log of `sid`.
async fn assert_replayed(daemon: &Daemon, store: &FsStore, sid: &str) {
    let mut host = client(daemon, None).await;
    let attach = Request::SessionAttach(SessionAttach {
        session: sid.to_owned(),
        after_seq: 0,
    });
    assert!(request(&mut host, &attach).await.ok);
    for expected in store.events_after(sid, 0).unwrap() {
        match common_wire::next_frame(&mut host, WAIT).await {
            Frame::Event(event) => assert_eq!(event, expected),
            other => panic!("expected an event, got {other:?}"),
        }
    }
}

fn turns_started(state_dir: &Path, sid: &str) -> usize {
    let store = FsStore::open(state_dir).unwrap();
    let frames = store.events_after(sid, 0).unwrap();
    frames.iter().filter(|f| f.r#type == "turn.started").count()
}

/// Sends to an idle session over the wire, waits until its turn is over,
/// and returns the turn.
async fn run_turn(
    host: &mut Client<UnixStream>,
    state_dir: &Path,
    sid: &str,
    engine: &Pinned,
) -> TurnSpec {
    let ran = engine.turns.specs().len();
    let sent = request(host, &send(sid, false)).await;
    assert!(sent.ok, "{sent:?}");
    let store = FsStore::open(state_dir).unwrap();
    for _ in 0..2000 {
        let meta = store.read_meta(sid).unwrap();
        if engine.turns.specs().len() > ran && meta.state == SessionState::Completed {
            return engine.turns.specs().pop().unwrap();
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the turn of {sid} never ended");
}

const CARRIED: &str = "=== begin inherited context ===";

#[tokio::test]
async fn old_pin_sessions_refuse_and_fork() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let engines = raised(&state_dir);
    let setup = Setup {
        engines: engines.clone(),
        containers: ALL.to_vec(),
        store: None,
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    assert!(daemon.adopted.is_empty());
    let store = FsStore::open(&state_dir).unwrap();
    assert_eq!(
        store.read_meta(KEYED).unwrap().state,
        SessionState::Orphaned
    );
    let manager = daemon.ctx.manager();
    let mut host = client(&daemon, None).await;
    let before = tree(&state_dir);

    for (sid, engine, _) in SESSIONS {
        let expected = refusal(sid);
        for req in turn_requests(sid, engine) {
            assert_refused(request(&mut host, &req).await, &expected);
        }
        assert_eq!(refused(daemon.ctx.adopt_session(sid).await), expected);
        assert_eq!(refused(manager.adopt_session(sid).await), expected);
        let resumed = manager
            .resume_orphaned(&daemon.ctx.registry(), sid, "go on")
            .await;
        assert_eq!(refused(resumed), expected);
        assert!(!manager.has_session(sid));
    }
    assert_untouched(&state_dir, &before);
    assert!(daemon.driver.execs.lock().unwrap().is_empty());
    assert!(daemon.driver.created.lock().unwrap().is_empty());
    assert!(daemon.driver.destroyed_ids().is_empty());

    for (sid, engine, _) in SESSIONS {
        let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
        assert_eq!(forked.mechanism, ForkMechanism::Carry, "{sid}");
        let (adapter, version) = engines
            .iter()
            .find(|adapter| adapter.id().as_str() == engine)
            .map(|adapter| (adapter, &adapter.version))
            .unwrap();
        let meta = store.read_meta(&forked.session).unwrap();
        assert_eq!(
            meta.pins,
            BTreeMap::from([(engine.to_owned(), version.clone())])
        );
        assert!(meta.agents["a1"].engine_sessions.is_empty());
        let session_dir = state_dir.join("sessions").join(&forked.session);
        // The empty files a new session starts with are no transcripts.
        let transcripts: Vec<_> = tree(&session_dir.join("engine"))
            .into_iter()
            .filter(|(path, bytes)| {
                path.extension().is_some_and(|ext| ext == "jsonl")
                    && bytes.as_ref().is_some_and(|bytes| !bytes.is_empty())
            })
            .map(|(path, _)| path)
            .collect();
        assert!(transcripts.is_empty(), "{transcripts:?}");

        let turn = run_turn(&mut host, &state_dir, &forked.session, adapter).await;
        assert_eq!(turn.engine_session, None);
        assert!(turn.prompt.contains(CARRIED), "{}", turn.prompt);
        assert!(
            turn.prompt.contains("Reply with exactly: noted"),
            "{}",
            turn.prompt
        );
        assert!(turn.prompt.ends_with("go on"), "{}", turn.prompt);
        let binaries = BinaryCache::new(&state_dir).version_dir(engine, version);
        let created = daemon.driver.created.lock().unwrap();
        let mounts = &created.last().unwrap().mounts;
        assert!(mounts.iter().any(|mount| mount.host == binaries));
    }
}

#[tokio::test]
async fn the_shipped_codex_adapter_refuses_a_session_of_its_previous_pin_and_forks_it() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    cache_binary(&state_dir, "codex", CODEX_PIN);
    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let (sid, engine, previous) = ENGINE_SESSIONS[1];
    let profile = state_dir.join("profiles/codex/default");
    let metadata = profile.join("turn_metadata_1.sqlite");
    assert!(fs::symlink_metadata(&metadata).is_err());

    assert_refused(
        request(&mut host, &send(sid, false)).await,
        &refusal_naming(sid, engine, previous, CODEX_PIN),
    );
    let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let store = FsStore::open(&state_dir).unwrap();
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(meta.pins[engine], CODEX_PIN);
    // The profile gets the link that the previous version had no use for.
    assert_eq!(
        fs::read_link(&metadata).unwrap(),
        Path::new("/ctx/engine/codex/turn_metadata_1.sqlite")
    );
}

#[tokio::test]
async fn the_shipped_claude_adapter_refuses_a_session_of_its_previous_pin_and_forks_it() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    cache_binary(&state_dir, "claude", CLAUDE_PIN);
    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    assert!(
        daemon.adopted.is_empty(),
        "the shipped claude adapter skips pending retries of older pins: {:?}",
        daemon.adopted
    );
    let mut host = client(&daemon, None).await;
    let (sid, engine, previous) = ENGINE_SESSIONS[0];
    let profile = state_dir.join("profiles/claude/default");
    let added = ["debug", "plans", "plugins", "rm-guard"];
    for entry in added {
        assert!(fs::symlink_metadata(profile.join(entry)).is_err());
    }

    assert_refused(
        request(&mut host, &send(sid, false)).await,
        &refusal_naming(sid, engine, previous, CLAUDE_PIN),
    );
    let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let store = FsStore::open(&state_dir).unwrap();
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(meta.pins[engine], CLAUDE_PIN);
    for entry in added {
        assert_eq!(
            fs::read_link(profile.join(entry)).unwrap(),
            Path::new("/ctx/engine/claude").join(entry)
        );
    }
}

#[tokio::test]
async fn the_shipped_grok_adapter_refuses_a_session_of_its_previous_pin_and_forks_it() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    cache_binary(&state_dir, "grok", GROK_PIN);
    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let (sid, engine, previous) = ENGINE_SESSIONS[3];

    assert_refused(
        request(&mut host, &send(sid, false)).await,
        &refusal_naming(sid, engine, previous, GROK_PIN),
    );
    let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let store = FsStore::open(&state_dir).unwrap();
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(meta.pins[engine], GROK_PIN);
    assert_eq!(meta.pins[engine], "1.0.116");
}

#[tokio::test]
async fn the_shipped_opencode_adapter_refuses_a_session_of_its_previous_pin_and_forks_it() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    cache_binary(&state_dir, "opencode", OPENCODE_PIN);
    let daemon = start(&state_dir, dir.path().join("ctx.sock")).await;
    let mut host = client(&daemon, None).await;
    let (sid, engine, previous) = ENGINE_SESSIONS[2];
    let profile = state_dir.join("profiles/opencode/default");
    let added = ["shell", "blobs", "artifacts", "scratch", "files"];
    for entry in added {
        let rel = Path::new(".local/share/opencode").join(entry);
        assert!(fs::symlink_metadata(profile.join(&rel)).is_err());
    }

    assert_refused(
        request(&mut host, &send(sid, false)).await,
        &refusal_naming(sid, engine, previous, OPENCODE_PIN),
    );
    let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let store = FsStore::open(&state_dir).unwrap();
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(meta.pins[engine], OPENCODE_PIN);
    assert_eq!(meta.pins[engine], "2.6.7");
    for entry in added {
        let rel = Path::new(".local/share/opencode").join(entry);
        assert_eq!(
            fs::read_link(profile.join(&rel)).unwrap(),
            Path::new("/ctx/engine/opencode").join(&rel)
        );
    }
}

#[tokio::test]
async fn old_pin_sessions_stay_readable() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    for sid in ALL {
        let workspace = state_dir.join("sessions").join(sid).join("workspace");
        fs::write(workspace.join("notes.txt"), "kept").unwrap();
    }
    let setup = Setup {
        engines: raised(&state_dir),
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let store = FsStore::open(&state_dir).unwrap();
    let before = tree(&state_dir);

    let listed = sessions(&mut client(&daemon, None).await).await;
    assert_eq!(listed.len(), SESSIONS.len());
    for (summary, (sid, engine, pin)) in listed.iter().zip(SESSIONS) {
        assert_eq!(summary.session, sid);
        assert_eq!(summary.pins[engine], pin);
    }
    for sid in ALL {
        assert_replayed(&daemon, &store, sid).await;
        let session = daemon.ctx.session(sid).await.unwrap();
        let first = session.events().next().await.unwrap();
        assert!(matches!(first, Event::SessionState(_)));
        let page = history::read_log(
            &store,
            sid,
            "a1",
            &PageQuery {
                kinds: vec!["agent.input".to_owned()],
                limit: 1,
                ..PageQuery::default()
            },
        )
        .unwrap();
        assert_eq!(page.lines.len(), 1);

        let mut host = client(&daemon, None).await;
        let list = Request::FsList(FsList {
            session: sid.to_owned(),
            path: None,
        });
        let files: FsListOk = payload(request(&mut host, &list).await);
        assert_eq!(files.entries[0].name, "notes.txt");
        let read = Request::FsRead(FsRead {
            session: sid.to_owned(),
            path: "notes.txt".to_owned(),
            offset: None,
            len: None,
        });
        let file: FsReadOk = payload(request(&mut host, &read).await);
        assert_eq!((file.size, file.eof), (4, true));
    }
    assert_untouched(&state_dir, &before);
}

#[tokio::test]
async fn taskless_kill_preserves_the_release_finish_before_the_result() {
    let (dir, store) = tokio::task::spawn_blocking(|| {
        let dir = TempDir::new().unwrap();
        materialize(dir.path());
        let store = FsStore::open(dir.path()).unwrap();
        (dir, store)
    })
    .await
    .unwrap();
    let ctx = build(dir.path(), &Arc::new(FakeDriver::new()), &[], None)
        .await
        .unwrap();
    ctx.manager().kill("s1").await.unwrap();
    tokio::task::spawn_blocking(move || {
        assert_eq!(store.read_meta("s1").unwrap().state, SessionState::Killed);
        let events = common_fake::decode(&store.events_after("s1", 0).unwrap());
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::AgentFinished(end) if end.agent_id == "a1" => Some(end.status),
                _ => None,
            })
            .collect();
        assert_eq!(finishes, [ctx::wire::AgentStatus::Completed]);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn old_pin_sessions_can_be_killed_and_deleted() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let setup = Setup {
        engines: raised(&state_dir),
        containers: vec!["s2", FORK, KEYED],
        store: None,
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let store = FsStore::open(&state_dir).unwrap();
    let mut host = client(&daemon, None).await;

    for (sid, _, _) in SESSIONS {
        // A finished session can go without a kill, one with a live
        // container too.
        if !["s1", "s2"].contains(&sid) {
            let turns = turns_started(&state_dir, sid);
            assert!(request(&mut host, &kill(sid)).await.ok, "{sid}");
            let meta = store.read_meta(sid).unwrap();
            assert_eq!(meta.state, SessionState::Killed, "{sid}");
            assert_eq!(meta.agents["a1"].retry, None, "{sid}");
            assert_eq!(turns_started(&state_dir, sid), turns, "{sid}");
            // The killed session is still there to answer.
            assert_refused(request(&mut host, &send(sid, false)).await, &refusal(sid));
        }
        assert!(request(&mut host, &delete(sid)).await.ok, "{sid}");
        assert!(!state_dir.join("sessions").join(sid).exists(), "{sid}");
    }
    assert_eq!(
        daemon.driver.destroyed_ids(),
        ["box-s2", "box-s5", "box-s6"]
    );
    assert_eq!(daemon.driver.engine_execs(), 0);
    assert!(daemon.driver.created.lock().unwrap().is_empty());
}

/// Cuts the log of `sid` after its first `turn.started` and drops its fork
/// anchors, as if its first turn had never finished.
fn unfinish_first_turn(state_dir: &Path, sid: &str) {
    let path = state_dir.join("sessions").join(sid).join("events.jsonl");
    let log = fs::read_to_string(&path).unwrap();
    let turn = log.find("\"turn.started\"").unwrap();
    let end = turn + log[turn..].find('\n').unwrap() + 1;
    fs::write(&path, &log[..end]).unwrap();
    edit_meta(state_dir, sid, |meta| {
        meta.agents.get_mut("a1").unwrap().anchors.clear();
    });
}

#[tokio::test]
async fn an_old_pin_session_without_a_finished_turn_can_only_be_read_and_removed() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    unfinish_first_turn(&state_dir, KEYED);
    let setup = Setup {
        engines: raised(&state_dir),
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let store = FsStore::open(&state_dir).unwrap();
    let mut host = client(&daemon, None).await;
    let before = tree(&state_dir);

    assert_refused(
        request(&mut host, &send(KEYED, false)).await,
        &refusal(KEYED),
    );
    let error = request(&mut host, &fork(KEYED)).await.error.unwrap();
    assert_eq!(
        (error.code, error.message.as_str()),
        (
            ErrorCode::Invalid,
            "the session has no finished turn to fork from; create a new session"
        )
    );
    assert_eq!(turns_started(&state_dir, KEYED), 1);
    assert_replayed(&daemon, &store, KEYED).await;
    assert_untouched(&state_dir, &before);

    assert!(request(&mut host, &kill(KEYED)).await.ok);
    let meta = store.read_meta(KEYED).unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    assert!(request(&mut host, &delete(KEYED)).await.ok);
    assert!(!state_dir.join("sessions").join(KEYED).exists());
    assert_eq!(daemon.driver.engine_execs(), 0);
}

#[tokio::test]
async fn an_old_pin_session_adopted_to_be_killed_takes_no_work() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let setup = Setup {
        engines: raised(&state_dir),
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let manager = daemon.ctx.manager();
    let mut host = client(&daemon, None).await;
    assert!(manager.adopt_unchecked(KEYED).await.unwrap());
    // The answer comes once the task has restored the session.
    let state = manager.session_state(KEYED).await.unwrap();
    assert_eq!(state, SessionState::Running);
    let before = tree(&state_dir);

    let expected = refusal(KEYED);
    for req in turn_requests(KEYED, "claude") {
        assert_refused(request(&mut host, &req).await, &expected);
    }
    // Its retry was due long ago: armed, it would fire at once.
    assert_eq!(refused(manager.arm_retries(KEYED).await), expected);
    assert_eq!(refused(daemon.ctx.adopt_session(KEYED).await), expected);
    let child = SpawnSpec {
        engine: Some("claude".to_owned()),
        model: None,
        effort: None,
        prompt: "go on".to_owned(),
        agent: None,
    };
    let spawned = manager.spawn_agent(KEYED, "a1", child).await;
    assert_eq!(refused(spawned), expected);
    let session = daemon.ctx.session(KEYED).await.unwrap();
    assert_eq!(refused(session.send("go on").await), expected);
    assert_untouched(&state_dir, &before);

    assert!(request(&mut host, &kill(KEYED)).await.ok);
    assert_eq!(turns_started(&state_dir, KEYED), 2);
    assert_eq!(daemon.driver.engine_execs(), 0);
}

#[tokio::test]
async fn a_send_racing_the_kill_of_an_old_pin_session_gets_the_outdated_refusal() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let gate = GateStore::new(
        Arc::new(FsStore::open(&state_dir).unwrap()),
        "session killed",
    );
    let setup = Setup {
        engines: raised(&state_dir),
        containers: vec![KEYED],
        store: Some(Arc::clone(&gate) as Arc<dyn Store>),
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let mut killer = client(&daemon, None).await;
    let mut sender = client(&daemon, None).await;

    // The session task handles one request at a time, so it answers the
    // send once the parked kill has ended the session.
    common_wire::send_req(&mut killer, "k", &kill(KEYED)).await;
    tokio::time::timeout(WAIT, async {
        while !gate.parked() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    common_wire::send_req(&mut sender, "s", &send(KEYED, true)).await;
    gate.release();

    let sent = common_wire::next_res(&mut sender, WAIT).await;
    assert_refused(sent, &refusal(KEYED));
    assert!(common_wire::next_res(&mut killer, WAIT).await.ok);
    let store = FsStore::open(&state_dir).unwrap();
    assert_eq!(store.read_meta(KEYED).unwrap().state, SessionState::Killed);
    assert_eq!(turns_started(&state_dir, KEYED), 2);
    assert_eq!(daemon.driver.engine_execs(), 0);
    assert_eq!(daemon.driver.destroyed_ids(), ["box-s6"]);
}

#[tokio::test]
async fn revoking_a_key_ends_its_old_pin_session_with_a_retry_pending() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let setup = Setup {
        engines: raised(&state_dir),
        containers: vec![KEYED],
        store: None,
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let store = FsStore::open(&state_dir).unwrap();
    let pending = store.read_meta(KEYED).unwrap().agents["a1"].retry.clone();
    assert_eq!(pending.unwrap().due_ms, RETRY_DUE_MS);

    let revoke = Request::KeyRevoke(KeyRevoke {
        key: KEY_ID.to_owned(),
    });
    let mut host = client(&daemon, None).await;
    assert!(request(&mut host, &revoke).await.ok);

    let events = wait_state(&store, KEYED, SessionState::Killed).await;
    let Some(Event::SessionState(end)) = events.last() else {
        panic!("the log ends on another event: {events:?}");
    };
    assert_eq!(end.reason, Some(format!("key {KEY_ID} revoked")));
    assert_eq!(store.read_meta(KEYED).unwrap().agents["a1"].retry, None);
    assert_eq!(turns_started(&state_dir, KEYED), 2);
    assert_eq!(daemon.driver.engine_execs(), 0);
    assert_eq!(daemon.driver.destroyed_ids(), ["box-s6"]);
}

#[tokio::test]
async fn an_orphan_with_an_old_pin_can_be_reaped() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let setup = Setup {
        engines: raised(&state_dir),
        containers: vec![KEYED],
        store: None,
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let manager = daemon.ctx.manager();
    assert!(manager.is_orphaned(KEYED).await.unwrap());
    assert!(manager.reap_orphan(KEYED, "unadopted").await.unwrap());
    let meta = FsStore::open(&state_dir).unwrap().read_meta(KEYED).unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    assert_eq!(turns_started(&state_dir, KEYED), 2);
}

/// Starts a daemon whose adapter for `outdated` alone has a raised
/// minimum and the others none, over a state where `s2` on codex and
/// [`KEYED`] on claude have a retry pending. Returns the sessions adopted
/// and the warnings logged.
async fn start_two_retries(outdated: &str) -> (Vec<String>, Vec<String>) {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let store = FsStore::open(&state_dir).unwrap();
    let keyed = store.read_meta(KEYED).unwrap().agents["a1"].retry.clone();
    edit_meta(&state_dir, "s2", |meta| {
        meta.state = SessionState::Running;
        let root = meta.agents.get_mut("a1").unwrap();
        root.status = None;
        root.retry = keyed;
    });
    let engines = raised(&state_dir).into_iter().zip(ENGINE_SESSIONS).map(
        |(raised, (_, engine, version))| {
            if engine == outdated {
                raised
            } else {
                Pinned::new(engine, None, version)
            }
        },
    );
    let setup = Setup {
        engines: engines.collect(),
        ..Setup::default()
    };
    let log = dir.path().join("log");
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(Arc::new(fs::File::create(&log).unwrap()))
        .finish();
    let logged = tracing::subscriber::set_default(subscriber);
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    drop(logged);
    let log = fs::read_to_string(log).unwrap();
    (
        daemon.adopted.clone(),
        log.lines().map(str::to_owned).collect(),
    )
}

/// Set in the process that runs a test alone.
const ALONE: &str = "CTX_TEST_ALONE";

#[tokio::test]
async fn a_start_skips_the_retry_of_an_old_pin_session_with_one_warning() {
    if std::env::var_os(ALONE).is_none() {
        // Whether anything listens to a log line is cached for the whole
        // process by the first thread to reach it, and other tests reach
        // this one with no subscriber.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("a_start_skips_the_retry_of_an_old_pin_session_with_one_warning")
            .arg("--exact")
            .env(ALONE, "1")
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && printed.contains("1 passed"),
            "{printed}"
        );
        return;
    }
    for (engine, skipped, adopted) in [("claude", KEYED, "s2"), ("codex", "s2", KEYED)] {
        let (started, warnings) = start_two_retries(engine).await;
        assert_eq!(started, [adopted]);
        let [warning] = &warnings[..] else {
            panic!("one warning: {warnings:?}");
        };
        assert!(warning.contains(&refusal(skipped)), "{warning}");
    }
}

#[tokio::test]
async fn a_fork_keeps_a_supported_pin_and_stays_native() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    let (parent, _, old) = ENGINE_SESSIONS[0];
    cache_binary(&state_dir, "claude", old);
    cache_binary(&state_dir, "codex", "1.0.0");
    let claude = Pinned::new("claude", Some("2.1.286"), "3.1.0");
    let setup = Setup {
        engines: vec![
            Arc::clone(&claude),
            Pinned::new("codex", Some("1.0.0"), "1.0.0"),
        ],
        ..Setup::default()
    };
    // The parent holds an old pin of an engine it does not profile; its
    // fork, one of an engine it profiles and never ran on.
    edit_meta(&state_dir, parent, |meta| {
        meta.pins.insert("codex".into(), "0.159.3".into());
    });
    edit_meta(&state_dir, FORK, |meta| {
        let config = &mut meta.config;
        config.profiles.insert("codex".into(), "default".into());
        meta.pins.insert("codex".into(), "0.159.3".into());
    });
    hold_retry(&state_dir);
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let store = FsStore::open(&state_dir).unwrap();
    let mut host = client(&daemon, None).await;

    let mut adding = fork(parent);
    if let Request::SessionFork(fork) = &mut adding {
        fork.profiles.insert("codex".into(), "default".into());
    }
    let forked: SessionForkOk = payload(request(&mut host, &adding).await);
    assert_eq!(forked.mechanism, ForkMechanism::Native);
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(
        (&*meta.pins["claude"], &*meta.pins["codex"]),
        (old, "1.0.0")
    );
    let turn = run_turn(&mut host, &state_dir, &forked.session, &claude).await;
    assert_eq!(
        turn.engine_session.as_ref(),
        store.read_meta(parent).unwrap().agents["a1"]
            .engine_sessions
            .get("claude")
    );
    assert_eq!(turn.prompt, "go on");

    // One replaced pin carries the whole fork, and only that pin moves.
    let forked: SessionForkOk = payload(request(&mut host, &fork(FORK)).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(
        (&*meta.pins["claude"], &*meta.pins["codex"]),
        (old, "1.0.0")
    );
    assert!(meta.agents["a1"].engine_sessions.is_empty());
    let turn = run_turn(&mut host, &state_dir, &forked.session, &claude).await;
    assert_eq!(turn.engine_session, None);
    assert!(turn.prompt.contains(CARRIED), "{}", turn.prompt);
}

#[tokio::test]
async fn only_the_pins_of_profiled_engines_count() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    cache_binary(&state_dir, "claude", "2.1.286");
    cache_binary(&state_dir, "codex", "0.159.3");
    cache_binary(&state_dir, "claude", "3.1.0");
    // No pin at all, an old one under a session that never ran on the
    // engine, and an old one of an engine that is not profiled.
    edit_meta(&state_dir, "s1", |meta| meta.pins.clear());
    edit_meta(&state_dir, "s4", |meta| {
        let config = &mut meta.config;
        config.profiles.insert("claude".into(), "default".into());
        meta.pins.insert("claude".into(), "2.1.286".into());
    });
    edit_meta(&state_dir, "s2", |meta| {
        meta.pins.insert("claude".into(), "2.1.286".into());
    });
    let codex = Pinned::new("codex", Some("0.159.3"), "0.159.3");
    let claude = Pinned::new("claude", Some("3.0.0"), "3.1.0");
    let setup = Setup {
        engines: vec![Arc::clone(&claude), Arc::clone(&codex)],
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let mut host = client(&daemon, None).await;

    for (sid, version) in [("s1", "unknown"), ("s4", "2.1.286")] {
        let expected = refusal_naming(sid, "claude", version, "3.0.0");
        assert_refused(request(&mut host, &send(sid, false)).await, &expected);
    }
    let turn = run_turn(&mut host, &state_dir, "s2", &codex).await;
    assert_eq!(turn.prompt, "go on");

    let forked: SessionForkOk = payload(request(&mut host, &fork("s1")).await);
    assert_eq!(forked.mechanism, ForkMechanism::Carry);
    let store = FsStore::open(&state_dir).unwrap();
    let meta = store.read_meta(&forked.session).unwrap();
    assert_eq!(meta.pins["claude"], "3.1.0");
}

#[tokio::test]
async fn a_build_refuses_an_engine_version_below_the_minimum() {
    let dir = TempDir::new().unwrap();
    let driver = Arc::new(FakeDriver::new());
    for version in ["2.9.9", "3.0", "3.0.1-rc1", "", "latest"] {
        let engine = Pinned::new("claude", Some("3.0.1"), version);
        let Err(CtxError::Config { detail }) = build(dir.path(), &driver, &[engine], None).await
        else {
            panic!("version {version:?} was not refused");
        };
        assert_eq!(
            detail,
            format!("[engines.claude] version is {version}; this ctx supports 3.0.1 and later")
        );
    }
    for version in ["3.0.1", "3.0.10", "3.1", "4"] {
        let engine = Pinned::new("claude", Some("3.0.1"), version);
        build(dir.path(), &driver, &[engine], None).await.unwrap();
    }
}

/// Has an idle session run `engine` under another profile, which gets a key.
async fn switch_profile(daemon: &Daemon, sid: &str, engine: &Pinned, profile: &str) {
    let id = engine.id();
    let env = ProfileEnv {
        kind: ProfileKind::Env,
        env: BTreeMap::from([(engine.required_auth_keys()[0].to_owned(), "key".to_owned())]),
    };
    let registry = daemon.ctx.registry();
    profiles::save_env(&registry.scope().state_dir, id.as_str(), profile, &env).unwrap();
    let switch = Request::SessionSetProfile(SessionSetProfile {
        session: sid.to_owned(),
        engine: id.as_str().to_owned(),
        profile: profile.to_owned(),
    });
    let mut host = client(daemon, None).await;
    let switched = request(&mut host, &switch).await;
    assert!(switched.ok, "{switched:?}");
}

/// A profile made by the previous release lacks the links its engine has had
/// since. The first container that mounts it plants them. Has each stored
/// session run a turn on such a profile: its own, or one it is switched to.
async fn a_container_mounts_a_profile_with_all_its_links(switched: bool) {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let profile = if switched { "second" } else { "default" };
    let mut engines = Vec::new();
    for (_, engine, version) in ENGINE_SESSIONS {
        cache_binary(&state_dir, engine, version);
        engines.push(Pinned::new(engine, None, version));
        let profiles = state_dir.join("profiles").join(engine);
        let mut planted = BTreeMap::new();
        links(
            &profiles.join("default"),
            &profiles.join("default"),
            &mut planted,
        );
        for (link, target) in planted {
            let link = profiles.join("second").join(link);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(target, link).unwrap();
        }
    }
    let setup = Setup {
        engines: engines.clone(),
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let mut host = client(&daemon, None).await;

    let mut lacking = 0;
    for ((sid, engine, _), adapter) in ENGINE_SESSIONS.into_iter().zip(&engines) {
        let profile_dir = state_dir.join("profiles").join(engine).join(profile);
        let planted = || {
            let mut planted = BTreeMap::new();
            links(&profile_dir, &profile_dir, &mut planted);
            planted
        };
        let entries = adapter.shadow_entries();
        lacking += entries.len() - planted().len();
        if switched {
            switch_profile(&daemon, sid, adapter, profile).await;
        }
        run_turn(&mut host, &state_dir, sid, adapter).await;
        {
            let created = daemon.driver.created.lock().unwrap();
            let mounts = &created.last().unwrap().mounts;
            assert!(mounts.iter().any(|mount| mount.host == profile_dir));
        }
        let expected: BTreeMap<PathBuf, PathBuf> = entries
            .iter()
            .map(|entry| {
                let target = Path::new("/ctx/engine").join(engine).join(entry.name);
                (PathBuf::from(entry.name), target)
            })
            .collect();
        assert_eq!(planted(), expected, "{engine}/{profile}");
    }
    assert_eq!(lacking, 10, "the links the release state lacks");
}

#[tokio::test]
async fn a_stored_session_mounts_its_old_profile_with_all_its_links() {
    a_container_mounts_a_profile_with_all_its_links(false).await;
}

#[tokio::test]
async fn a_switch_mounts_an_old_profile_with_all_its_links() {
    a_container_mounts_a_profile_with_all_its_links(true).await;
}

/// A profile whose shadow path holds real files is not mounted, and the
/// failed turn names the path.
#[tokio::test]
async fn a_switch_to_an_occupied_profile_runs_no_turn_and_names_the_path() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let (sid, engine, version) = ENGINE_SESSIONS[0];
    cache_binary(&state_dir, engine, version);
    let occupied = state_dir.join("profiles/claude/limited/plans");
    fs::create_dir(&occupied).unwrap();
    let claude = Pinned::new(engine, None, version);
    let setup = Setup {
        engines: vec![Arc::clone(&claude)],
        ..Setup::default()
    };
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let mut host = client(&daemon, None).await;
    switch_profile(&daemon, sid, &claude, "limited").await;
    assert!(request(&mut host, &send(sid, false)).await.ok);

    let store = FsStore::open(&state_dir).unwrap();
    let expected = format!("{} does not fit the shadow-home layout", occupied.display());
    common_fake::wait_until(&store, sid, |events| {
        events
            .iter()
            .any(|event| format!("{event:?}").contains(&expected))
    })
    .await;
    assert!(daemon.driver.created.lock().unwrap().is_empty());
    assert!(occupied.is_dir());
}

/// The sandbox can put a link to a host file where the engine keeps its
/// transcript. The file it names reaches neither the anchor of the turn nor
/// a fork.
#[tokio::test]
async fn a_link_at_the_transcript_path_leaks_no_host_file_into_a_fork() {
    const SECRET: &str = "a host file the sandbox cannot read\n";
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    materialize(&state_dir);
    hold_retry(&state_dir);
    let (sid, engine, version) = ENGINE_SESSIONS[0];
    cache_binary(&state_dir, engine, version);
    let claude = Pinned::new(engine, None, version);
    let setup = Setup {
        engines: vec![Arc::clone(&claude)],
        ..Setup::default()
    };
    let store = FsStore::open(&state_dir).unwrap();
    let anchors = || store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
    let stored = anchors().pop().unwrap();
    let transcript = store
        .engine_state_dir(sid, engine)
        .unwrap()
        .join(stored.path.unwrap());
    let secret = dir.path().join("secret");
    fs::write(&secret, SECRET).unwrap();
    let daemon = start_with(&state_dir, dir.path().join("ctx.sock"), setup).await;
    let mut host = client(&daemon, None).await;

    // The file itself, and then the directory it is in.
    let parent = transcript.parent().unwrap();
    for linked_dir in [false, true] {
        if linked_dir {
            let outside = dir.path().join("outside");
            fs::create_dir(&outside).unwrap();
            fs::rename(&secret, outside.join(transcript.file_name().unwrap())).unwrap();
            fs::remove_dir_all(parent).unwrap();
            std::os::unix::fs::symlink(&outside, parent).unwrap();
        } else {
            fs::remove_file(&transcript).unwrap();
            std::os::unix::fs::symlink(&secret, &transcript).unwrap();
        }
        assert_eq!(fs::read_to_string(&transcript).unwrap(), SECRET);
        let settled = anchors().len();
        run_turn(&mut host, &state_dir, sid, &claude).await;
        for _ in 0..2000 {
            if anchors().len() > settled {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let anchor = anchors().pop().unwrap();
        assert_eq!(anchors().len(), settled + 1);
        assert_eq!((anchor.bytes, anchor.sha256), (None, None), "{linked_dir}");

        let forked: SessionForkOk = payload(request(&mut host, &fork(sid)).await);
        assert_eq!(forked.mechanism, ForkMechanism::Carry, "{linked_dir}");
        let session_dir = state_dir.join("sessions").join(&forked.session);
        for (path, bytes) in tree(&session_dir) {
            let bytes = bytes.unwrap_or_default();
            let found = bytes.windows(SECRET.len()).any(|w| w == SECRET.as_bytes());
            assert!(!found, "{linked_dir}: {}", path.display());
        }
    }
}
