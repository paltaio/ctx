//! The crate embedding surface: [`Ctx`] assembles the same core the wire
//! server fronts, [`Session`] handles drive one session, and
//! [`EventStream`] delivers its typed events gaplessly.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::OnceCell;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::config::{Config, DangerousCommands, EgressConfig, SandboxConfig, SessionDefaults};
use crate::egress::proxy::{EgressProxy, ProxyError};
use crate::engine::antigravity::{AntigravityEngine, AntigravitySettings};
use crate::engine::claude::{ClaudeEngine, ClaudeSettings, USAGE_WINDOW};
use crate::engine::codex::{CodexEngine, CodexSettings};
use crate::engine::grok::GrokEngine;
use crate::engine::opencode::{OpencodeEngine, OpencodeSettings};
use crate::engine::{
    Engine, EngineError, LoginEnv, ModelInfo, UsageInfo, outdated_pin, unsupported,
};
use crate::fork::{self, ForkError};
use crate::harness::{AnswerError, HarnessConfig, HarnessError, HarnessServer};
use crate::image::cache::{BinaryCache, FetchError, resolved_pins};
use crate::kits;
use crate::profiles::{self, ProfileEnv, ProfileError, ProfileKind, ShadowMap};
use crate::remote::{self, RemoteError};
use crate::sandbox::{
    BindMount, DeploymentScope, DockerDriver, SandboxDriver, SandboxError, SandboxId, SandboxInfo,
    SandboxRegistry, SandboxSpec, digest12,
};
use crate::server::{EventHub, SHUTDOWN_GRACE, Subscription};
use crate::session::{
    ForkSeed, KILLED_BY_CALLER, ManagerConfig, SessionError, SessionManager, SessionSandboxRunner,
};
use crate::store::{FsStore, SessionMeta, Store, StoreError};
use crate::wire::{
    ErrorCode, Event, EventFrame, ForkMechanism, Log, SessionCreate, SessionFork, SessionState,
    ToolSpec, error_chain,
};

/// How long the lookup of a session's container may take. The removal of
/// one has the same limit.
const LOOKUP_WAIT: Duration = Duration::from_secs(15);

/// One look at this deployment's containers, taken by the first who needs
/// it and shared by the kills of one request; a failure as its text.
type Containers = OnceCell<Result<Vec<SandboxInfo>, String>>;

/// The owner name crate-registered callback tools are held under in the
/// harness tool registry.
const CRATE_TOOL_OWNER: &str = "crate";

/// A failure in the crate embedding surface.
#[derive(Debug, thiserror::Error)]
pub enum CtxError {
    #[error("invalid config: {detail}")]
    Config { detail: String },
    #[error("store failed")]
    Store(#[from] StoreError),
    #[error("session operation failed")]
    Session(#[from] SessionError),
    #[error("sandbox operation failed")]
    Sandbox(#[from] SandboxError),
    #[error("harness failed")]
    Harness(#[from] HarnessError),
    #[error("egress proxy failed")]
    Proxy(#[from] ProxyError),
    #[error("profile setup failed")]
    Profile(#[from] ProfileError),
    #[error("key registry failed")]
    Remote(#[from] RemoteError),
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error(transparent)]
    Answer(#[from] AnswerError),
    #[error(transparent)]
    Fork(#[from] ForkError),
    #[error("blocking task failed")]
    Task,
}

/// What a session is created from: the wire `session.create` data under
/// its embedding-surface name. Caps and policies left entirely `None`
/// are filled from the configured defaults by [`Ctx::create_session`];
/// a `Some` struct is taken whole, with no per-field merge into the
/// defaults.
pub type SessionSpec = SessionCreate;

/// What a fork is created from: the wire `session.fork` data under its
/// embedding-surface name.
pub type ForkSpec = SessionFork;

/// A created fork: the new session's handle plus the resolution the
/// `session.fork` response reports.
pub struct Fork {
    pub session: Session,
    /// The resolved conversation-boundary seq in the parent's log.
    pub seq: u64,
    /// The path the fork took, decided at fork time.
    pub mechanism: ForkMechanism,
    /// The engine the fork starts on.
    pub engine: String,
    /// The model the fork starts on.
    pub model: String,
}

/// One callback handler's boxed future.
type ToolFuture = Pin<Box<dyn Future<Output = Result<Value, String>> + Send>>;

/// A crate-registered callback tool handler.
type ToolHandler = Arc<dyn Fn(Value) -> ToolFuture + Send + Sync>;

/// Crate-registered callback handlers, keyed by session and tool name.
/// Shared with the dispatcher tasks, which must not keep the whole core
/// alive.
type HandlerMap = Mutex<HashMap<(String, String), ToolHandler>>;

/// Builds a [`Ctx`]; see [`Ctx::builder`].
pub struct CtxBuilder {
    config: Config,
    engines: Vec<Arc<dyn Engine>>,
    driver: Option<Arc<dyn SandboxDriver>>,
    store: Option<Arc<dyn Store>>,
}

impl CtxBuilder {
    /// Sets the configuration the core is assembled from.
    #[must_use]
    pub fn config(mut self, config: Config) -> Self {
        self.config = config;
        self
    }

    /// Registers an engine adapter in addition to the built-in ones.
    #[must_use]
    pub fn engine(mut self, engine: Arc<dyn Engine>) -> Self {
        self.engines.push(engine);
        self
    }

    /// Substitutes the sandbox driver; without one the Docker driver from
    /// the `[sandbox]` config is used.
    #[must_use]
    pub fn driver(mut self, driver: Arc<dyn SandboxDriver>) -> Self {
        self.driver = Some(driver);
        self
    }

    /// Substitutes the session store; without one an [`FsStore`] under the
    /// config's `state_dir` is opened.
    #[must_use]
    pub fn store(mut self, store: Arc<dyn Store>) -> Self {
        self.store = Some(store);
        self
    }

    /// Assembles the core: the store under the state directory, the event
    /// hub, the session manager over the sandbox driver (with the lazy
    /// sandbox provisioner installed), the harness server, and the egress
    /// proxy.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty `state_dir`, an invalid
    /// `egress.extra_allow` entry, an invalid
    /// `[engines.<id>.settings]` entry, a `dangerous_commands` mode the
    /// engine does not support, an engine version below the adapter's
    /// [`Engine::min_version`], an unusable Docker endpoint, or a state
    /// directory that cannot be opened.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear assembly; splitting scatters the wiring"
    )]
    pub async fn build(self) -> Result<Ctx, CtxError> {
        let Config {
            state_dir,
            sandbox,
            engines: engine_configs,
            defaults,
            egress,
            // The loop table configures the `ctx loop` driver, not the
            // core.
            r#loop: _,
            // The daemon table configures `ctx serve` at start (wholesale
            // reattach and the orphan-TTL backstop), not the core.
            daemon: _,
            // The remote table configures `ctx serve`'s WS listener, not
            // the core.
            remote: _,
        } = self.config;
        if state_dir.as_os_str().is_empty() {
            return Err(CtxError::Config {
                detail: "state_dir is not set".to_owned(),
            });
        }
        validate_egress_config(&egress)?;
        let store: Arc<dyn Store> = if let Some(store) = self.store {
            store
        } else {
            open_fs_store(state_dir.clone()).await?
        };
        let remote = open_registry(state_dir.clone()).await?;
        let hub = Arc::new(EventHub::default());
        let driver = match self.driver {
            Some(driver) => driver,
            None if sandbox.docker_host.is_empty() => Arc::new(DockerDriver::connect()?),
            None => Arc::new(DockerDriver::connect_host(&sandbox.docker_host)?),
        };
        let scope = resolve_scope(&state_dir).await?;
        let registry = Arc::new(SandboxRegistry::new(Arc::clone(&driver), scope.clone()));
        let pins = resolved_pins(&engine_configs);
        let binaries = Arc::new(BinaryCache::new(&state_dir));
        let proxy = Arc::new(EgressProxy::new());
        let cancel = CancellationToken::new();
        let stop_commands = cancel.child_token();
        let commands = TaskTracker::new();
        // An engine without a pinned binary gets no wiring, and its login
        // stays unsupported.
        let login_env = |engine: &str| {
            Some(LoginEnv {
                driver: Arc::clone(&driver),
                image: sandbox.image.clone(),
                binaries: Arc::clone(&binaries),
                version: pins.get(engine)?.clone(),
                proxy: Arc::clone(&proxy),
                state_dir: scope.state_dir.clone(),
                state_dir_digest: scope.digest.clone(),
                cancel: stop_commands.clone(),
                tasks: commands.clone(),
            })
        };
        let claude = build_claude(&engine_configs, login_env("claude"))?;
        let mut engines: Vec<Arc<dyn Engine>> = vec![
            Arc::clone(&claude) as Arc<dyn Engine>,
            build_codex(&engine_configs, login_env("codex"))?,
            build_opencode(&engine_configs)?,
            build_grok(&engine_configs, login_env("grok"))?,
            build_antigravity(&engine_configs, login_env("antigravity"))?,
        ];
        engines.extend(self.engines);
        validate_versions(&pins, &engines)?;
        let DangerousModes {
            guarded: guarded_engines,
            ask: ask_engines,
        } = validate_dangerous_commands(&engine_configs, &engines)?;
        for id in &guarded_engines {
            tracing::warn!(
                engine = %id,
                "dangerous_commands = \"guard\" is experimental"
            );
        }
        let manager_config = ManagerConfig {
            default_models: engine_configs
                .iter()
                .filter_map(|(id, e)| e.default_model.clone().map(|model| (id.clone(), model)))
                .collect(),
            egress_mode: egress.mode,
            egress_extra: egress.extra_allow,
            egress_deny: egress.deny,
            pins: pins.clone(),
            helpers_mounted: sandbox.helpers_dir.is_some(),
            state_dir: state_dir.clone(),
            guarded_engines,
            ask_engines,
            keys: Some(Arc::clone(&remote)),
            ..ManagerConfig::default()
        };
        let manager = Arc::new(SessionManager::new(
            Arc::clone(&store),
            Arc::clone(&hub),
            Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
            manager_config,
        ));
        for engine in engines {
            manager.register_engine(engine);
        }
        install_binary_ensurer(&manager, &binaries, &store, &hub);
        install_egress_refresher(&manager, &proxy);
        install_provisioner(
            &registry, &manager, &driver, &store, &hub, &binaries, &sandbox, &scope,
        );
        let harness = Arc::new(HarnessServer::new(
            Arc::clone(&manager),
            Arc::clone(&store),
            HarnessConfig::default(),
        ));
        let tasks = TaskTracker::new();
        tasks.spawn(poll_usage(claude, state_dir.clone(), cancel.clone()));
        Ok(Ctx {
            inner: Arc::new(Inner {
                state_dir,
                sandbox,
                pins,
                binaries,
                store,
                remote,
                hub,
                manager,
                registry,
                harness,
                proxy,
                defaults,
                handlers: Arc::new(Mutex::new(HashMap::new())),
                dispatchers: Mutex::new(HashMap::new()),
                cancel,
                tasks,
                stop_commands,
                commands,
            }),
        })
    }
}

/// Rejects malformed `[egress]` config entries: `extra_allow` takes the
/// allow grammar, `deny` the deny grammar.
fn validate_egress_config(egress: &EgressConfig) -> Result<(), CtxError> {
    for entry in &egress.extra_allow {
        if let Err(detail) = crate::egress::validate_allow_entry(entry) {
            return Err(CtxError::Config {
                detail: format!("invalid egress.extra_allow: {detail}"),
            });
        }
    }
    for entry in &egress.deny {
        if let Err(detail) = crate::egress::validate_deny_entry(entry) {
            return Err(CtxError::Config {
                detail: format!("invalid egress.deny: {detail}"),
            });
        }
    }
    Ok(())
}

/// The engines running under each non-default `dangerous_commands`
/// mode.
struct DangerousModes {
    guarded: BTreeSet<String>,
    ask: BTreeSet<String>,
}

/// Refuses a `dangerous_commands` mode the engine does not support and
/// returns the engines running under the guard and the ask mode. Every
/// engine supports `engine`; `guard` and `ask` only an engine whose
/// adapter, the last one registered under its id, declares the mode
/// verified.
fn validate_dangerous_commands(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
    engines: &[Arc<dyn Engine>],
) -> Result<DangerousModes, CtxError> {
    let mut modes = DangerousModes {
        guarded: BTreeSet::new(),
        ask: BTreeSet::new(),
    };
    for (id, config) in engine_configs {
        let adapter = engines
            .iter()
            .rev()
            .find(|engine| engine.id().as_str() == id);
        let supported = match config.dangerous_commands {
            DangerousCommands::Engine => true,
            DangerousCommands::Ask => adapter.is_some_and(|engine| engine.ask_verified()),
            DangerousCommands::Guard => adapter.is_some_and(|engine| engine.guard_verified()),
        };
        if !supported {
            return Err(CtxError::Config {
                detail: format!(
                    "[engines.{id}] dangerous_commands = {:?} is not supported on {id}",
                    config.dangerous_commands.as_str()
                ),
            });
        }
        match config.dangerous_commands {
            DangerousCommands::Engine => {}
            DangerousCommands::Ask => {
                modes.ask.insert(id.clone());
            }
            DangerousCommands::Guard => {
                modes.guarded.insert(id.clone());
            }
        }
    }
    Ok(modes)
}

/// Refuses an engine pinned below what its adapter, the last one
/// registered under its id, supports: no session could run on it.
fn validate_versions(
    pins: &BTreeMap<String, String>,
    engines: &[Arc<dyn Engine>],
) -> Result<(), CtxError> {
    let adapters: BTreeMap<String, &Arc<dyn Engine>> = engines
        .iter()
        .map(|engine| (engine.id().as_str().to_owned(), engine))
        .collect();
    for (id, engine) in adapters {
        if let Some((version, min)) = outdated_pin(engine.as_ref(), pins) {
            return Err(CtxError::Config {
                detail: format!(
                    "[engines.{id}] version is {version}; this ctx supports {min} and later"
                ),
            });
        }
    }
    Ok(())
}

/// Assembles the claude adapter from config: the window settings, the
/// engine-native settings surface, and the login wiring when one is
/// built.
///
/// # Errors
///
/// Returns [`CtxError::Config`] for an invalid
/// `[engines.claude.settings]` entry.
fn build_claude(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
    login: Option<LoginEnv>,
) -> Result<Arc<ClaudeEngine>, CtxError> {
    let engine_config = engine_configs.get("claude");
    let windows = engine_config.map(|e| e.windows.clone()).unwrap_or_default();
    let mut claude = ClaudeEngine::with_windows(windows);
    if let Some(window) = engine_config.and_then(|e| e.default_window) {
        claude = claude.with_default_window(window);
    }
    if let Some(settings) = engine_config.map(|e| &e.settings) {
        let settings =
            ClaudeSettings::from_config(settings).map_err(|detail| CtxError::Config { detail })?;
        claude = claude.with_settings(settings);
    }
    if let Some(env) = login {
        claude = claude.with_login(env);
    }
    Ok(Arc::new(claude))
}

/// Assembles the codex adapter from config: the engine-native settings
/// surface, and the login wiring when one is built.
///
/// # Errors
///
/// Returns [`CtxError::Config`] for an invalid
/// `[engines.codex.settings]` entry.
fn build_codex(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
    login: Option<LoginEnv>,
) -> Result<Arc<dyn Engine>, CtxError> {
    let mut codex = CodexEngine::new();
    if let Some(settings) = engine_configs.get("codex").map(|e| &e.settings) {
        let settings =
            CodexSettings::from_config(settings).map_err(|detail| CtxError::Config { detail })?;
        codex = codex.with_settings(settings);
    }
    if let Some(env) = login {
        codex = codex.with_login(env);
    }
    Ok(Arc::new(codex))
}

/// Assembles the grok adapter: the login wiring when one is built.
/// grok has no engine-native settings surface; its `default_model` and
/// `version` config keys are consumed by the generic machinery.
///
/// # Errors
///
/// Returns [`CtxError::Config`] for any `[engines.grok.settings]` key.
fn build_grok(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
    login: Option<LoginEnv>,
) -> Result<Arc<dyn Engine>, CtxError> {
    if let Some(engine_config) = engine_configs.get("grok")
        && let Some(key) = engine_config.settings.set_keys().first()
    {
        return Err(CtxError::Config {
            detail: format!("[engines.grok.settings] key {key:?} is not a grok settings key"),
        });
    }
    let mut grok = GrokEngine::new();
    if let Some(env) = login {
        grok = grok.with_login(env);
    }
    Ok(Arc::new(grok))
}

/// Assembles the antigravity adapter from config: the engine-native
/// settings surface, and the login wiring when one is built.
///
/// # Errors
///
/// Returns [`CtxError::Config`] for an invalid
/// `[engines.antigravity.settings]` entry.
fn build_antigravity(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
    login: Option<LoginEnv>,
) -> Result<Arc<dyn Engine>, CtxError> {
    let mut antigravity = AntigravityEngine::new();
    if let Some(settings) = engine_configs.get("antigravity").map(|e| &e.settings) {
        let settings = AntigravitySettings::from_config(settings)
            .map_err(|detail| CtxError::Config { detail })?;
        antigravity = antigravity.with_settings(settings);
    }
    if let Some(env) = login {
        antigravity = antigravity.with_login(env);
    }
    Ok(Arc::new(antigravity))
}

/// Assembles the opencode adapter from config: the window settings and
/// the engine-native settings surface. opencode has no login flow at
/// its pin, so no login wiring exists to build.
///
/// # Errors
///
/// Returns [`CtxError::Config`] for an invalid
/// `[engines.opencode.settings]` entry.
fn build_opencode(
    engine_configs: &BTreeMap<String, crate::config::EngineConfig>,
) -> Result<Arc<dyn Engine>, CtxError> {
    let engine_config = engine_configs.get("opencode");
    let windows = engine_config.map(|e| e.windows.clone()).unwrap_or_default();
    let mut engine = OpencodeEngine::with_windows(windows);
    if let Some(window) = engine_config.and_then(|e| e.default_window) {
        engine = engine.with_default_window(window);
    }
    if let Some(settings) = engine_config.map(|e| &e.settings) {
        let settings = OpencodeSettings::from_config(settings)
            .map_err(|detail| CtxError::Config { detail })?;
        engine = engine.with_settings(settings);
    }
    Ok(Arc::new(engine))
}

/// Refreshes every claude profile's usage on a rolling schedule: one
/// request every `USAGE_WINDOW / N` (N = profile count), so each profile
/// is refreshed once per window and requests never bunch regardless of N.
/// A profile without credentials fails locally with no network call and
/// is skipped over. Errors never end the loop; a rate-limited profile
/// keeps its last cached reading, and one whose last attempt failed
/// within the window is not re-fetched.
async fn poll_usage(claude: Arc<ClaudeEngine>, state_dir: PathBuf, cancel: CancellationToken) {
    loop {
        let profiles = {
            let dir = state_dir.clone();
            match tokio::task::spawn_blocking(move || profiles::list(&dir, Some("claude"))).await {
                Ok(Ok(list)) => list,
                _ => Vec::new(),
            }
        };
        if profiles.is_empty() {
            tokio::select! {
                () = cancel.cancelled() => return,
                () = tokio::time::sleep(USAGE_WINDOW) => continue,
            }
        }
        let n = u32::try_from(profiles.len()).unwrap_or(u32::MAX);
        let tick = USAGE_WINDOW / n;
        for (engine, name) in profiles {
            tokio::select! {
                () = cancel.cancelled() => return,
                () = tokio::time::sleep(tick) => {}
            }
            let Ok(profile) = profiles::profile(&state_dir, &engine, &name) else {
                continue;
            };
            if let Err(error) = claude.refresh_usage(&profile).await {
                tracing::debug!(%name, error = %error, "usage refresh failed");
            }
        }
    }
}

/// Resolves the deployment scope of a state directory off the runtime.
async fn resolve_scope(state_dir: &Path) -> Result<DeploymentScope, CtxError> {
    let dir = state_dir.to_owned();
    tokio::task::spawn_blocking(move || DeploymentScope::resolve(&dir))
        .await
        .map_err(|_| CtxError::Task)
}

/// Opens the filesystem store under a state directory off the runtime.
async fn open_fs_store(dir: PathBuf) -> Result<Arc<dyn Store>, CtxError> {
    let store = tokio::task::spawn_blocking(move || FsStore::open(&dir))
        .await
        .map_err(|_| CtxError::Task)??;
    Ok(Arc::new(store))
}

/// Opens the remote-access key registry under a state directory off the
/// runtime.
async fn open_registry(dir: PathBuf) -> Result<Arc<remote::Registry>, CtxError> {
    let registry = tokio::task::spawn_blocking(move || remote::Registry::open(&dir))
        .await
        .map_err(|_| CtxError::Task)??;
    Ok(Arc::new(registry))
}

/// Installs the create-time binary ensurer: session creation blocks here
/// until each pinned engine binary is in the host cache, with fetch
/// progress persisted as `log` events on the session's stream.
fn install_binary_ensurer(
    manager: &SessionManager,
    binaries: &Arc<BinaryCache>,
    store: &Arc<dyn Store>,
    hub: &Arc<EventHub>,
) {
    let binaries = Arc::clone(binaries);
    let store = Arc::clone(store);
    let hub = Arc::clone(hub);
    manager.set_binary_ensurer(Box::new(move |sid, engine, version| {
        let binaries = Arc::clone(&binaries);
        let store = Arc::clone(&store);
        let hub = Arc::clone(&hub);
        let sid = sid.to_owned();
        let engine = engine.to_owned();
        let version = version.to_owned();
        Box::pin(async move {
            ensure_binary(&binaries, &store, &hub, &sid, &engine, &version)
                .await
                .map(|_| ())
                .map_err(SessionError::BinaryFetch)
        })
    }));
}

/// Installs the egress-refresh hook: when a session task reports its
/// admissions changed (an applied profile switch), the recomposed
/// policy is swapped into the session's serving proxy.
fn install_egress_refresher(manager: &Arc<SessionManager>, proxy: &Arc<EgressProxy>) {
    let weak = Arc::downgrade(manager);
    let proxy = Arc::clone(proxy);
    manager.set_egress_refresher(Box::new(move |sid| {
        let Some(manager) = weak.upgrade() else {
            return;
        };
        let proxy = Arc::clone(&proxy);
        let sid = sid.to_owned();
        // Spawned: the caller is the session task itself, and the
        // policy read queries that task.
        tokio::spawn(async move {
            match manager.egress_policy(&sid).await {
                Ok(policy) => proxy.update_policy(&sid, policy),
                Err(e) => tracing::warn!(sid, error = %e, "egress policy refresh failed"),
            }
        });
    }));
}

/// Ensures one engine binary is cached, streaming fetch progress onto
/// the session's persisted event log.
async fn ensure_binary(
    binaries: &BinaryCache,
    store: &Arc<dyn Store>,
    hub: &Arc<EventHub>,
    sid: &str,
    engine: &str,
    version: &str,
) -> Result<PathBuf, FetchError> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let pump = {
        let store = Arc::clone(store);
        let hub = Arc::clone(hub);
        let sid = sid.to_owned();
        tokio::spawn(async move {
            while let Some(message) = rx.recv().await {
                let event = Event::Log(Log {
                    level: "info".to_owned(),
                    message,
                });
                let appended = {
                    let store = Arc::clone(&store);
                    let sid = sid.clone();
                    tokio::task::spawn_blocking(move || store.append_event(&sid, &event)).await
                };
                match appended {
                    Ok(Ok(frame)) => hub.publish(&frame),
                    Ok(Err(e)) => tracing::warn!(sid, error = %e, "fetch progress not logged"),
                    Err(_) => tracing::warn!(sid, "fetch progress task failed"),
                }
            }
        })
    };
    let result = binaries
        .ensure(engine, version, move |message| {
            let _ = tx.send(message);
        })
        .await;
    // The progress sender is consumed by the closure above; its drop
    // ends the pump, whose queued events flush before we return.
    let _ = pump.await;
    result
}

/// Materializes each profile, given by engine, with the shadow links of its
/// engine. One whose engine has no entry gets none.
fn ensure_all(
    state_dir: &Path,
    shadow: &ShadowMap,
    profiles: &BTreeMap<String, String>,
) -> Result<(), ProfileError> {
    for (engine, name) in profiles {
        let entries = shadow.get(engine).copied().unwrap_or_default();
        profiles::ensure(state_dir, engine, name, entries)?;
    }
    Ok(())
}

/// Installs the lazy sandbox provisioner: a turn that needs a container
/// and finds none bound gets one created from the session's stored
/// profiles, its recorded engine-binary pins, and the `[sandbox]`
/// config.
#[expect(
    clippy::too_many_arguments,
    reason = "everything a container is made from, handed over once"
)]
fn install_provisioner(
    registry: &SandboxRegistry,
    manager: &Arc<SessionManager>,
    driver: &Arc<dyn SandboxDriver>,
    store: &Arc<dyn Store>,
    hub: &Arc<EventHub>,
    binaries: &Arc<BinaryCache>,
    sandbox: &SandboxConfig,
    scope: &DeploymentScope,
) {
    // The manager owns the registry this closure goes into.
    let manager = Arc::downgrade(manager);
    let driver = Arc::clone(driver);
    let store = Arc::clone(store);
    let hub = Arc::clone(hub);
    let binaries = Arc::clone(binaries);
    let sandbox = sandbox.clone();
    let scope = scope.clone();
    registry.set_provisioner(Box::new(move |sid| {
        let manager = Weak::clone(&manager);
        let driver = Arc::clone(&driver);
        let store = Arc::clone(&store);
        let hub = Arc::clone(&hub);
        let binaries = Arc::clone(&binaries);
        let sandbox = sandbox.clone();
        let scope = scope.clone();
        let sid = sid.to_owned();
        Box::pin(async move {
            let shadow = |profiles: &BTreeMap<String, String>| {
                let manager = manager.upgrade()?;
                Some(manager.shadow_entries(profiles.keys()))
            };
            provision(
                &driver, &store, &hub, &binaries, &sandbox, &scope, shadow, &sid,
            )
            .await
        })
    }));
}

/// Creates one session's container: reads the session's profiles and
/// pins from its meta, refetches any pinned binary the cache no longer
/// holds valid, validates the configured helpers directory, plants what
/// the profiles lack of their shadow links, composes the mount table, and
/// drives the sandbox driver. `shadow` looks up the entries of the engines
/// the profiles are for; `None` when the core is gone.
#[expect(
    clippy::too_many_arguments,
    reason = "everything a container is made from"
)]
async fn provision(
    driver: &Arc<dyn SandboxDriver>,
    store: &Arc<dyn Store>,
    hub: &Arc<EventHub>,
    binaries: &Arc<BinaryCache>,
    sandbox: &SandboxConfig,
    scope: &DeploymentScope,
    shadow: impl FnOnce(&BTreeMap<String, String>) -> Option<ShadowMap>,
    sid: &str,
) -> Result<SandboxId, SandboxError> {
    let fail = |detail: String| SandboxError::Provision { detail };
    let meta = {
        let store = Arc::clone(store);
        let sid = sid.to_owned();
        tokio::task::spawn_blocking(move || store.read_meta(&sid))
            .await
            .map_err(|_| fail("store task failed".to_owned()))?
            .map_err(|e| fail(e.to_string()))?
    };
    // An entry invalid at mount time is corrupt: replace it in place
    // through the cache before mounting its directory.
    for (engine, version) in &meta.pins {
        if !binaries.valid(engine, version).await
            && let Err(e) = ensure_binary(binaries, store, hub, sid, engine, version).await
        {
            return Err(fail(error_chain(&e)));
        }
    }
    if let Some(dir) = &sandbox.helpers_dir {
        if !dir.is_absolute() {
            return Err(fail(format!(
                "helpers_dir {} is not an absolute path",
                dir.display()
            )));
        }
        if !tokio::fs::metadata(dir).await.is_ok_and(|m| m.is_dir()) {
            return Err(fail(format!(
                "helpers_dir {} is not an existing directory",
                dir.display()
            )));
        }
    }
    let kit = meta.kit.as_ref().map(|kit| kit.name.clone());
    if let Some(name) = kit.clone() {
        let state_dir = scope.state_dir.clone();
        tokio::task::spawn_blocking(move || kits::ensure_memory(&state_dir, &name))
            .await
            .map_err(|_| fail("memory dir task failed".to_owned()))?
            .map_err(|e| fail(e.to_string()))?;
    }
    // A session comes to a profile by a switch or a failover too, and an
    // older release can have made the profile without some of its links. The
    // engine would write real files where one is missing, for every session
    // on the profile to see.
    let shadow = shadow(&meta.config.profiles).ok_or_else(|| fail("shutting down".to_owned()))?;
    let (state_dir, named) = (scope.state_dir.clone(), meta.config.profiles.clone());
    tokio::task::spawn_blocking(move || ensure_all(&state_dir, &shadow, &named))
        .await
        .map_err(|_| fail("profile task failed".to_owned()))?
        .map_err(|e| fail(error_chain(&e)))?;
    let mounts = profiles::session_mounts(
        &scope.state_dir,
        sid,
        meta.config.workspace.as_deref().map(Path::new),
        &meta.config.profiles,
        &meta.pins,
        kit.as_deref(),
        sandbox.helpers_dir.as_deref(),
    )
    .map_err(|e| fail(e.to_string()))?;
    let mut spec = SandboxSpec::new(&sandbox.image, sid, state_label(sandbox, &mounts));
    spec.state_dir_digest = scope.digest.clone();
    spec.mounts = mounts;
    spec.memory_mib = sandbox.memory_mb;
    spec.pids = sandbox.pids;
    driver.create(&spec).await
}

/// The `ctx.state` label value: a digest of a canonical string of the
/// sandbox-relevant config, stable across builds and restarts, so
/// discovery can tell containers created under a different config apart.
fn state_label(sandbox: &SandboxConfig, mounts: &[BindMount]) -> String {
    use std::fmt::Write;

    let mut canonical = format!(
        "image={},memory_mb={},pids={}",
        sandbox.image, sandbox.memory_mb, sandbox.pids
    );
    for mount in mounts {
        let _ = write!(
            canonical,
            ",mount={}:{}",
            mount.host.display(),
            mount.container
        );
    }
    digest12(canonical.as_bytes())
}

/// The shared core behind [`Ctx`] and its [`Session`] handles.
struct Inner {
    state_dir: PathBuf,
    sandbox: SandboxConfig,
    /// The resolved engine-binary pin per engine.
    pins: BTreeMap<String, String>,
    /// The host-side engine-binary cache.
    binaries: Arc<BinaryCache>,
    store: Arc<dyn Store>,
    /// The remote-access key registry over `<state>/remote.json`.
    remote: Arc<remote::Registry>,
    hub: Arc<EventHub>,
    manager: Arc<SessionManager>,
    registry: Arc<SandboxRegistry>,
    harness: Arc<HarnessServer>,
    proxy: Arc<EgressProxy>,
    defaults: SessionDefaults,
    handlers: Arc<HandlerMap>,
    /// Each session's callback dispatcher task.
    dispatchers: Mutex<HashMap<String, JoinHandle<()>>>,
    cancel: CancellationToken,
    tasks: TaskTracker,
    /// Ends the engine commands that run outside a session.
    stop_commands: CancellationToken,
    /// Those commands, and the removal of their sandboxes.
    commands: TaskTracker,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.harness.shutdown();
        self.proxy.shutdown();
    }
}

impl Inner {
    fn handlers(&self) -> MutexGuard<'_, HashMap<(String, String), ToolHandler>> {
        self.handlers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn dispatchers(&self) -> MutexGuard<'_, HashMap<String, JoinHandle<()>>> {
        self.dispatchers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts the session's callback dispatcher if none runs yet; a
    /// dispatcher whose loop has ended is replaced. The dispatcher's
    /// stream subscribes here, before any registration completes, so no
    /// `tool.callback` emitted afterwards is missed. The spawned task
    /// holds no reference back to the core, so dropping the last handle
    /// still cancels it.
    async fn ensure_dispatcher(&self, sid: &str) -> Result<(), CtxError> {
        if let Some(task) = self.dispatchers().get(sid)
            && !task.is_finished()
        {
            return Ok(());
        }
        let last = {
            let store = Arc::clone(&self.store);
            let owned = sid.to_owned();
            tokio::task::spawn_blocking(move || store.last_seq(&owned))
                .await
                .map_err(|_| CtxError::Task)
                .and_then(|r| r.map_err(CtxError::from))?
        };
        let mut dispatchers = self.dispatchers();
        if let Some(task) = dispatchers.get(sid)
            && !task.is_finished()
        {
            return Ok(());
        }
        let stream = EventStream::new(
            Arc::clone(&self.store),
            Arc::clone(&self.hub),
            sid.to_owned(),
            last,
        );
        let task = self.tasks.spawn(dispatch_callbacks(
            sid.to_owned(),
            stream,
            Arc::clone(&self.handlers),
            Arc::clone(&self.harness),
            self.tasks.clone(),
            self.cancel.clone(),
        ));
        dispatchers.insert(sid.to_owned(), task);
        Ok(())
    }

    /// Tears down one session's runtime attachments: its harness and
    /// egress-proxy listeners stop, its callback dispatcher and
    /// crate-registered tool handlers are dropped, and any bound sandbox
    /// is destroyed.
    async fn teardown_session(&self, sid: &str) -> Result<(), CtxError> {
        self.harness.stop_session(sid).await;
        self.proxy.stop_session(sid).await;
        if let Some(task) = self.dispatchers().remove(sid) {
            task.abort();
        }
        self.handlers()
            .retain(|(handler_sid, _), _| handler_sid != sid);
        self.registry.destroy_session(sid).await?;
        Ok(())
    }
}

/// Serves `tool.callback` events for one session's crate-registered
/// tools: each invocation runs its handler and answers through the
/// harness registry, exactly as a wire `tool.result` would.
async fn dispatch_callbacks(
    sid: String,
    mut stream: EventStream,
    handlers: Arc<HandlerMap>,
    harness: Arc<HarnessServer>,
    tasks: TaskTracker,
    cancel: CancellationToken,
) {
    loop {
        let event = tokio::select! {
            () = cancel.cancelled() => return,
            event = stream.next() => event,
        };
        let Some(event) = event else { return };
        let Event::ToolCallback(call) = event else {
            continue;
        };
        let handler = handlers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(sid.clone(), call.tool.clone()))
            .cloned();
        let Some(handler) = handler else { continue };
        let harness = Arc::clone(&harness);
        tasks.spawn(async move {
            let outcome = handler(call.args).await;
            // Stale or unknown calls mean another owner answered first;
            // nothing to do.
            let _ = harness.tool_result(&call.call_id, outcome).await;
        });
    }
}

/// The embedded core: the in-process equivalent of a running `ctx`
/// daemon. Cloning shares the same core; the last clone dropped shuts the
/// harness and proxy listeners down.
#[derive(Clone)]
pub struct Ctx {
    inner: Arc<Inner>,
}

impl Ctx {
    /// Starts building a core; finish with [`CtxBuilder::build`].
    pub fn builder() -> CtxBuilder {
        CtxBuilder {
            config: Config::default(),
            engines: Vec::new(),
            driver: None,
            store: None,
        }
    }

    /// Takes over what an earlier process left in the state directory, to
    /// be called once at start: the sandboxes of its logins and queries are
    /// removed, and the sessions it was running are marked orphaned, as
    /// [`SessionManager::reconcile_orphans`] does. Returns the ids of those
    /// sessions.
    ///
    /// # Errors
    ///
    /// Returns an error when the containers cannot be listed or the store
    /// cannot record a session's new state.
    pub async fn recover(&self) -> Result<Vec<String>, CtxError> {
        let registry = &self.inner.registry;
        registry.remove_leftovers().await?;
        Ok(self.inner.manager.reconcile_orphans(registry).await?)
    }

    /// Ends the logins, model listings and usage reports still running and
    /// waits up to two seconds until their sandboxes are gone. None can
    /// start afterwards. Sessions are left as they are.
    ///
    /// Call it before the runtime stops: a sandbox whose removal is cut
    /// short stays until the next [`Ctx::recover`].
    pub async fn shutdown(&self) {
        self.inner.stop_commands.cancel();
        self.inner.commands.close();
        if timeout(SHUTDOWN_GRACE, self.inner.commands.wait())
            .await
            .is_err()
        {
            tracing::warn!("a sandbox was still being removed at shutdown");
        }
    }

    /// The session store.
    pub fn store(&self) -> Arc<dyn Store> {
        Arc::clone(&self.inner.store)
    }

    /// The hub live session events fan out through.
    pub fn hub(&self) -> Arc<EventHub> {
        Arc::clone(&self.inner.hub)
    }

    /// The session manager.
    pub fn manager(&self) -> Arc<SessionManager> {
        Arc::clone(&self.inner.manager)
    }

    /// The session-to-sandbox binding registry.
    pub fn registry(&self) -> Arc<SandboxRegistry> {
        Arc::clone(&self.inner.registry)
    }

    /// The harness server answering the wire caller's question, approval,
    /// and callback operations.
    pub(crate) fn harness(&self) -> Arc<HarnessServer> {
        Arc::clone(&self.inner.harness)
    }

    /// The state directory the core was assembled over.
    pub(crate) fn state_dir(&self) -> &Path {
        &self.inner.state_dir
    }

    /// The sandbox config the core was assembled over.
    pub(crate) fn sandbox_config(&self) -> &SandboxConfig {
        &self.inner.sandbox
    }

    /// The resolved engine-binary pin per engine.
    pub(crate) fn pins(&self) -> &BTreeMap<String, String> {
        &self.inner.pins
    }

    /// The host-side engine-binary cache.
    pub(crate) fn binary_cache(&self) -> &Arc<BinaryCache> {
        &self.inner.binaries
    }

    /// The remote-access key registry.
    pub(crate) fn key_registry(&self) -> &Arc<remote::Registry> {
        &self.inner.remote
    }

    /// Creates a session and starts its root agent: profiles are
    /// materialized, the session's harness and egress-proxy sockets are
    /// bound, and events stream as the first turn runs.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec is invalid, the engine is unknown,
    /// no profile or model is named for it, the session's directories and
    /// sockets cannot be set up, or something killed it meanwhile.
    pub async fn create_session(&self, spec: SessionSpec) -> Result<Session, CtxError> {
        self.create_session_owned(spec, None, ()).await
    }

    /// Creates a session as [`Ctx::create_session`] does, recording the
    /// given API-key id as its owner in the meta projection; `None` is a
    /// host-authority create with no owner.
    ///
    /// The create runs in a task of its own. A caller that drops this
    /// future before the engine binaries are there leaves a failed session;
    /// from then on the session starts and is whole without the caller.
    /// `admission` is dropped once that task is done.
    pub(crate) async fn create_session_owned(
        &self,
        mut spec: SessionSpec,
        owner: Option<String>,
        admission: impl Send + 'static,
    ) -> Result<Session, CtxError> {
        if spec.prompt.is_empty() {
            return Err(SessionError::EmptyPrompt.into());
        }
        if spec.caps.is_none() {
            spec.caps = Some(self.inner.defaults.caps.clone());
        }
        if spec.policies.is_none() {
            spec.policies = Some(self.inner.defaults.policies.clone());
        }
        let engine = spec.engine.clone();
        self.ensure_profiles(&spec.profiles).await?;
        let left = CancellationToken::new();
        let _leaving = left.clone().drop_guard();
        let core = self.clone();
        let creating = async move {
            let _admission = admission;
            core.start_session(spec, owner, &left).await
        };
        let created = self.inner.tasks.spawn(creating).await;
        let sid = created.map_err(|_| CtxError::Task)??;
        tracing::info!(sid, engine, "session created");
        Ok(Session {
            inner: Arc::clone(&self.inner),
            sid,
        })
    }

    /// Creates a session and binds its sockets.
    async fn start_session(
        &self,
        spec: SessionSpec,
        owner: Option<String>,
        left: &CancellationToken,
    ) -> Result<String, CtxError> {
        let manager = &self.inner.manager;
        let sid = manager.create_session_until(spec, owner, left).await?;
        if let Err(e) = self.serve_sockets(&sid).await {
            if self.ended_meanwhile(&sid).await {
                return Err(SessionError::Killed { sid }.into());
            }
            // The session task is already running; tear it down best
            // effort rather than hand back an error with no handle to a
            // half-wired session.
            if let Err(kill) = self.inner.manager.kill(&sid).await {
                tracing::warn!(sid, error = %kill, "cleanup kill failed");
            }
            self.inner.harness.stop_session(&sid).await;
            self.inner.proxy.stop_session(&sid).await;
            return Err(e);
        }
        Ok(sid)
    }

    /// Forks a session over the wire `session.fork` vocabulary: a new
    /// session continuing from a conversation boundary of the parent.
    /// The parent is never touched. The request resolves to the
    /// boundary with the greatest seq at or before the requested one,
    /// the newest when none is requested; a seq naming a root
    /// `agent.input` resolves to the boundary preceding the turn that
    /// consumed the input. The fork starts resting at `waiting_input`
    /// with no sandbox; its first send runs its first turn.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown parent, an unreadable parent
    /// log, a parent with no finished turn, a seq that resolves no
    /// boundary, an engine override naming no registered adapter, an
    /// effective engine with neither an inherited nor a supplied
    /// profile, a host-side provisioning failure, which leaves no
    /// partial session behind, or a fork that something killed meanwhile.
    pub async fn fork_session(&self, spec: ForkSpec) -> Result<Fork, CtxError> {
        self.fork_session_owned(spec, None, ()).await
    }

    /// Forks a session as [`Ctx::fork_session`] does, recording the
    /// given API-key id as the fork's owner in the meta projection;
    /// `None` is a host-authority fork with no owner.
    ///
    /// The fork is staged and stored in a task of its own: a caller that
    /// drops this future once that began leaves a whole fork. `admission` is
    /// dropped once that task is done.
    pub(crate) async fn fork_session_owned(
        &self,
        spec: ForkSpec,
        owner: Option<String>,
        admission: impl Send + 'static,
    ) -> Result<Fork, CtxError> {
        let (meta, frames) = {
            let store = Arc::clone(&self.inner.store);
            let sid = spec.session.clone();
            tokio::task::spawn_blocking(move || {
                // The log first: a turn's end that is no boundary is in the
                // meta before its event is on the log.
                let frames = store.events_after(&sid, 0)?;
                let meta = store.read_meta(&sid)?;
                Ok::<_, StoreError>((meta, frames))
            })
            .await
            .map_err(|_| CtxError::Task)??
        };
        let anchor = fork::resolve(&meta, &frames, spec.seq)?;
        if let Some(engine) = &spec.engine
            && self.inner.manager.engine(engine).is_none()
        {
            return Err(ForkError::UnknownEngine {
                engine: engine.clone(),
            }
            .into());
        }
        let overrides =
            fork::reduce_overrides(&anchor, spec.engine.as_deref(), spec.model.as_deref());
        let engine = overrides
            .engine
            .clone()
            .unwrap_or_else(|| anchor.engine.clone());
        if !spec.profiles.contains_key(&engine) && !meta.config.profiles.contains_key(&engine) {
            return Err(ForkError::NoProfile { engine }.into());
        }
        let model = overrides
            .model
            .clone()
            .unwrap_or_else(|| anchor.model.clone());
        let mechanism = fork::mechanism(&anchor, &overrides);
        let mut profiles = meta.config.profiles.clone();
        profiles.extend(
            spec.profiles
                .iter()
                .map(|(engine, name)| (engine.clone(), name.clone())),
        );
        self.ensure_profiles(&profiles).await?;
        let seq = anchor.seq;
        let seed = ForkSeed {
            parent: spec.session.clone(),
            parent_meta: meta,
            parent_frames: frames,
            anchor,
            requested_seq: spec.seq,
            engine: engine.clone(),
            model: model.clone(),
            effort: spec.effort.clone(),
            mechanism,
            workspace: spec.workspace,
            profiles,
            owner,
        };
        let core = self.clone();
        let forking = async move {
            let _admission = admission;
            core.start_fork(seed).await
        };
        let forked = self.inner.tasks.spawn(forking).await;
        let (sid, mechanism) = forked.map_err(|_| CtxError::Task)??;
        Ok(Fork {
            session: Session {
                inner: Arc::clone(&self.inner),
                sid,
            },
            seq,
            mechanism,
            engine,
            model,
        })
    }

    /// Provisions a fork and binds its sockets.
    async fn start_fork(&self, seed: ForkSeed) -> Result<(String, ForkMechanism), CtxError> {
        let (sid, mechanism) = self.inner.manager.fork_session(seed).await?;
        if let Err(e) = self.serve_sockets(&sid).await {
            if self.ended_meanwhile(&sid).await {
                return Err(SessionError::Killed { sid }.into());
            }
            // A fork must never leave a partial session behind: tear
            // the task down and remove the staged directory.
            if let Err(kill) = self.inner.manager.kill(&sid).await {
                tracing::warn!(sid, error = %kill, "cleanup kill failed");
            }
            self.inner.harness.stop_session(&sid).await;
            self.inner.proxy.stop_session(&sid).await;
            self.inner.manager.forget_session(&sid).await;
            let store = Arc::clone(&self.inner.store);
            let staged = sid.clone();
            let removed = tokio::task::spawn_blocking(move || store.delete_session(&staged)).await;
            if !matches!(removed, Ok(Ok(()))) {
                tracing::warn!(sid, "half-wired fork not removed");
            }
            return Err(e);
        }
        Ok((sid, mechanism))
    }

    /// Materializes every profile of an engine to profile name map, each
    /// with its engine's shadow links.
    async fn ensure_profiles(&self, profiles: &BTreeMap<String, String>) -> Result<(), CtxError> {
        let state_dir = self.inner.state_dir.clone();
        let shadow = self.inner.manager.shadow_entries(profiles.keys());
        let profiles = profiles.clone();
        tokio::task::spawn_blocking(move || ensure_all(&state_dir, &shadow, &profiles))
            .await
            .map_err(|_| CtxError::Task)??;
        Ok(())
    }

    /// Whether the session was killed, or killed and deleted.
    async fn ended_meanwhile(&self, sid: &str) -> bool {
        match self.read_meta(sid).await {
            Ok(meta) => meta.state == SessionState::Killed,
            Err(e) => matches!(e, CtxError::Store(StoreError::NotFound { .. })),
        }
    }

    async fn read_meta(&self, sid: &str) -> Result<SessionMeta, CtxError> {
        let store = Arc::clone(&self.inner.store);
        let owned = sid.to_owned();
        let read = tokio::task::spawn_blocking(move || store.read_meta(&owned)).await;
        Ok(read.map_err(|_| CtxError::Task)??)
    }

    /// Binds a session's harness and egress-proxy sockets; sockets this
    /// core already serves are left in place. A killed session gets none: a
    /// kill that lands while they are being bound closes only those it
    /// finds.
    async fn serve_sockets(&self, sid: &str) -> Result<(), CtxError> {
        let bound = self.bind_sockets(sid).await;
        let ended = match self.inner.manager.session_state(sid).await {
            Ok(SessionState::Killed) => SessionError::Killed {
                sid: sid.to_owned(),
            },
            Ok(_) => return bound,
            Err(e) => e,
        };
        self.inner.harness.stop_session(sid).await;
        self.inner.proxy.stop_session(sid).await;
        Err(ended.into())
    }

    async fn bind_sockets(&self, sid: &str) -> Result<(), CtxError> {
        match self.inner.harness.serve_session(sid).await {
            Ok(_) | Err(HarnessError::AlreadyRunning { .. }) => {}
            Err(e) => return Err(e.into()),
        }
        let policy = self.inner.manager.egress_policy(sid).await?;
        let run_dir = {
            let store = Arc::clone(&self.inner.store);
            let owned = sid.to_owned();
            tokio::task::spawn_blocking(move || store.run_dir(&owned))
                .await
                .map_err(|_| CtxError::Task)??
        };
        match self.inner.proxy.serve_session(sid, &run_dir, policy).await {
            Ok(_) | Err(ProxyError::AlreadyRunning { .. }) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// Picks a stored session back up in this process: the session's
    /// container is found (the registry binding, or label discovery when
    /// none is bound) and quiesced so a resume never races a leftover
    /// engine process, the stored session is adopted, and its harness
    /// and egress-proxy sockets are re-bound. A pending retry the session
    /// recorded then arms: it fires at its recorded due time, at once when
    /// that has passed. Idempotent: a session this core already runs only
    /// gets its sockets ensured and any unarmed retry armed, with no
    /// quiesce.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, one whose owner's
    /// key is revoked, one with an engine version the adapter no longer
    /// supports, an unregistered engine in its agent table, a failed
    /// discovery or quiesce, or sockets that cannot be bound.
    pub async fn adopt_session(&self, sid: &str) -> Result<(), CtxError> {
        self.inner.manager.check_supported(sid).await?;
        self.adopt_unarmed(sid).await?;
        self.inner.manager.arm_retries(sid).await?;
        Ok(())
    }

    /// Adopts every stored session that is not killed and whose meta
    /// records a pending retry on a live agent, as [`Ctx::adopt_session`]
    /// does, so the retry fires at its due time after a restart. Run it
    /// at start, before serving callers and before adopting any other
    /// session: it first kills what revoked keys still own, for a daemon
    /// that died during a revocation, or a kill that failed in one, and it
    /// finishes every kill that a daemon death cut before the log held it.
    /// The container that a later death, or a failed removal, left behind is
    /// up to [`IdleReaper`](crate::session::IdleReaper) or another kill. A
    /// session that fails to adopt is logged and left as stored, so a later
    /// adoption still re-arms it. Returns the sids adopted.
    ///
    /// # Errors
    ///
    /// Returns an error when the store cannot be listed.
    pub async fn adopt_pending_retries(&self) -> Result<Vec<String>, CtxError> {
        let mut keys = self.inner.remote.keys();
        keys.retain(remote::KeyRow::is_revoked);
        let revoked: BTreeSet<String> = keys.into_iter().map(|key| key.id).collect();
        self.kill_sessions_of(&revoked).await?;
        let listing = {
            let store = Arc::clone(&self.inner.store);
            tokio::task::spawn_blocking(move || store.list_sessions())
                .await
                .map_err(|_| CtxError::Task)??
        };
        let mut adopted = Vec::new();
        for (sid, meta) in listing.sessions {
            if let Some(reason) = &meta.ending {
                if let Err(e) = self.handle(&sid).end(reason, &Containers::new()).await {
                    tracing::warn!(sid, error = %error_chain(&e), "cut kill not finished");
                }
                continue;
            }
            let pending = meta.state != SessionState::Killed
                && !meta.owner.is_some_and(|key| revoked.contains(&key))
                && meta
                    .agents
                    .values()
                    .any(|agent| agent.status.is_none() && agent.retry.is_some());
            if !pending {
                continue;
            }
            match self.adopt_session(&sid).await {
                Ok(()) => adopted.push(sid),
                Err(e) => {
                    tracing::warn!(sid, error = %error_chain(&e), "pending retry adoption failed");
                }
            }
        }
        Ok(adopted)
    }

    /// Kills every session the given keys own that can still run, exactly
    /// as `session.kill` kills it, the reason naming the revocation, and
    /// removes the container a killed one still has. The keys must read as
    /// revoked already. The kills run at once, and each stores its session's
    /// end before it turns to Docker, so that neither a container that does
    /// not go away nor a Docker that does not answer holds up the end of a
    /// session. Returns the sessions this failed for: they start no turn,
    /// and the next call tries them again.
    pub(crate) async fn kill_sessions_of(
        &self,
        keys: &BTreeSet<String>,
    ) -> Result<Vec<String>, CtxError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let store = Arc::clone(&self.inner.store);
        let listing = tokio::task::spawn_blocking(move || store.list_sessions())
            .await
            .map_err(|_| CtxError::Task)??;
        let mut owned = listing.sessions;
        owned.retain(|(_, meta)| meta.owner.as_ref().is_some_and(|key| keys.contains(key)));
        let containers = Containers::new();
        let kills = owned.iter().filter_map(|(sid, meta)| {
            let key = meta.owner.as_deref()?;
            let containers = &containers;
            Some(async move {
                let e = self.kill_owned(sid, key, containers).await.err()?;
                tracing::warn!(sid, key, error = %error_chain(&e), "revoked session kill failed");
                Some(sid.clone())
            })
        });
        let failed = futures_util::future::join_all(kills).await;
        Ok(failed.into_iter().flatten().collect())
    }

    /// Ends one session of a revoked key. A finished one is left alone; one
    /// already killed only loses the container it may still have.
    async fn kill_owned(
        &self,
        sid: &str,
        key: &str,
        containers: &Containers,
    ) -> Result<(), CtxError> {
        // The task refuses every request from the revocation on. It answers
        // this one after those it took before, one that reopened a finished
        // session included, and after their meta writes.
        let state = self.inner.manager.session_state(sid).await;
        let mut meta = match self.read_meta(sid).await {
            Err(CtxError::Store(StoreError::NotFound { .. })) => return Ok(()),
            meta => meta?,
        };
        // A finished state on disk can be behind the task's; a killed one in
        // the task can be missing on disk.
        if let Ok(state) = state
            && state != SessionState::Killed
        {
            meta.state = state;
        }
        if meta.is_over() && meta.state != SessionState::Killed {
            return Ok(());
        }
        let reason = remote::revocation_reason(key);
        match self.handle(sid).end(&reason, containers).await {
            // Deleted meanwhile.
            Err(CtxError::Session(e)) if e.wire_code() == ErrorCode::NotFound => Ok(()),
            ended => ended,
        }
    }

    /// A handle to a session, whether or not one is stored.
    fn handle(&self, sid: &str) -> Session {
        Session {
            inner: Arc::clone(&self.inner),
            sid: sid.to_owned(),
        }
    }

    /// Adopts a stored session as [`Ctx::adopt_session`] does but leaves
    /// a restored retry unarmed, for a caller that arms it after its own
    /// request. It takes a session with an outdated engine too, so call
    /// [`SessionManager::check_supported`] first. A task this call created
    /// is dropped again when its sockets cannot be bound, so the record
    /// stays on disk for the next adoption.
    pub(crate) async fn adopt_unarmed(&self, sid: &str) -> Result<(), CtxError> {
        if self.inner.manager.has_session(sid) {
            return self.serve_sockets(sid).await;
        }
        self.bind_container(sid, &Containers::new()).await?;
        self.inner.registry.quiesce(sid).await?;
        let created = self.inner.manager.adopt_unchecked(sid).await?;
        let served = self.serve_sockets(sid).await;
        if served.is_err() && created {
            self.inner.manager.forget_session(sid).await;
            self.inner.harness.stop_session(sid).await;
            self.inner.proxy.stop_session(sid).await;
        }
        served
    }

    /// Finds the container a stored session left behind, when none is
    /// bound for it.
    async fn bind_container(&self, sid: &str, containers: &Containers) -> Result<(), CtxError> {
        let registry = &self.inner.registry;
        if registry.binding(sid).is_some() {
            return Ok(());
        }
        let look = || async {
            match timeout(LOOKUP_WAIT, registry.discover()).await {
                Ok(found) => found.map_err(|e| error_chain(&e)),
                Err(_) => Err(format!("no answer within {} s", LOOKUP_WAIT.as_secs())),
            }
        };
        match containers.get_or_init(look).await {
            Ok(found) => {
                self.bind_found(sid, found).await;
                Ok(())
            }
            Err(detail) => Err(CtxError::Sandbox(SandboxError::Lookup {
                detail: detail.clone(),
            })),
        }
    }

    /// Binds the container among `found` that belongs to a stored session.
    async fn bind_found(&self, sid: &str, found: &[SandboxInfo]) {
        let of = |info: &&SandboxInfo| info.session.as_deref() == Some(sid);
        if let Some(info) = found.iter().find(of) {
            // A pre-scheme container (no `ctx.state_dir` label; discovery
            // already proved its mounts) is this deployment's only when
            // the store also holds the session; without that it is never
            // bound, so nothing here touches it.
            if info.state_dir.is_some() || self.read_meta(sid).await.is_ok() {
                self.inner.registry.bind(sid, info.id.clone());
            }
        }
    }

    /// Removes a finished session from the store: its task handle is
    /// dropped, its listeners stop, any bound sandbox is destroyed, and
    /// its directory tree is deleted. Only `completed`, `failed`, and
    /// `killed` sessions can be deleted.
    ///
    /// # Errors
    ///
    /// Returns an error when the session does not exist, is not
    /// finished, or its sandbox or directories cannot be removed.
    pub async fn delete_session(&self, sid: &str) -> Result<(), CtxError> {
        // The claim lasts until the directory is gone, so no concurrent
        // send picks the session up again.
        let claim = self.inner.manager.claim_finished(sid).await?;
        self.inner.teardown_session(sid).await?;
        let store = Arc::clone(&self.inner.store);
        let owned = sid.to_owned();
        tokio::task::spawn_blocking(move || {
            let _claim = claim;
            store.delete_session(&owned)
        })
        .await
        .map_err(|_| CtxError::Task)??;
        Ok(())
    }

    /// A handle to a stored session. Event reattach ([`Session::events`]
    /// and [`Session::events_after`]) works for any stored session, even
    /// one written by an earlier process; [`Session::send`],
    /// [`Session::answer`], [`Session::approve`], and [`Session::kill`]
    /// need the session task live in this process - one this core
    /// created or adopted.
    ///
    /// # Errors
    ///
    /// Returns an error when the session does not exist.
    pub async fn session(&self, sid: &str) -> Result<Session, CtxError> {
        self.read_meta(sid).await?;
        Ok(self.handle(sid))
    }

    /// The engine's account usage report for one profile, unnormalized:
    /// whatever the provider answers is passed through as
    /// [`UsageInfo::detail`].
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown engine or profile name, an engine
    /// without usage support, an env-kind profile, or a failed provider
    /// request (including a stale access token).
    pub async fn engine_usage(&self, engine: &str, profile: &str) -> Result<UsageInfo, CtxError> {
        let adapter = self.manager().engine(engine).ok_or(CtxError::Session(
            SessionError::UnknownEngine {
                engine: engine.to_owned(),
            },
        ))?;
        let stored = self.profile_env(engine, profile).await?;
        if stored.kind == ProfileKind::Env {
            return Err(unsupported("usage on an env profile").into());
        }
        let profile = profiles::profile(self.state_dir(), engine, profile)?;
        Ok(adapter.usage(&profile).await?)
    }

    /// The models the engine's provider offers one profile's account, or
    /// those an env-kind profile can use.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown engine or profile name, an engine
    /// without model listing for the profile's kind, or a failed provider
    /// request (including a stale access token).
    pub async fn engine_models(
        &self,
        engine: &str,
        profile: &str,
    ) -> Result<Vec<ModelInfo>, CtxError> {
        let adapter = self.manager().engine(engine).ok_or(CtxError::Session(
            SessionError::UnknownEngine {
                engine: engine.to_owned(),
            },
        ))?;
        let stored = self.profile_env(engine, profile).await?;
        let profile = profiles::profile(self.state_dir(), engine, profile)?;
        Ok(match stored.kind {
            ProfileKind::Env => adapter.env_models(&profile, &stored.env).await?,
            ProfileKind::Oauth => adapter.models(&profile).await?,
        })
    }

    /// The stored kind and env map of a profile.
    async fn profile_env(&self, engine: &str, name: &str) -> Result<ProfileEnv, CtxError> {
        let state_dir = self.state_dir().to_owned();
        let (engine, name) = (engine.to_owned(), name.to_owned());
        let load = move || profiles::load_env(&state_dir, &engine, &name);
        Ok(tokio::task::spawn_blocking(load)
            .await
            .map_err(|_| CtxError::Task)??)
    }

    /// Removes one profile's credential artifacts host-side, leaving
    /// the rest of the profile intact. Idempotent: a missing profile or
    /// one with no credentials is an ok no-op. Removal is local only;
    /// the provider token is not revoked, and the engine's status for
    /// the profile reads unauthenticated afterward.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown engine or invalid profile name,
    /// or when a credential artifact cannot be removed.
    pub async fn engine_logout(&self, engine: &str, profile: &str) -> Result<(), CtxError> {
        let adapter = self.manager().engine(engine).ok_or(CtxError::Session(
            SessionError::UnknownEngine {
                engine: engine.to_owned(),
            },
        ))?;
        let profile = profiles::profile(self.state_dir(), engine, profile)?;
        Ok(adapter.logout(&profile).await?)
    }
}

/// A handle to one session. Cloning is cheap; every clone drives the same
/// session.
#[derive(Clone)]
pub struct Session {
    inner: Arc<Inner>,
    sid: String,
}

impl Session {
    /// The session id.
    pub fn id(&self) -> &str {
        &self.sid
    }

    /// The session's typed events from the beginning: the persisted log
    /// first, then live, gapless.
    pub fn events(&self) -> EventStream {
        self.events_after(0)
    }

    /// The session's typed events with seq greater than `after_seq`:
    /// backfill from the log first, then live, gapless - the crate
    /// equivalent of a wire `session.attach`.
    ///
    /// A cached `after_seq` can exceed the log's tail when a crash
    /// truncated a torn final record and later appends reused its seq
    /// numbers. Check [`Session::last_seq`] when reattaching from a
    /// cached seq: a tail below `after_seq` means the cache diverged
    /// from the log, so discard it and attach lower.
    pub fn events_after(&self, after_seq: u64) -> EventStream {
        EventStream::new(
            Arc::clone(&self.inner.store),
            Arc::clone(&self.inner.hub),
            self.sid.clone(),
            after_seq,
        )
    }

    /// The seq of the session's last persisted event, or 0 for an empty
    /// log: the store tail a wire `session.attach` reports as
    /// `last_seq`.
    ///
    /// # Errors
    ///
    /// Returns an error when the session does not exist or its log
    /// cannot be read.
    pub async fn last_seq(&self) -> Result<u64, CtxError> {
        let store = Arc::clone(&self.inner.store);
        let owned = self.sid.clone();
        let last = tokio::task::spawn_blocking(move || store.last_seq(&owned))
            .await
            .map_err(|_| CtxError::Task)??;
        Ok(last)
    }

    /// Queues a user message for the root agent, delivered at its next
    /// turn boundary. Reopens a `completed` or `failed` session, as the
    /// wire `session.send` does. Needs the session task live in this
    /// process - one this core created or adopted.
    ///
    /// # Errors
    ///
    /// Returns an error for a killed session, one without a live task in
    /// this process, or a text above the engine's input limit.
    pub async fn send(&self, text: &str) -> Result<(), CtxError> {
        self.inner
            .manager
            .send(&self.sid, None, text, None, None, None, true, false)
            .await?;
        Ok(())
    }

    /// Like [`Session::send`], with a model override: the queued message
    /// runs on `model` - and on `effort` when given - applied when the
    /// turn draining it starts. Another model than before starts at its
    /// default effort otherwise, and a blank `effort` asks for the default
    /// too.
    ///
    /// # Errors
    ///
    /// Returns an error for a killed session, one without a live task in
    /// this process, or a text above the engine's input limit.
    pub async fn send_with_model(
        &self,
        text: &str,
        model: &str,
        effort: Option<&str>,
    ) -> Result<(), CtxError> {
        self.inner
            .manager
            .send(
                &self.sid,
                None,
                text,
                Some(model),
                effort,
                None,
                true,
                false,
            )
            .await?;
        Ok(())
    }

    /// Like [`Session::send`], with an engine override: the queued
    /// message runs on `engine`, applied when the turn draining it
    /// starts, with `model` when given. Without one, naming the engine
    /// of the root's tail binding keeps that binding's model, naming the
    /// engine the root runs now keeps its current model, and any other
    /// engine runs its default model. A switch of the engine or the model
    /// resets the engine-opaque effort unless `effort` supplies one.
    ///
    /// # Errors
    ///
    /// Returns an error for a killed session or one without a live task
    /// in this process, a text above the engine's input limit, an engine
    /// that is not registered or has no profile named at creation, or an
    /// engine that resolves no model.
    pub async fn send_with_engine(
        &self,
        text: &str,
        engine: &str,
        model: Option<&str>,
        effort: Option<&str>,
    ) -> Result<(), CtxError> {
        self.inner
            .manager
            .send(
                &self.sid,
                None,
                text,
                model,
                effort,
                Some(engine),
                true,
                false,
            )
            .await?;
        Ok(())
    }

    /// Resolves an outstanding question form. `answers` is an object
    /// keyed by question id (e.g.
    /// `json!({"scope": {"selected": ["all"]}, "reason": {"text": "OPS-441"}})`),
    /// or a bare JSON string when the form is a single freeform question.
    /// Inside its blocking window the waiting helper delivers the
    /// source-stamped answers object; after a detach its rendered text is
    /// injected as a message for the asking agent's next turn.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] (wrapped) for an already answered
    /// question, [`AnswerError::NotFound`] for an unknown one, and
    /// [`AnswerError::Invalid`] for answers the form refuses.
    pub async fn answer(
        &self,
        question_id: &str,
        answers: serde_json::Value,
    ) -> Result<(), CtxError> {
        self.inner
            .harness
            .answer_question(question_id, answers)
            .await?;
        Ok(())
    }

    /// Resolves an outstanding approval.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] (wrapped) for an already answered
    /// approval and [`AnswerError::NotFound`] for an unknown one.
    #[expect(
        clippy::unused_async,
        reason = "the handle's answer methods are uniformly async"
    )]
    pub async fn approve(
        &self,
        approval_id: &str,
        allow: bool,
        reason: Option<&str>,
    ) -> Result<(), CtxError> {
        self.inner
            .harness
            .answer_approval(approval_id, allow, reason)?;
        Ok(())
    }

    /// Kills the session: running turns terminate, live agents finish as
    /// killed, the session's sockets close, its crate-registered tool
    /// handlers and callback dispatcher are dropped, and its sandbox is
    /// destroyed. A stored session without a live task is ended in the
    /// store; one already killed only loses what is left of its sandbox.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session, one whose end cannot be
    /// stored, or a sandbox that cannot be destroyed. Another kill tries
    /// again what failed.
    pub async fn kill(&self) -> Result<(), CtxError> {
        self.end(KILLED_BY_CALLER, &Containers::new()).await
    }

    /// Kills the session as [`Session::kill`] does, recording the given
    /// reason on the killed transition.
    async fn end(&self, reason: &str, containers: &Containers) -> Result<(), CtxError> {
        let manager = &self.inner.manager;
        let stored = !manager.has_session(&self.sid);
        let killed = manager.kill_with_reason(&self.sid, reason).await;
        if matches!(&killed, Err(e) if e.wire_code() == ErrorCode::NotFound) {
            return Ok(killed?);
        }
        // The sandbox goes even when the end could not be stored: an engine
        // process a dead daemon left can still run in it.
        let found = if stored {
            let core = Ctx {
                inner: Arc::clone(&self.inner),
            };
            core.bind_container(&self.sid, containers).await
        } else {
            Ok(())
        };
        let removed = self.inner.teardown_session(&self.sid).await;
        killed?;
        found?;
        removed
    }

    /// Registers a callback tool served by an async closure, in the same
    /// registry wire `tool.register` uses: the prologue lists the tool,
    /// agents invoke it as `ctx tool <name>`, and each invocation runs the
    /// closure, whose value or error answers the call. Re-registering a
    /// name replaces its handler; the usual callback timers apply.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or a reserved tool name.
    pub async fn register_tool<F, Fut>(&self, spec: ToolSpec, handler: F) -> Result<(), CtxError>
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, String>> + Send + 'static,
    {
        self.inner.ensure_dispatcher(&self.sid).await?;
        let name = spec.name.clone();
        let handler: ToolHandler = Arc::new(move |args| Box::pin(handler(args)));
        self.inner
            .handlers()
            .insert((self.sid.clone(), name.clone()), handler);
        if let Err(e) = self
            .inner
            .harness
            .register_tools(&self.sid, CRATE_TOOL_OWNER, vec![spec])
            .await
        {
            self.inner.handlers().remove(&(self.sid.clone(), name));
            return Err(e.into());
        }
        Ok(())
    }
}

/// One session's typed event stream: a backfill of persisted events with
/// seq greater than the starting point, then live events, gapless. A
/// subscription dropped for lag is transparently replaced by a fresh
/// backfill from the last delivered seq.
pub struct EventStream {
    store: Arc<dyn Store>,
    hub: Arc<EventHub>,
    sid: String,
    sub: Subscription,
    backfill: VecDeque<EventFrame>,
    /// Whether the current subscription's backfill has been loaded.
    primed: bool,
    seq: u64,
}

impl EventStream {
    fn new(store: Arc<dyn Store>, hub: Arc<EventHub>, sid: String, after_seq: u64) -> Self {
        // Subscribing before the backfill is read makes the handover
        // gapless; frames covered by both are deduplicated by seq.
        let sub = hub.subscribe(&sid);
        Self {
            store,
            hub,
            sid,
            sub,
            backfill: VecDeque::new(),
            primed: false,
            seq: after_seq,
        }
    }

    /// The seq of the last event this stream delivered (or the starting
    /// point before the first); persist it to reattach later with
    /// [`Session::events_after`].
    pub fn last_seq(&self) -> u64 {
        self.seq
    }

    /// The next event. Unknown event types are skipped. Returns `None`
    /// only when the session's log can no longer be read - a missing
    /// session or a corrupt log; the stream does not end when the session
    /// finishes, since a finished session can be reopened.
    ///
    /// Cancel-safe: a dropped call loses no events.
    pub async fn next(&mut self) -> Option<Event> {
        loop {
            if let Some(frame) = self.backfill.pop_front() {
                self.seq = frame.seq;
                match Event::decode(&frame.r#type, &frame.data) {
                    Ok(event) => return Some(event),
                    Err(_) => continue,
                }
            }
            if !self.primed {
                let store = Arc::clone(&self.store);
                let sid = self.sid.clone();
                let after = self.seq;
                let loaded =
                    tokio::task::spawn_blocking(move || store.events_after(&sid, after)).await;
                match loaded {
                    Ok(Ok(frames)) => {
                        self.backfill = frames.into();
                        self.primed = true;
                    }
                    Ok(Err(_)) | Err(_) => return None,
                }
                continue;
            }
            match self.sub.recv().await {
                Some(frame) if frame.seq <= self.seq => {}
                Some(frame) => {
                    self.seq = frame.seq;
                    if let Ok(event) = Event::decode(&frame.r#type, &frame.data) {
                        return Some(event);
                    }
                }
                // Dropped for lag: resubscribe and backfill the gap.
                None => {
                    self.sub = self.hub.subscribe(&self.sid);
                    self.primed = false;
                }
            }
        }
    }
}
