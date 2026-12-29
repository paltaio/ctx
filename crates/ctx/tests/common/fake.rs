//! Shared scaffold for fake-engine tests: a scriptable [`Engine`] that
//! records the turns it is asked to run, a recording process runner, a
//! rig wiring manager, harness, and store over a temp dir, script
//! builders for the `ctx-fake-engine` CLI, and event-log polling.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ctx::engine::fake::{FakeParser, SCRIPT_ENV, plant_fork_prefix, resolve_fork_transcript};
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, ForkPrefix, HealthReport,
    InputCap, LoginCtx, LoginFlow, ModelInfo, NativeOp, PermissionHook, Profile, ProfileAuth,
    Sandbox, SessionFile, SteerAdvert, SteerClass, SteerFiles, StopCause, ToolSurface, TurnEnd,
    TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo,
};
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::kits::ResolvedKit;
use ctx::profiles::ShadowMap;
use ctx::server::EventHub;
use ctx::session::{
    LocalProcessRunner, ManagerConfig, OutputLine, ProcessError, ProcessRunner, RunningProcess,
    SessionManager, SpawnSpec,
};
use ctx::store::{AgentMeta, FsStore, RawTurn, SessionListing, SessionMeta, Store, StoreError};
use ctx::wire::{
    ContextBudget, ContextBudgetPolicy, Event, EventFrame, SessionCreate, SessionState,
};
use tokio::sync::{Notify, Semaphore, watch};

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenCodeMode {
    Run,
    Acp,
}

/// An engine whose turns play queued scripts through the fake engine CLI,
/// recording every [`TurnSpec`] it is asked to run.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent capability knobs tests arm one at a time"
)]
pub(crate) struct ScriptEngine {
    id: String,
    domains: Vec<String>,
    /// The context window reported for every model; `None` arms no
    /// context-budget ladder.
    window: Option<u64>,
    /// Per-model window overrides. When set, `context_window` looks the
    /// model up here (a miss falls back to `default_window`, else reports
    /// no window) instead of `window`, so a test can give two models
    /// different windows and watch a rebind rescale the ladder.
    model_windows: Option<BTreeMap<String, u64>>,
    /// The window a model missing from `model_windows` falls back to.
    default_window: Option<u64>,
    /// Whether the engine claims a steer-file channel for mid-turn
    /// escalation delivery.
    steer: bool,
    /// The engine-settings file content the engine declares for execs
    /// without an armed ladder; `None` mirrors an empty surface.
    settings: Option<String>,
    /// The steer capability the engine advertises; none/none by default.
    steer_advert: SteerAdvert,
    /// Texts the parsers' steer channels received; native texts record
    /// as `<key>:<text>`.
    steered_texts: Arc<Mutex<Vec<String>>>,
    /// The ladder steps handed to the parsers, which take none of them.
    steps: Arc<Mutex<Vec<String>>>,
    /// Whether the parsers' `steer_text` channel refuses every text, as
    /// a turn whose engine cannot take input mid-turn after all.
    refuses_steer: bool,
    /// Question resolutions the parsers received: `<id>=<answers>` for
    /// an answer, `<id>:expired` for a `ttl_s` expiry.
    question_resolutions: Arc<Mutex<Vec<String>>>,
    /// Builds each turn's parser; `None` uses the fake parser.
    parser: Option<fn() -> Box<dyn TurnParser>>,
    /// Whether watched turns run the codex app-server drive: the engine
    /// reports its window at runtime, watched turns parse through
    /// [`CodexAppServerParser`], and the exec keeps stdin open for the
    /// drive's frames.
    app_server: bool,
    claude: bool,
    /// Whether watched turns run the grok ACP drive: watched turns parse
    /// through [`GrokAcpParser`] and the exec keeps stdin open for frames.
    grok_acp: bool,
    opencode: Option<OpenCodeMode>,
    /// Whether every turn runs the antigravity ACP drive: it parses through
    /// [`AntigravityAcpParser`] and the exec keeps stdin open for frames.
    antigravity_acp: bool,
    /// Whether the engine reports its context window at runtime through
    /// the parser, so a static-windowed ladder rescales when the parsed
    /// stream reports one. Independent of the app-server drive.
    runtime_window: bool,
    /// The tool-restriction surface the engine claims; `None` mirrors an
    /// engine with no per-invocation restriction mechanism.
    surface: Option<ToolSurface>,
    /// The per-input cap the engine claims; `None` mirrors an engine with
    /// no input-channel cap.
    input_cap: Option<InputCap>,
    /// Whether the engine claims to put a definition's extra ahead of the
    /// first prompt of a conversation.
    extra_in_prompt: bool,
    /// The per-call shell ceiling the engine attests; `None` mirrors an
    /// engine with no verified shell-timeout knob.
    shell_ceiling: Option<u64>,
    /// Whether the engine declares per-turn cost reporting; scripted
    /// usage may carry `cost_usd`, so the default declares it.
    reports_cost: bool,
    /// Whether the fake parser returns each turn's scripted usage as the
    /// engine's reported session totals too, standing in for an engine
    /// whose report is cumulative across invocations.
    reports_totals: bool,
    carry_ack: CarryAck,
    /// Whether the fake parser accepts an engine-level interrupt, so the
    /// turn keeps streaming and its script reports how it ended.
    accepts_interrupt: bool,
    before_finish: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Reserved env keys the engine declares beyond [`SCRIPT_ENV`].
    extra_reserved: Vec<String>,
    /// Whether each turn declares one per-agent prompt file through
    /// `turn_files`, its content the turn's prompt.
    turn_files: bool,
    /// Base-URL env keys the engine declares.
    base_urls: &'static [&'static str],
    /// The adapter this engine delegates session-file authoring and
    /// the kit-skills target to; rig tests use it to watch a driven
    /// turn re-author them.
    files_adapter: Option<Arc<dyn Engine>>,
    scripts: Mutex<VecDeque<String>>,
    specs: Mutex<Vec<TurnSpec>>,
}

/// The surfaced fake engine's standard allowlist.
pub(crate) const FAKE_STANDARD: [&str; 4] = ["Shell", "Read", "Write", "Search"];

/// The surfaced fake engine's containment disallow list.
pub(crate) const FAKE_CONTAINMENT: [&str; 2] = ["Subagent", "Plan"];

impl ScriptEngine {
    pub(crate) fn before_finish(
        mut self: Arc<Self>,
        hook: impl Fn() + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().before_finish = Some(Arc::new(hook));
        self
    }

    pub(crate) fn new(scripts: &[String]) -> Arc<Self> {
        Self::configured("fake", &[], scripts)
    }

    /// The baseline every constructor starts from: id `fake`, no
    /// domains, no window, no cap, the fake parser.
    fn base(scripts: &[String]) -> Self {
        Self {
            id: "fake".to_owned(),
            domains: Vec::new(),
            window: None,
            model_windows: None,
            default_window: None,
            steer: false,
            settings: None,
            steer_advert: SteerAdvert::default(),
            steered_texts: Arc::new(Mutex::new(Vec::new())),
            steps: Arc::new(Mutex::new(Vec::new())),
            refuses_steer: false,
            question_resolutions: Arc::new(Mutex::new(Vec::new())),
            parser: None,
            app_server: false,
            claude: false,
            grok_acp: false,
            opencode: None,
            antigravity_acp: false,
            runtime_window: false,
            surface: None,
            input_cap: None,
            extra_in_prompt: false,
            shell_ceiling: None,
            reports_cost: true,
            reports_totals: false,
            carry_ack: CarryAck::Spawn,
            accepts_interrupt: false,
            before_finish: None,
            extra_reserved: Vec::new(),
            turn_files: false,
            base_urls: &[],
            files_adapter: None,
            scripts: Mutex::new(scripts.iter().cloned().collect()),
            specs: Mutex::new(Vec::new()),
        }
    }

    /// An engine with its own id and provider domains.
    pub(crate) fn configured(id: &str, domains: &[&str], scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            domains: domains.iter().map(|d| (*d).to_owned()).collect(),
            ..Self::base(scripts)
        })
    }

    /// An engine with its own id and a fixed context window, so one
    /// session can run agents on two engines whose ladders scale to
    /// different windows.
    pub(crate) fn configured_windowed(id: &str, window: u64, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            window: Some(window),
            ..Self::base(scripts)
        })
    }

    /// Sets the window a model missing from the per-model map falls
    /// back to; call on a freshly built engine, before it is shared.
    pub(crate) fn with_default_window(mut self: Arc<Self>, window: u64) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().default_window = Some(window);
        self
    }

    /// Adds a per-input cap; call on a freshly built engine, before it is
    /// shared.
    pub(crate) fn with_input_cap(mut self: Arc<Self>, cap: InputCap) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().input_cap = Some(cap);
        self
    }

    /// Claims to put a definition's extra ahead of the first prompt of a
    /// conversation; call on a freshly built engine, before it is shared.
    pub(crate) fn with_extra_in_prompt(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().extra_in_prompt = true;
        self
    }

    /// Attests a per-call shell ceiling, so a test can watch the
    /// prologue render the numeric timeout sentence; call on a freshly
    /// built engine, before it is shared.
    pub(crate) fn with_shell_ceiling(mut self: Arc<Self>, seconds: u64) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().shell_ceiling = Some(seconds);
        self
    }

    /// Declares no per-turn cost reporting, mirroring an engine like
    /// codex whose usage carries tokens only; call on a freshly built
    /// engine, before it is shared.
    pub(crate) fn without_cost_reporting(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().reports_cost = false;
        self
    }

    /// Returns each turn's scripted usage as the reported session totals
    /// as well; call on a freshly built engine, before it is shared.
    pub(crate) fn with_reported_totals(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().reports_totals = true;
        self
    }

    /// Waits for a prompt acknowledgement that the script never sends.
    pub(crate) fn holding_carry(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().carry_ack = CarryAck::Pending;
        self
    }

    /// Accepts an engine-level interrupt instead of having the turn
    /// process terminated; call on a freshly built engine, before it is
    /// shared.
    pub(crate) fn accepting_interrupts(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().accepts_interrupt = true;
        self
    }

    /// Delegates session-file authoring and the kit-skills target to
    /// the codex adapter, so rig tests can watch the files each
    /// authoring pass writes; call on a freshly built engine, before
    /// it is shared.
    pub(crate) fn with_codex_session_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().files_adapter =
            Some(Arc::new(ctx::engine::codex::CodexEngine::new()));
        self
    }

    /// Delegates session-file authoring and the kit-skills target to
    /// the claude adapter, so rig tests can watch a driven turn
    /// re-author the kit MCP config and plugin directory; call on a
    /// freshly built engine, before it is shared.
    pub(crate) fn with_claude_session_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().files_adapter =
            Some(Arc::new(ctx::engine::claude::ClaudeEngine::new()));
        self
    }

    /// Delegates session-file authoring to the opencode adapter, so rig
    /// tests can watch the session-owned `prologue.md` its inline
    /// config's `instructions` key names; call on a freshly built
    /// engine, before it is shared.
    pub(crate) fn with_opencode_session_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().files_adapter =
            Some(Arc::new(ctx::engine::opencode::OpencodeEngine::new()));
        self
    }

    /// Delegates session-file authoring to the grok adapter, so rig
    /// tests can watch the session-owned `config.toml` it authors; call
    /// on a freshly built engine, before it is shared.
    pub(crate) fn with_grok_session_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().files_adapter =
            Some(Arc::new(ctx::engine::grok::GrokEngine::new()));
        self
    }

    /// Delegates session-file authoring to the antigravity adapter, so
    /// rig tests can watch the session-owned `settings.json` it authors;
    /// call on a freshly built engine, before it is shared.
    pub(crate) fn with_antigravity_session_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().files_adapter =
            Some(Arc::new(ctx::engine::antigravity::AntigravityEngine::new()));
        self
    }

    /// Declares an engine-settings file with the given content, so a
    /// test can watch ladder-less execs author and load it; call on a
    /// freshly built engine, before it is shared.
    pub(crate) fn with_settings_file(mut self: Arc<Self>, content: &str) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().settings = Some(content.to_owned());
        self
    }

    /// Advertises a steer capability; call on a freshly built engine,
    /// before it is shared. Texts injected through the parsers'
    /// `steer_text` channel land in [`ScriptEngine::steered_texts`].
    pub(crate) fn with_steer_advert(mut self: Arc<Self>, advert: SteerAdvert) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().steer_advert = advert;
        self
    }

    /// Makes the parsers' `steer_text` channel refuse every text; call
    /// on a freshly built engine, before it is shared.
    pub(crate) fn refusing_steer(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().refuses_steer = true;
        self
    }

    /// The texts the parsers' `steer_text` channel received so far.
    pub(crate) fn steered_texts(&self) -> Vec<String> {
        self.steered_texts.lock().unwrap().clone()
    }

    /// The ladder steps handed to the parsers so far.
    pub(crate) fn steps(&self) -> Vec<String> {
        self.steps.lock().unwrap().clone()
    }

    /// The question resolutions the parsers received, in order.
    pub(crate) fn question_resolutions(&self) -> Vec<String> {
        self.question_resolutions.lock().unwrap().clone()
    }

    /// Adds an adapter-declared reserved env key beyond [`SCRIPT_ENV`];
    /// call on a freshly built engine, before it is shared.
    pub(crate) fn with_reserved_key(mut self: Arc<Self>, key: &str) -> Arc<Self> {
        Arc::get_mut(&mut self)
            .unwrap()
            .extra_reserved
            .push(key.to_owned());
        self
    }

    /// Declares one `prompt-<agent>.txt` turn file per exec, its
    /// content the turn's prompt, so a test can watch the turn driver
    /// materialize it before the process spawns; call on a freshly
    /// built engine, before it is shared.
    pub(crate) fn with_turn_files(mut self: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().turn_files = true;
        self
    }

    /// Declares the engine's base-URL env keys; call on a freshly built
    /// engine, before it is shared.
    pub(crate) fn with_base_url_keys(
        mut self: Arc<Self>,
        keys: &'static [&'static str],
    ) -> Arc<Self> {
        Arc::get_mut(&mut self).unwrap().base_urls = keys;
        self
    }

    /// An engine with its own id and a tool-restriction surface
    /// ([`FAKE_STANDARD`] / [`FAKE_CONTAINMENT`]), so definition `tools`
    /// lists validate and ride its turns.
    pub(crate) fn surfaced(id: &str, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            surface: Some(ToolSurface {
                standard: &FAKE_STANDARD,
                containment: &FAKE_CONTAINMENT,
            }),
            ..Self::base(scripts)
        })
    }

    /// An engine whose turns parse through the codex normalizer, so
    /// codex stream and stderr shapes drive the session layer end to
    /// end; the scripts must play codex-shaped output.
    pub(crate) fn codex_parsed(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            parser: Some(|| Box::new(ctx::engine::codex::CodexParser::default())),
            ..Self::base(scripts)
        })
    }

    /// An engine whose turns parse through the opencode normalizer, so
    /// opencode stream and stderr shapes drive the session layer end to
    /// end; the scripts must play opencode-shaped output.
    pub(crate) fn opencode_parsed(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            parser: Some(|| Box::new(ctx::engine::opencode::OpencodeParser::default())),
            ..Self::base(scripts)
        })
    }

    pub(crate) fn opencode_run(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            opencode: Some(OpenCodeMode::Run),
            ..Self::base(scripts)
        })
    }

    /// An engine whose turns parse through the grok normalizer, so
    /// grok stream and stderr shapes drive the session layer end to
    /// end; the scripts must play grok-shaped output.
    pub(crate) fn grok_parsed(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            parser: Some(|| Box::new(ctx::engine::grok::GrokParser::default())),
            ..Self::base(scripts)
        })
    }

    /// An engine whose turns parse through the real claude normalizer and
    /// report their context window at runtime, so a captured claude
    /// stream drives divergence detection and the ladder rescale end to
    /// end. The static `window` stands in for the name-derived arm-time
    /// value the runtime `contextWindow` corrects; the scripts must play
    /// claude stream-json output.
    pub(crate) fn claude_parsed(window: u64, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            claude: true,
            window: Some(window),
            runtime_window: true,
            ..Self::base(scripts)
        })
    }

    /// An engine reporting a fixed context window, optionally claiming a
    /// steer-file channel.
    pub(crate) fn windowed(window: u64, steer: bool, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            window: Some(window),
            steer,
            ..Self::base(scripts)
        })
    }

    /// An engine reporting a distinct context window per model, so a test
    /// can watch a model rebind rescale the ladder. A model absent from
    /// the map reports the `with_default_window` fallback when set, else
    /// no window.
    pub(crate) fn windowed_by_model(
        windows: &[(&str, u64)],
        steer: bool,
        scripts: &[String],
    ) -> Arc<Self> {
        Arc::new(Self {
            model_windows: Some(windows.iter().map(|(m, w)| ((*m).to_owned(), *w)).collect()),
            steer,
            ..Self::base(scripts)
        })
    }

    /// An engine mirroring the codex app-server drive: no static window,
    /// a runtime-reported one instead, watched turns parsed through the
    /// real [`CodexAppServerParser`] over app-server-shaped scripts.
    pub(crate) fn app_server(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            app_server: true,
            ..Self::base(scripts)
        })
    }

    /// The codex app-server mirror under its own id, so it can sit
    /// beside another engine in one rig.
    pub(crate) fn app_server_named(id: &str, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            app_server: true,
            ..Self::base(scripts)
        })
    }

    /// An engine mirroring the grok ACP drive: watched turns parse
    /// through [`GrokAcpParser`] over ACP-shaped scripts with stdin open.
    pub(crate) fn grok_acp(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            grok_acp: true,
            window: Some(500_000),
            ..Self::base(scripts)
        })
    }

    /// An engine mirroring the opencode ACP drive: watched turns parse
    /// through [`OpencodeAcpParser`] over ACP-shaped scripts with stdin
    /// open and runtime-reported window.
    pub(crate) fn opencode_acp(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            opencode: Some(OpenCodeMode::Acp),
            ..Self::base(scripts)
        })
    }

    /// An engine mirroring the antigravity ACP drive: every turn parses
    /// through [`AntigravityAcpParser`] over ACP-shaped scripts with stdin
    /// open and a runtime-reported window.
    pub(crate) fn antigravity_acp(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            antigravity_acp: true,
            runtime_window: true,
            ..Self::base(scripts)
        })
    }

    /// Gives the engine another id; call on a freshly built engine, before
    /// it is shared.
    pub(crate) fn named(mut self: Arc<Self>, id: &str) -> Arc<Self> {
        id.clone_into(&mut Arc::get_mut(&mut self).unwrap().id);
        self
    }

    pub(crate) fn specs(&self) -> Vec<TurnSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl Engine for ScriptEngine {
    fn id(&self) -> EngineId {
        EngineId::new(&self.id)
    }

    fn provider_domains(&self) -> Vec<String> {
        self.domains.clone()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        self.specs.lock().unwrap().push(t.clone());
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| lines(&[EXIT_OK]));
        let native = !self.app_server && self.steer_advert.native == Some(SteerClass::Injected);
        let script = if native {
            format!("{script}#drain\n")
        } else {
            script
        };
        let mut argv = vec!["ctx-fake-engine".to_owned()];
        if let Some(session) = &t.engine_session {
            argv.push("--resume".to_owned());
            argv.push(session.clone());
        }
        ExecSpec::Sandbox {
            argv,
            env: vec![(SCRIPT_ENV.to_owned(), script)],
            cwd: None,
            stdin: None,
            // Interactive scripts consume the drive's frames on stdin.
            interactive: native
                || self.app_server
                || self.grok_acp
                || self.opencode == Some(OpenCodeMode::Acp)
                || self.antigravity_acp,
            tty: false,
        }
    }

    fn turn_files(&self, t: &TurnSpec) -> Vec<SessionFile> {
        if !self.turn_files {
            return Vec::new();
        }
        vec![SessionFile {
            name: format!("prompt-{}.txt", t.agent),
            content: t.prompt.clone(),
        }]
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        match self.parser {
            Some(build) => build(),
            None => Box::new(SteerRecordingParser {
                inner: FakeParser::default(),
                frames: Vec::new(),
                steered: Arc::clone(&self.steered_texts),
                steps: Arc::clone(&self.steps),
                refuses: self.refuses_steer,
                resolutions: Arc::clone(&self.question_resolutions),
                reports_totals: self.reports_totals,
                carry_ack: self.carry_ack,
                accepts_interrupt: self.accepts_interrupt,
                before_finish: self.before_finish.clone(),
            }),
        }
    }

    fn steer_advert(&self) -> SteerAdvert {
        self.steer_advert
    }

    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        // Mirrors the codex shape: the drive's steer channel exists
        // only on watched turns, so unwatched turns advertise nothing.
        if (self.app_server || self.grok_acp || self.opencode == Some(OpenCodeMode::Acp))
            && !t.watched
        {
            return SteerAdvert::default();
        }
        self.steer_advert
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        if self.claude {
            ctx::engine::claude::ClaudeEngine::new().turn_parser(t)
        } else if self.app_server && t.watched {
            Box::new(ctx::engine::codex::CodexAppServerParser::new(t))
        } else if self.grok_acp && t.watched {
            Box::new(ctx::engine::grok::GrokAcpParser::new(t))
        } else if self.opencode == Some(OpenCodeMode::Acp)
            && t.watched
            && !t.prompt.trim_start().starts_with('/')
        {
            Box::new(ctx::engine::opencode::OpencodeAcpParser::new(t))
        } else if self.opencode.is_some() {
            Box::new(ctx::engine::opencode::OpencodeParser::new(t))
        } else if self.antigravity_acp {
            Box::new(ctx::engine::antigravity::AntigravityAcpParser::new(t))
        } else {
            self.parser()
        }
    }

    fn runtime_window(&self) -> bool {
        self.app_server || self.opencode == Some(OpenCodeMode::Acp) || self.runtime_window
    }

    fn tool_surface(&self) -> Option<ToolSurface> {
        self.surface
    }

    fn input_cap(&self) -> Option<InputCap> {
        self.input_cap
    }

    fn extra_in_prompt(&self) -> bool {
        self.extra_in_prompt
    }

    fn shell_ceiling_s(&self, _tool_timeout_s: u64) -> Option<u64> {
        self.shell_ceiling
    }

    fn reports_cost(&self) -> bool {
        self.reports_cost
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        match &self.model_windows {
            Some(map) => map.get(model).copied().or(self.default_window),
            None => self.window,
        }
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        let mut keys = vec![SCRIPT_ENV.to_owned()];
        keys.extend(self.extra_reserved.iter().cloned());
        keys
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        self.base_urls
    }

    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        resolve_fork_transcript(state_dir, native_id)
    }

    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        plant_fork_prefix(prefix, dst_state_dir)
    }

    fn session_files(
        &self,
        prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<ctx::engine::SessionFile> {
        self.files_adapter
            .as_ref()
            .map_or_else(Vec::new, |adapter| {
                adapter.session_files(prologue, kit, auth)
            })
    }

    fn kit_skills_dir(&self, kit_name: &str) -> Option<String> {
        self.files_adapter
            .as_ref()
            .and_then(|adapter| adapter.kit_skills_dir(kit_name))
    }

    fn steer_files(&self, agent: &str, _hook: Option<PermissionHook>) -> Option<SteerFiles> {
        if !self.steer {
            return None;
        }
        Some(SteerFiles {
            settings_name: format!("ladder-{agent}.settings.json"),
            settings: "{}".to_owned(),
            state_name: format!("ladder-{agent}.state.json"),
            ack_name: format!("ladder-{agent}.ack.json"),
            settings_container: format!("/ctx/sock/ladder-{agent}.settings.json"),
        })
    }

    /// The configured content, else, for an agent holding the ask mode,
    /// a stand-in naming the permission hook's timeout.
    fn settings_file(
        &self,
        agent: &str,
        hook: Option<PermissionHook>,
        _budget_armed: bool,
    ) -> Option<ctx::engine::SettingsFile> {
        let content = match (&self.settings, hook) {
            (Some(content), _) => content.clone(),
            (None, Some(hook)) => format!("{{\"permission_hook_timeout_s\":{}}}", hook.timeout_s),
            (None, None) => return None,
        };
        Some(ctx::engine::SettingsFile {
            name: format!("settings-{agent}.json"),
            content,
            container: format!("/ctx/sock/settings-{agent}.json"),
        })
    }

    async fn login(&self, _l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Err(EngineError::Unsupported {
            op: "login".to_owned(),
        })
    }

    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Ok(AuthStatus::Authenticated)
    }

    async fn account(&self, _p: &Profile) -> AccountInfo {
        AccountInfo::default()
    }

    async fn models(&self, _p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        Ok(Vec::new())
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Ok(UsageInfo::default())
    }

    async fn logout(&self, _p: &Profile) -> Result<(), EngineError> {
        Ok(())
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Ok(HealthReport {
            ok: true,
            detail: None,
        })
    }
}

#[derive(Clone, Copy)]
enum CarryAck {
    Spawn,
    Pending,
}

/// The fake parser plus recording `steer_text`/`steer_native_text`
/// channels, so a test can prove an injected steer reached the engine
/// seam; native texts record as `<key>:<text>`.
struct SteerRecordingParser {
    inner: FakeParser,
    frames: Vec<String>,
    steered: Arc<Mutex<Vec<String>>>,
    steps: Arc<Mutex<Vec<String>>>,
    refuses: bool,
    resolutions: Arc<Mutex<Vec<String>>>,
    reports_totals: bool,
    carry_ack: CarryAck,
    accepts_interrupt: bool,
    before_finish: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl TurnParser for SteerRecordingParser {
    fn reports_carry(&self) -> bool {
        matches!(self.carry_ack, CarryAck::Pending)
    }

    fn feed_line(&mut self, line: &str) -> Vec<ctx::wire::Event> {
        self.inner.feed_line(line)
    }

    fn engine_session(&self) -> Option<String> {
        self.inner.engine_session()
    }

    fn occupancy(&self) -> Option<u64> {
        self.inner.occupancy()
    }

    fn steer(&mut self, _step: u64, message: &str) -> bool {
        self.steps.lock().unwrap().push(message.to_owned());
        false
    }

    fn steer_text(&mut self, text: &str) -> bool {
        if self.refuses {
            return false;
        }
        self.steered.lock().unwrap().push(text.to_owned());
        true
    }

    fn steer_native_text(&mut self, key: &str, text: &str) -> bool {
        self.frames.push(format!("{key}:{text}"));
        self.steered.lock().unwrap().push(format!("{key}:{text}"));
        true
    }

    fn take_stdin(&mut self) -> Vec<String> {
        std::mem::take(&mut self.frames)
    }

    fn interrupt(&mut self) -> bool {
        self.accepts_interrupt
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        self.inner.take_native_ops()
    }

    fn take_questions(&mut self) -> Vec<ctx::engine::NativeQuestion> {
        self.inner.take_questions()
    }

    fn answer_question(&mut self, id: &str, answers: &serde_json::Value) -> bool {
        let known = self.inner.answer_question(id, answers);
        if known {
            self.resolutions
                .lock()
                .unwrap()
                .push(format!("{id}={answers}"));
        }
        known
    }

    fn expire_question(&mut self, id: &str) -> bool {
        let known = self.inner.expire_question(id);
        if known {
            self.resolutions
                .lock()
                .unwrap()
                .push(format!("{id}:expired"));
        }
        known
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<ctx::wire::Event> {
        self.inner.feed_transcript_line(key, line)
    }

    fn own_transcript(&self) -> Option<String> {
        self.inner.own_transcript()
    }

    fn deadline(&self) -> Option<tokio::time::Instant> {
        self.inner.deadline()
    }

    fn on_deadline(&mut self) -> Vec<ctx::wire::Event> {
        self.inner.on_deadline()
    }

    fn background_wait(&self) -> bool {
        self.inner.background_wait()
    }

    fn answer_waiting(&self) -> bool {
        self.inner.answer_waiting()
    }

    fn turn_over(&self) -> bool {
        self.inner.turn_over()
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        if let Some(before_finish) = self.before_finish {
            before_finish();
        }
        let mut outcome = Box::new(self.inner).finish();
        if self.reports_totals {
            outcome.reported_totals.clone_from(&outcome.usage);
        }
        outcome
    }
}

/// Runs turns locally while recording every [`ExecSpec`], so tests can
/// assert what reached the exec env.
pub(crate) struct RecordingRunner {
    inner: LocalProcessRunner,
    specs: Mutex<Vec<ExecSpec>>,
    /// The numbers of the spawns that fail, counted from 1.
    failing: Mutex<BTreeSet<usize>>,
    /// The names of the open gates.
    gates: watch::Sender<BTreeSet<String>>,
    fail_next: AtomicBool,
    park_next: AtomicBool,
    /// A file to snapshot at each spawn, with the snapshots taken.
    probe: Mutex<Option<PathBuf>>,
    probed: Mutex<Vec<Option<String>>>,
}

impl RecordingRunner {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: LocalProcessRunner::with_bin_dir(bin_dir()),
            specs: Mutex::new(Vec::new()),
            failing: Mutex::new(BTreeSet::new()),
            gates: watch::Sender::new(BTreeSet::new()),
            fail_next: AtomicBool::new(false),
            park_next: AtomicBool::new(false),
            probe: Mutex::new(None),
            probed: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn specs(&self) -> Vec<ExecSpec> {
        self.specs.lock().unwrap().clone()
    }

    /// Makes the spawn with that number, counted from 1, fail as
    /// [`Self::fail_next_spawn`] does.
    pub(crate) fn fail_spawn(&self, number: usize) {
        self.failing.lock().unwrap().insert(number);
    }

    /// Lets every turn past its [`gate_line`] of that name.
    pub(crate) fn open_gate(&self, name: &str) {
        self.gates.send_modify(|open| {
            open.insert(name.to_owned());
        });
    }

    /// Makes the next spawn fail before a process exists, so that turn
    /// ends `NotRun`; it fires once, later spawns run normally.
    pub(crate) fn fail_next_spawn(&self) {
        self.fail_next.store(true, Ordering::SeqCst);
    }

    /// Makes the next spawn park until its turn is cancelled, standing
    /// in for a sandbox provision that outlasts the turn; it fires once,
    /// later spawns run normally.
    pub(crate) fn park_next_spawn(&self) {
        self.park_next.store(true, Ordering::SeqCst);
    }

    /// Snapshots the named file at each later spawn, so a test can
    /// prove a turn file is on disk, complete, before its process
    /// starts.
    pub(crate) fn probe_file_at_spawn(&self, path: PathBuf) {
        *self.probe.lock().unwrap() = Some(path);
    }

    /// The probed file's content at each spawn since the probe was
    /// set; `None` records a spawn with the file absent.
    pub(crate) fn probed(&self) -> Vec<Option<String>> {
        self.probed.lock().unwrap().clone()
    }
}

#[async_trait]
impl ProcessRunner for RecordingRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        if let Some(path) = self.probe.lock().unwrap().clone() {
            let content = std::fs::read_to_string(path).ok();
            self.probed.lock().unwrap().push(content);
        }
        let number = {
            let mut specs = self.specs.lock().unwrap();
            specs.push(spec.clone());
            specs.len()
        };
        if self.failing.lock().unwrap().contains(&number)
            || self.fail_next.swap(false, Ordering::SeqCst)
        {
            return Err(ProcessError::NoProcess);
        }
        if self.park_next.swap(false, Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        Ok(Box::new(GatedProcess {
            inner: self.inner.spawn(sid, spec).await?,
            gates: self.gates.subscribe(),
            closed: None,
        }))
    }
}

/// A script line that holds the turn's output back until the test opens
/// the gate with [`RecordingRunner::open_gate`]. The parser never sees it.
pub(crate) fn gate_line(name: &str) -> String {
    format!("{GATE}{name}")
}

const GATE: &str = "gate ";

struct GatedProcess {
    inner: Box<dyn RunningProcess>,
    gates: watch::Receiver<BTreeSet<String>>,
    /// The gate the output has reached.
    closed: Option<String>,
}

#[async_trait]
impl RunningProcess for GatedProcess {
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        loop {
            // The turn loop drops this future at will, so a gate stays
            // recorded until it is open.
            if let Some(name) = &self.closed {
                let opened = self.gates.wait_for(|open| open.contains(name)).await;
                drop(opened.unwrap());
                self.closed = None;
            }
            let line = self.inner.next_line().await?;
            match line.as_ref().and_then(|line| line.text.strip_prefix(GATE)) {
                Some(name) => self.closed = Some(name.to_owned()),
                None => return Ok(line),
            }
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.inner.write_stdin(bytes).await
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.inner.write_stdin_confirmed(bytes).await
    }

    async fn wait(&mut self) -> std::io::Result<bool> {
        self.inner.wait().await
    }

    async fn terminate(&mut self) {
        self.inner.terminate().await;
    }
}

/// Runs turns locally, wrapping the process of an armed spawn so its
/// `terminate` parks until [`HoldingRunner::release`]. A cancelled turn
/// sends its end report only after terminate returns, so a test can
/// hold that report in flight across later session commands.
pub(crate) struct HoldingRunner {
    inner: LocalProcessRunner,
    gate: Arc<Semaphore>,
    /// Holds a permit for each terminate that has begun.
    begun: Arc<Semaphore>,
    hold_next: AtomicBool,
}

impl HoldingRunner {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: LocalProcessRunner::with_bin_dir(bin_dir()),
            gate: Arc::new(Semaphore::new(0)),
            begun: Arc::new(Semaphore::new(0)),
            hold_next: AtomicBool::new(false),
        })
    }

    /// Arms the hold for the next spawned process.
    pub(crate) fn hold_next_spawn(&self) {
        self.hold_next.store(true, Ordering::SeqCst);
    }

    /// Waits until a held process is being terminated.
    pub(crate) async fn terminating(&self) {
        let begun = tokio::time::timeout(Duration::from_secs(10), self.begun.acquire());
        let begun = begun.await.expect("nothing was terminated");
        begun.unwrap().forget();
    }

    /// Lets one parked terminate proceed.
    pub(crate) fn release(&self) {
        self.gate.add_permits(1);
    }
}

#[async_trait]
impl ProcessRunner for HoldingRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let process = self.inner.spawn(sid, spec).await?;
        if self.hold_next.swap(false, Ordering::SeqCst) {
            return Ok(Box::new(HoldingProcess {
                inner: process,
                gate: Arc::clone(&self.gate),
                begun: Arc::clone(&self.begun),
            }));
        }
        Ok(process)
    }
}

struct HoldingProcess {
    inner: Box<dyn RunningProcess>,
    gate: Arc<Semaphore>,
    begun: Arc<Semaphore>,
}

#[async_trait]
impl RunningProcess for HoldingProcess {
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        self.inner.next_line().await
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.inner.write_stdin(bytes).await
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.inner.write_stdin_confirmed(bytes).await
    }

    async fn wait(&mut self) -> std::io::Result<bool> {
        self.inner.wait().await
    }

    async fn terminate(&mut self) {
        self.begun.add_permits(1);
        self.gate.acquire().await.unwrap().forget();
        self.inner.terminate().await;
    }
}

/// A two-engine rig (alpha primary) whose turns run through a
/// [`HoldingRunner`].
pub(crate) struct HoldingRig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) harness: Arc<HarnessServer>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) runner: Arc<HoldingRunner>,
    _dir: tempfile::TempDir,
}

pub(crate) fn holding_two_engine_rig(
    alpha: &Arc<ScriptEngine>,
    beta: &Arc<ScriptEngine>,
) -> HoldingRig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let runner = HoldingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(alpha) as Arc<dyn Engine>);
    manager.register_engine(Arc::clone(beta) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    HoldingRig {
        manager,
        harness,
        store,
        runner,
        _dir: dir,
    }
}

/// The workspace binary directory the test executable was built into.
pub(crate) fn bin_dir() -> PathBuf {
    let mut dir = std::env::current_exe().unwrap();
    dir.pop();
    dir.pop();
    dir
}

pub(crate) struct Rig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) harness: Arc<HarnessServer>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) engine: Arc<ScriptEngine>,
    pub(crate) runner: Arc<RecordingRunner>,
    dir: tempfile::TempDir,
}

/// One policy second in test blocking windows.
pub(crate) const BLOCK_UNIT: Duration = Duration::from_millis(20);

pub(crate) fn rig(scripts: &[String]) -> Rig {
    rig_with(
        ScriptEngine::new(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

pub(crate) fn rig_with(
    engine: Arc<ScriptEngine>,
    mut manager_config: ManagerConfig,
    harness_config: HarnessConfig,
) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    // The rig dir doubles as the daemon state dir unless the config
    // names one, so profile files resolve against it.
    if manager_config.state_dir.as_os_str().is_empty() {
        dir.path().clone_into(&mut manager_config.state_dir);
    }
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let runner = RecordingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        manager_config,
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        harness_config,
    ));
    Rig {
        manager,
        harness,
        store,
        engine,
        runner,
        dir,
    }
}

/// Windows for the two engines of a [`two_engine_rig`]; the default
/// ceiling of 0.5 gives C = 500 for alpha and C = 1000 for beta.
pub(crate) const ALPHA_WINDOW: u64 = 1000;
pub(crate) const BETA_WINDOW: u64 = 2000;

/// A rig serving both engines, alpha as the primary.
pub(crate) fn two_engine_rig(
    alpha: &Arc<ScriptEngine>,
    beta: &Arc<ScriptEngine>,
    manager: ManagerConfig,
    harness: HarnessConfig,
) -> Rig {
    let rig = rig_with(Arc::clone(alpha), manager, harness);
    rig.manager
        .register_engine(Arc::clone(beta) as Arc<dyn Engine>);
    rig
}

/// A create spec whose root runs on alpha with the other engine also
/// profiled.
pub(crate) fn two_engine_spec(prompt: &str, other: &str) -> SessionCreate {
    let mut spec = create_spec(prompt);
    "alpha".clone_into(&mut spec.engine);
    spec.profiles = BTreeMap::from([
        ("alpha".to_owned(), "default".to_owned()),
        (other.to_owned(), "default".to_owned()),
    ]);
    spec
}

/// A [`Store`] decorator that forces the two event-log failures the broken
/// path guards against: an event append and a raw-log open. It can also
/// stand in for a daemon killed at a chosen event, and hand out a raw log
/// over any writer. Each is armed on its own; everything else delegates to
/// the inner filesystem store.
pub(crate) struct FaultStore {
    inner: Arc<FsStore>,
    fail_append: AtomicBool,
    /// Arms `fail_append` at the first `rate.limited` append.
    fail_from_rate_limited: AtomicBool,
    fail_raw: AtomicBool,
    cap_next_events_after: Mutex<Option<u64>>,
    crash_at: Mutex<Option<Crash>>,
    crashed: AtomicBool,
    crash_notify: Notify,
    append_failed: Notify,
    next_raw: Mutex<Option<Box<dyn std::io::Write + Send>>>,
    fail_next_scan: AtomicBool,
    fail_next_suffix: AtomicBool,
    fail_checkpoint: AtomicBool,
    /// How many more turn starts have their queue write fail.
    failing_drains: AtomicUsize,
    fail_next_meta: AtomicBool,
    fail_metas: AtomicBool,
}

/// Where the daemon dies.
#[derive(Clone, Copy)]
struct Crash {
    /// Accepts the event it dies at.
    pick: fn(&Event) -> bool,
    point: CrashPoint,
}

#[derive(Clone, Copy)]
enum CrashPoint {
    FailOnce,
    FailAfterWrite,
    BeforeAppend,
    LostReply,
    AfterAppend,
}

impl FaultStore {
    pub(crate) fn new(inner: Arc<FsStore>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail_append: AtomicBool::new(false),
            fail_from_rate_limited: AtomicBool::new(false),
            fail_raw: AtomicBool::new(false),
            cap_next_events_after: Mutex::new(None),
            crash_at: Mutex::new(None),
            crashed: AtomicBool::new(false),
            crash_notify: Notify::new(),
            append_failed: Notify::new(),
            next_raw: Mutex::new(None),
            fail_next_scan: AtomicBool::new(false),
            fail_next_suffix: AtomicBool::new(false),
            fail_checkpoint: AtomicBool::new(false),
            failing_drains: AtomicUsize::new(0),
            fail_next_meta: AtomicBool::new(false),
            fail_metas: AtomicBool::new(false),
        })
    }

    pub(crate) fn fail_after_write(&self, pick: fn(&Event) -> bool) {
        *self.crash_at.lock().unwrap() = Some(Crash {
            pick,
            point: CrashPoint::FailAfterWrite,
        });
    }

    pub(crate) fn fail_once(&self, pick: fn(&Event) -> bool) {
        *self.crash_at.lock().unwrap() = Some(Crash {
            pick,
            point: CrashPoint::FailOnce,
        });
    }

    /// Stores nothing from the first event `pick` accepts on, as if the
    /// daemon was killed just before it.
    pub(crate) fn crash_before(&self, pick: fn(&Event) -> bool) {
        *self.crash_at.lock().unwrap() = Some(Crash {
            pick,
            point: CrashPoint::BeforeAppend,
        });
    }

    /// Stores nothing after the first event `pick` accepts, as if the
    /// daemon was killed right after it.
    pub(crate) fn crash_after(&self, pick: fn(&Event) -> bool) {
        *self.crash_at.lock().unwrap() = Some(Crash {
            pick,
            point: CrashPoint::LostReply,
        });
    }

    /// Returns the durable frame to the caller, then rejects all later
    /// event and metadata writes, including the next projection sync.
    pub(crate) fn crash_after_append(&self, pick: fn(&Event) -> bool) {
        *self.crash_at.lock().unwrap() = Some(Crash {
            pick,
            point: CrashPoint::AfterAppend,
        });
    }

    pub(crate) fn fail_checkpoint(&self) {
        self.fail_checkpoint.store(true, Ordering::SeqCst);
    }

    pub(crate) fn fail_next_meta(&self) {
        self.fail_next_meta.store(true, Ordering::SeqCst);
    }

    /// Stores nothing from now on, as if the daemon was killed here.
    pub(crate) fn crash(&self) {
        self.crashed.store(true, Ordering::SeqCst);
        self.crash_notify.notify_waiters();
    }

    pub(crate) fn crashed(&self) -> bool {
        self.crashed.load(Ordering::SeqCst)
    }

    pub(crate) async fn wait_for_append_failure(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.append_failed.notified())
            .await
            .expect("timed out waiting for an append failure");
    }

    pub(crate) async fn wait_for_crash(&self) {
        let notified = self.crash_notify.notified();
        if !self.crashed() {
            tokio::time::timeout(Duration::from_secs(10), notified)
                .await
                .expect("timed out waiting for the injected crash");
        }
    }

    /// Writes the next turn's raw log to `out`.
    pub(crate) fn write_next_raw_to(&self, out: impl std::io::Write + Send + 'static) {
        *self.next_raw.lock().unwrap() = Some(Box::new(out));
    }

    pub(crate) fn fail_next_suffix(&self) {
        self.fail_next_suffix.store(true, Ordering::SeqCst);
    }

    /// Makes the next [`Store::scan_events`] fail.
    pub(crate) fn fail_next_scan(&self) {
        self.fail_next_scan.store(true, Ordering::SeqCst);
    }

    /// Makes the first meta write after each of the next `turns`
    /// `turn.started` events fail; zero ends it.
    pub(crate) fn fail_drain_writes(&self, turns: usize) {
        self.failing_drains.store(turns, Ordering::SeqCst);
    }

    /// Makes [`Store::write_meta`] fail from now on, or work again.
    pub(crate) fn fail_metas(&self, fail: bool) {
        self.fail_metas.store(fail, Ordering::SeqCst);
    }

    /// Makes every later [`Store::append_event`] fail.
    pub(crate) fn fail_appends(&self) {
        self.fail_append.store(true, Ordering::SeqCst);
    }

    /// Makes the first `rate.limited` append fail, and every append
    /// after it.
    pub(crate) fn fail_from_rate_limited(&self) {
        self.fail_from_rate_limited.store(true, Ordering::SeqCst);
    }

    /// Makes every later [`Store::create_raw_turn`] fail.
    pub(crate) fn fail_raw_turns(&self) {
        self.fail_raw.store(true, Ordering::SeqCst);
    }

    /// Truncates the next [`Store::events_after`] result to frames with
    /// `seq <= max_seq`, then disarms. It fires once, so it caps only the read
    /// that consumes it and leaves later reads unchanged.
    pub(crate) fn cap_next_backfill(&self, max_seq: u64) {
        *self.cap_next_events_after.lock().unwrap() = Some(max_seq);
    }
}

fn injected_fault() -> StoreError {
    StoreError::Io {
        path: PathBuf::new(),
        source: std::io::Error::other("injected store fault"),
    }
}

impl Store for FaultStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        self.inner.create_session(sid, meta, shadow)
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_meta(sid)
    }

    fn read_checkpoint(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        if self.fail_checkpoint.swap(false, Ordering::SeqCst) {
            return Err(injected_fault());
        }
        self.inner.read_checkpoint(sid)
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        if self.crashed()
            || self.fail_metas.load(Ordering::SeqCst)
            || self.fail_next_meta.swap(false, Ordering::SeqCst)
        {
            return Err(injected_fault());
        }
        self.inner.write_meta(sid, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: ctx::store::EventDetails,
    ) -> Result<EventFrame, StoreError> {
        if self.crashed() {
            return Err(injected_fault());
        }
        let crash = *self.crash_at.lock().unwrap();
        if let Some(crash) = crash.filter(|crash| (crash.pick)(event)) {
            let result = match crash.point {
                CrashPoint::FailAfterWrite => {
                    self.crash_at.lock().unwrap().take();
                    self.inner.append_record(sid, event, details)?;
                    self.append_failed.notify_one();
                    return Err(injected_fault());
                }
                CrashPoint::FailOnce => {
                    self.crash_at.lock().unwrap().take();
                    self.append_failed.notify_one();
                    return Err(injected_fault());
                }
                CrashPoint::BeforeAppend => Err(injected_fault()),
                CrashPoint::LostReply => {
                    self.inner.append_record(sid, event, details)?;
                    Err(injected_fault())
                }
                CrashPoint::AfterAppend => Ok(self.inner.append_record(sid, event, details)?),
            };
            self.crash();
            return result;
        }
        let left = self.failing_drains.load(Ordering::SeqCst);
        if left > 0 && matches!(event, Event::TurnStarted(_)) {
            self.failing_drains.store(left - 1, Ordering::SeqCst);
            self.fail_next_meta.store(true, Ordering::SeqCst);
        }
        if self.fail_from_rate_limited.load(Ordering::SeqCst)
            && matches!(event, Event::RateLimited(_))
        {
            self.fail_append.store(true, Ordering::SeqCst);
        }
        if self.fail_append.load(Ordering::SeqCst) {
            return Err(injected_fault());
        }
        self.inner.append_record(sid, event, details)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        let mut frames = self.inner.events_after(sid, after_seq)?;
        if let Some(max_seq) = self.cap_next_events_after.lock().unwrap().take() {
            frames.retain(|frame| frame.seq <= max_seq);
        }
        Ok(frames)
    }

    fn scan_records(
        &self,
        sid: &str,
        after: Option<u64>,
        visit: &mut dyn FnMut(EventFrame, ctx::store::EventDetails) -> bool,
    ) -> Result<(), StoreError> {
        let fault = if after.is_some() {
            &self.fail_next_suffix
        } else {
            &self.fail_next_scan
        };
        if fault.swap(false, Ordering::SeqCst) {
            return Err(injected_fault());
        }
        self.inner.scan_records(sid, after, visit)
    }

    fn last_seq(&self, sid: &str) -> Result<u64, StoreError> {
        self.inner.last_seq(sid)
    }

    fn list_sessions(&self) -> Result<SessionListing, StoreError> {
        self.inner.list_sessions()
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        self.inner.delete_session(sid)
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        if self.fail_raw.load(Ordering::SeqCst) {
            return Err(injected_fault());
        }
        if let Some(out) = self.next_raw.lock().unwrap().take() {
            return Ok(RawTurn::new(PathBuf::from(turn), out));
        }
        self.inner.create_raw_turn(sid, turn)
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        self.inner.raw_turn_count(sid)
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        self.inner.run_dir(sid)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        self.inner.engine_state_dir(sid, engine)
    }
}

/// Pauses the first matching write on the blocking pool while turn
/// reports accumulate in the session task's inbox.
pub(crate) struct GateStore {
    inner: Arc<FsStore>,
    /// The text, injected input, finish message or kill reason to wait for.
    gate_text: String,
    armed: AtomicBool,
    parked: AtomicBool,
    release: (Mutex<bool>, Condvar),
}

impl GateStore {
    pub(crate) fn new(inner: Arc<FsStore>, gate_text: &str) -> Arc<Self> {
        Arc::new(Self {
            inner,
            gate_text: gate_text.to_owned(),
            armed: AtomicBool::new(true),
            parked: AtomicBool::new(false),
            release: (Mutex::new(false), Condvar::new()),
        })
    }

    fn park(&self, text: Option<&str>) {
        if text == Some(self.gate_text.as_str()) && self.armed.swap(false, Ordering::SeqCst) {
            self.parked.store(true, Ordering::SeqCst);
            let (open, cvar) = &self.release;
            let mut open = open.lock().unwrap();
            while !*open {
                open = cvar.wait(open).unwrap();
            }
        }
    }

    /// Whether the marked write has parked.
    pub(crate) fn parked(&self) -> bool {
        self.parked.load(Ordering::SeqCst)
    }

    /// Releases the parked write.
    pub(crate) fn release(&self) {
        let (open, cvar) = &self.release;
        *open.lock().unwrap() = true;
        cvar.notify_all();
    }
}

impl Store for GateStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        self.inner.create_session(sid, meta, shadow)
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_meta(sid)
    }

    fn read_checkpoint(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_checkpoint(sid)
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        self.park(meta.ending.as_deref());
        self.inner.write_meta(sid, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: ctx::store::EventDetails,
    ) -> Result<EventFrame, StoreError> {
        let text = match event {
            Event::AgentText(text) => Some(&text.text),
            Event::AgentFinished(end) => end.message.as_ref(),
            Event::AgentInput(input) if input.injected => Some(&input.text),
            _ => None,
        };
        self.park(text.map(String::as_str));
        self.inner.append_record(sid, event, details)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        self.inner.events_after(sid, after_seq)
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
        self.inner.list_sessions()
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        self.inner.delete_session(sid)
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        self.inner.create_raw_turn(sid, turn)
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        self.inner.raw_turn_count(sid)
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        self.inner.run_dir(sid)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        self.inner.engine_state_dir(sid, engine)
    }
}

/// A rig whose manager and harness share a [`GateStore`]; the inner
/// [`FsStore`] is exposed for polling reads that pass the gate.
pub(crate) struct GatedRig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) harness: Arc<HarnessServer>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) gate: Arc<GateStore>,
    pub(crate) runner: Arc<RecordingRunner>,
    pub(crate) engine: Arc<ScriptEngine>,
    _dir: tempfile::TempDir,
}

pub(crate) fn rig_gated(scripts: &[String], gate_text: &str) -> GatedRig {
    gated_engine(ScriptEngine::new(scripts), gate_text)
}

pub(crate) fn gated_engine(engine: Arc<ScriptEngine>, gate_text: &str) -> GatedRig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let gate = GateStore::new(Arc::clone(&store), gate_text);
    let runner = RecordingRunner::new();
    let mut config = ManagerConfig::default();
    dir.path().clone_into(&mut config.state_dir);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&gate) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        config,
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&gate) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    GatedRig {
        manager,
        harness,
        store,
        gate,
        runner,
        engine,
        _dir: dir,
    }
}

/// A [`Store`] decorator counting `events_after` reads. The carry
/// decision is the session task's only `events_after` caller, so a test
/// driving the manager directly can prove a turn boundary decided "no
/// carry" without reading the event log.
pub(crate) struct CountingStore {
    inner: Arc<FsStore>,
    events_after_reads: AtomicU64,
}

impl CountingStore {
    pub(crate) fn new(inner: Arc<FsStore>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            events_after_reads: AtomicU64::new(0),
        })
    }

    pub(crate) fn events_after_reads(&self) -> u64 {
        self.events_after_reads.load(Ordering::SeqCst)
    }
}

impl Store for CountingStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        self.inner.create_session(sid, meta, shadow)
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_meta(sid)
    }

    fn read_checkpoint(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.inner.read_checkpoint(sid)
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        self.inner.write_meta(sid, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: ctx::store::EventDetails,
    ) -> Result<EventFrame, StoreError> {
        self.inner.append_record(sid, event, details)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        self.events_after_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.events_after(sid, after_seq)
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
        self.inner.list_sessions()
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        self.inner.delete_session(sid)
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        self.inner.create_raw_turn(sid, turn)
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        self.inner.raw_turn_count(sid)
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        self.inner.run_dir(sid)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        self.inner.engine_state_dir(sid, engine)
    }
}

/// A two-engine rig (alpha primary) whose manager runs over a
/// [`CountingStore`]; the inner [`FsStore`] is exposed for polling
/// reads that stay out of the count.
pub(crate) struct CountingRig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) counting: Arc<CountingStore>,
    _dir: tempfile::TempDir,
}

pub(crate) fn counting_two_engine_rig(
    alpha: &Arc<ScriptEngine>,
    beta: &Arc<ScriptEngine>,
) -> CountingRig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let counting = CountingStore::new(Arc::clone(&store));
    let runner = RecordingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&counting) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        runner as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(alpha) as Arc<dyn Engine>);
    manager.register_engine(Arc::clone(beta) as Arc<dyn Engine>);
    CountingRig {
        manager,
        store,
        counting,
        _dir: dir,
    }
}

/// A rig whose manager and harness share a [`FaultStore`], so a test can
/// force an event-log failure and observe the broken path. The inner
/// [`FsStore`] is exposed directly for reads, and the hub for live-frame
/// subscription (the seq-0 `session.broken` frame never rides the log).
pub(crate) struct FaultRig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) harness: Arc<HarnessServer>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) fault: Arc<FaultStore>,
    pub(crate) hub: Arc<EventHub>,
    pub(crate) runner: Arc<RecordingRunner>,
    pub(crate) engine: Arc<ScriptEngine>,
    pub(crate) dir: tempfile::TempDir,
}

pub(crate) fn rig_fault(scripts: &[String]) -> FaultRig {
    rig_fault_with(ScriptEngine::new(scripts))
}

pub(crate) fn rig_fault_with(engine: Arc<ScriptEngine>) -> FaultRig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let fault = FaultStore::new(Arc::clone(&store));
    let hub = Arc::new(EventHub::default());
    let runner = RecordingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&fault) as Arc<dyn Store>,
        Arc::clone(&hub),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&fault) as Arc<dyn Store>,
        HarnessConfig::default(),
    ));
    FaultRig {
        manager,
        harness,
        store,
        fault,
        hub,
        runner,
        engine,
        dir,
    }
}

impl Rig {
    /// The rig over another manager, its own one gone with every task it ran.
    pub(crate) fn with_manager(self, manager: Arc<SessionManager>) -> Self {
        let harness = Arc::new(HarnessServer::new(
            Arc::clone(&manager),
            Arc::clone(&self.store) as Arc<dyn Store>,
            HarnessConfig::default(),
        ));
        Self {
            manager,
            harness,
            ..self
        }
    }

    /// The rig's state directory.
    pub(crate) fn state_dir(&self) -> &std::path::Path {
        self.dir.path()
    }

    /// Creates a session, waits for its first turn, binds its harness
    /// socket, and returns the session id, socket path, and root token.
    pub(crate) async fn start(&self, spec: SessionCreate) -> (String, PathBuf, String) {
        let sid = self.manager.create_session(spec).await.unwrap();
        wait_state(&self.store, &sid, SessionState::Running).await;
        let socket = self.harness.serve_session(&sid).await.unwrap();
        let token = self.manager.agent_token(&sid, "a1").unwrap();
        (sid, socket, token)
    }
}

pub(crate) fn with_context_budget(mut spec: SessionCreate) -> SessionCreate {
    spec.policies.get_or_insert_default().context_budget =
        Some(ContextBudgetPolicy::On(ContextBudget::default()));
    spec
}

pub(crate) fn create_spec(prompt: &str) -> SessionCreate {
    SessionCreate {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("fake".to_owned(), "default".to_owned())]),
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
    }
}

/// Writes `kits/<name>/kit.toml` under the given state dir, so a
/// create naming the kit resolves it.
pub(crate) fn write_kit(state_dir: &Path, name: &str, manifest: &str) {
    let dir = state_dir.join("kits").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("kit.toml"), manifest).unwrap();
}

pub(crate) fn spawn_spec(prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: Some("fake".to_owned()),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
        agent: None,
    }
}

// Script building. One line per record, played by ctx-fake-engine.

pub(crate) const NUDGE: &str = "[ctx] Your previous turn ended unexpectedly. Continue the task \
    from where it stopped. The last command or tool call may have run in part, so check the \
    workspace before retrying.";

pub(crate) const EXIT_OK: &str = r#"{"exit":"completed"}"#;

pub(crate) const EXIT_FAILED: &str = r#"{"exit":"failed"}"#;

pub(crate) fn exit_lines(end: TurnEnd, stop_cause: Option<StopCause>, exit_ok: bool) -> String {
    let record = serde_json::json!({"exit": end, "stop_cause": stop_cause});
    format!("{record}\n#exit {}", u8::from(!exit_ok))
}

pub(crate) fn lines<T: AsRef<str>>(parts: &[T]) -> String {
    let mut script = parts
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<_>>()
        .join("\n");
    script.push('\n');
    script
}

pub(crate) fn session_line(id: &str) -> String {
    format!(r#"{{"session":"{id}"}}"#)
}

pub(crate) fn final_line(text: &str) -> String {
    format!(r#"{{"final":"{text}"}}"#)
}

pub(crate) fn sleep_line(ms: u64) -> String {
    format!("#sleep {ms}")
}

pub(crate) fn occupancy_line(tokens: u64) -> String {
    format!(r#"{{"occupancy":{tokens}}}"#)
}

/// A script line emitting a final `agent.text` event; the session task
/// re-stamps the agent id.
pub(crate) fn text_line(text: &str) -> String {
    format!(
        r#"{{"emit":{{"type":"agent.text","data":{{"agent_id":"x","text":"{text}","final":true}}}}}}"#
    )
}

pub(crate) fn rate_limit_line(reset_unix: Option<i64>, detail: &str) -> String {
    match reset_unix {
        Some(reset) => {
            format!(r#"{{"rate_limit":{{"reset_unix":{reset},"detail":"{detail}"}}}}"#)
        }
        None => format!(r#"{{"rate_limit":{{"detail":"{detail}"}}}}"#),
    }
}

pub(crate) fn overload_line(detail: &str) -> String {
    format!(r#"{{"overload":{{"detail":"{detail}"}}}}"#)
}

pub(crate) fn usage_line(cost: f64) -> String {
    format!(r#"{{"usage":{{"input_tokens":3,"output_tokens":2,"cost_usd":{cost}}}}}"#)
}

/// The usage the fake parser settles for a [`usage_line`] of `cost`.
pub(crate) fn usage_totals(cost: f64) -> TurnUsage {
    TurnUsage {
        input_tokens: 3,
        cached_input_tokens: None,
        output_tokens: 2,
        cost_usd: Some(cost),
    }
}

pub(crate) fn unix_now() -> i64 {
    i64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    )
    .unwrap()
}

/// A turn that announces its engine session, emits `mark` as agent
/// text, then idles until something cuts it.
pub(crate) fn held_turn(session: &str, mark: &str) -> String {
    lines(&[
        session_line(session),
        text_line(mark),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])
}

pub(crate) fn long_turn() -> String {
    lines(&[sleep_line(30_000), EXIT_OK.to_owned()])
}

/// A turn that idles long enough for helper calls, then ends cleanly.
pub(crate) fn slow_turn(text: &str) -> String {
    lines(&[sleep_line(800), final_line(text), EXIT_OK.to_owned()])
}

// Event log inspection.

pub(crate) fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect()
}

/// The persisted log, each event beside its seq.
pub(crate) fn seq_log(store: &FsStore, sid: &str) -> Vec<(u64, Event)> {
    store
        .events_after(sid, 0)
        .unwrap()
        .iter()
        .map(|f| (f.seq, Event::decode(&f.r#type, &f.data).unwrap()))
        .collect()
}

/// The seq of the root agent's `agent.input` row with this text.
pub(crate) fn input_seq(log: &[(u64, Event)], text: &str) -> u64 {
    log.iter()
        .find_map(|(seq, e)| match e {
            Event::AgentInput(i) if i.agent_id == "a1" && i.text == text => Some(*seq),
            _ => None,
        })
        .unwrap()
}

/// Each root `turn.started` as `(nudge, inputs)`, in log order.
pub(crate) fn root_turns(log: &[(u64, Event)]) -> Vec<(bool, Option<Vec<u64>>)> {
    log.iter()
        .filter_map(|(_, e)| match e {
            Event::TurnStarted(t) if t.agent_id == "a1" => Some((t.nudge, t.inputs.clone())),
            _ => None,
        })
        .collect()
}

/// A draining turn's `(nudge, inputs)` as [`root_turns`] reports it.
pub(crate) fn listing(inputs: &[u64]) -> (bool, Option<Vec<u64>>) {
    (false, Some(inputs.to_vec()))
}

/// Polls the persisted log until the predicate holds, returning the
/// decoded events; panics after ten seconds.
pub(crate) async fn wait_until(
    store: &FsStore,
    sid: &str,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    wait_until_within(store, sid, Duration::from_secs(10), pred).await
}

/// [`wait_until`] with a limit of its own.
pub(crate) async fn wait_until_within(
    store: &FsStore,
    sid: &str,
    limit: Duration,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let deadline = tokio::time::Instant::now() + limit;
    loop {
        let events = decode(&store.events_after(sid, 0).unwrap());
        if pred(&events) {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting on the event log; got: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The agent of every `turn.interrupted`, in log order.
pub(crate) fn interrupts(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::TurnInterrupted(t) => Some(t.agent_id.as_str()),
            _ => None,
        })
        .collect()
}

/// Polls the log until some agent text equals `mark`: the turn that
/// emits it is running and its earlier lines, the engine session
/// included, have been recorded.
pub(crate) async fn wait_text(store: &FsStore, sid: &str, mark: &str) -> Vec<Event> {
    wait_until(store, sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.text == mark))
    })
    .await
}

/// Polls the log until the session has reached `state` and the stored meta
/// is at least as new as the log's last transition. The session task
/// appends a transition, then writes the meta, then goes on, and no
/// transition repeats the state before it: once the two states agree, that
/// write has happened.
pub(crate) async fn wait_state(store: &FsStore, sid: &str, state: SessionState) -> Vec<Event> {
    wait_until(store, sid, |events| {
        let mut states = events.iter().filter_map(|e| match e {
            Event::SessionState(s) => Some(s.state),
            _ => None,
        });
        states.clone().any(|s| s == state)
            && states.next_back() == Some(store.read_meta(sid).unwrap().state)
    })
    .await
}

/// Polls the stored root row until it matches; panics after ten seconds.
pub(crate) async fn wait_root_row(
    store: &FsStore,
    sid: &str,
    pred: impl Fn(&AgentMeta) -> bool,
) -> AgentMeta {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let row = store.read_meta(sid).unwrap().agents.get("a1").cloned();
        if let Some(row) = row.as_ref().filter(|row| pred(row)) {
            return row.clone();
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting on the root row; got {row:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
