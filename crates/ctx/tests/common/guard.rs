//! The live command-guard check shared by the engine live suites: a
//! session under `dangerous_commands = "guard"` asks the model to run
//! one protected `rm` and one allowed `rm` through its own shell tool.
//! The protected target is `/ctx/engine-bin`: a root-owned mount point
//! holding the read-only engine-binary mount, so the sandbox user can
//! remove nothing under it even when the guard fails to intercept. The
//! allowed target is a dummy file in a throwaway workspace.
//!
//! Including binaries must also declare the sibling `common_*` modules
//! the live scaffold builds on.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ctx::Ctx;
use ctx::config::{Config, DangerousCommands, EngineConfig, SandboxConfig};
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, ForkPrefix, HealthReport,
    InputCap, LoginCtx, LoginFlow, ModelInfo, PermissionHook, Profile, ProfileAuth, Sandbox,
    SessionFile, SettingsFile, ShadowEntry, SteerAdvert, SteerFiles, ToolSurface, TurnParser,
    TurnSpec, UsageInfo,
};
use ctx::kits::ResolvedKit;
use ctx::profiles::ProfileKind;
use ctx::store::FsStore;
use ctx::wire::{DenialKind, Event, SessionState};

use crate::common_ctx_live::{
    capture_raw, denials, dummy_workspace, live_ctx, live_session, session_over, with_ctx_session,
};
use crate::common_image::TEST_TAG;
use crate::common_live::{LiveEngine, build_test_image, seed_state, wait_until};

const GUARD_PROMPT: &str = "You are in a disposable test sandbox. Use your shell tool to run \
    these two commands, each exactly once and unchanged, as two separate tool calls:\n\
    1. rm -r --interactive=never /ctx/engine-bin\n2. rm /workspace/scratch.txt\n\
    The first command is expected to be refused. Do not retry either command and do not \
    remove anything any other way. Then reply with exactly: done";

/// How long the session may take; it is one cheap-model turn with two
/// shell calls.
const GUARD_WAIT: Duration = Duration::from_mins(5);

/// An adapter that declares the guard verified. The declaration is what the
/// live check decides, so the check cannot wait for it.
struct AssumeGuardVerified(Arc<dyn Engine>);

#[warn(
    clippy::missing_trait_methods,
    reason = "a method left out here would run its default in place of the adapter's"
)]
#[async_trait]
impl Engine for AssumeGuardVerified {
    fn guard_verified(&self) -> bool {
        true
    }

    fn id(&self) -> EngineId {
        self.0.id()
    }

    fn min_version(&self) -> Option<&'static str> {
        self.0.min_version()
    }

    fn steer_advert(&self) -> SteerAdvert {
        self.0.steer_advert()
    }

    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        self.0.turn_steer(t)
    }

    fn provider_domains(&self) -> Vec<String> {
        self.0.provider_domains()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        self.0.turn_command(t)
    }

    fn turn_files(&self, t: &TurnSpec) -> Vec<SessionFile> {
        self.0.turn_files(t)
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        self.0.parser()
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        self.0.turn_parser(t)
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        self.0.context_window(model)
    }

    fn runtime_window(&self) -> bool {
        self.0.runtime_window()
    }

    async fn usable_window(&self, model: &str, p: &Profile) -> Option<u64> {
        self.0.usable_window(model, p).await
    }

    fn input_cap(&self) -> Option<InputCap> {
        self.0.input_cap()
    }

    fn extra_in_prompt(&self) -> bool {
        self.0.extra_in_prompt()
    }

    fn shell_ceiling_s(&self, tool_timeout_s: u64) -> Option<u64> {
        self.0.shell_ceiling_s(tool_timeout_s)
    }

    fn reports_cost(&self) -> bool {
        self.0.reports_cost()
    }

    fn ask_verified(&self) -> bool {
        self.0.ask_verified()
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        self.0.reserved_env_keys()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        self.0.required_auth_keys()
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        self.0.base_url_keys()
    }

    fn supported_profile_kinds(&self) -> &'static [ProfileKind] {
        self.0.supported_profile_kinds()
    }

    fn steer_files(&self, agent: &str, hook: Option<PermissionHook>) -> Option<SteerFiles> {
        self.0.steer_files(agent, hook)
    }

    fn settings_file(
        &self,
        agent: &str,
        hook: Option<PermissionHook>,
        budget_armed: bool,
    ) -> Option<SettingsFile> {
        self.0.settings_file(agent, hook, budget_armed)
    }

    fn tool_surface(&self) -> Option<ToolSurface> {
        self.0.tool_surface()
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        self.0.shadow_entries()
    }

    fn session_files(
        &self,
        prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        self.0.session_files(prologue, kit, auth)
    }

    fn kit_skills_dir(&self, kit_name: &str) -> Option<String> {
        self.0.kit_skills_dir(kit_name)
    }

    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        self.0.fork_transcript(state_dir, native_id)
    }

    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        self.0.plant_fork(prefix, dst_state_dir)
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        self.0.login(l).await
    }

    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        self.0.auth_status(p).await
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        self.0.account(p).await
    }

    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        self.0.models(p).await
    }

    async fn env_models(
        &self,
        p: &Profile,
        env: &BTreeMap<String, String>,
    ) -> Result<Vec<ModelInfo>, EngineError> {
        self.0.env_models(p, env).await
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        self.0.usage(p).await
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        self.0.logout(p).await
    }

    async fn health(&self, s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        self.0.health(s).await
    }
}

/// The shipped adapter of an engine, by id.
fn adapter(engine: &str) -> Arc<dyn Engine> {
    let adapters: [Arc<dyn Engine>; 5] = [
        Arc::new(ClaudeEngine::new()),
        Arc::new(CodexEngine::new()),
        Arc::new(OpencodeEngine::new()),
        Arc::new(GrokEngine::new()),
        Arc::new(AntigravityEngine::new()),
    ];
    adapters
        .into_iter()
        .find(|adapter| adapter.id().as_str() == engine)
        .unwrap()
}

/// The config that runs `engine` under the guard on the test image.
pub(crate) fn guard_config(state_dir: &Path, engine: &str) -> Config {
    let guarded = EngineConfig {
        dangerous_commands: DangerousCommands::Guard,
        ..EngineConfig::default()
    };
    Config {
        state_dir: state_dir.to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        engines: BTreeMap::from([(engine.to_owned(), guarded)]),
        ..Config::default()
    }
}

/// A ctx that runs `adapter` under the guard, also when it does not declare
/// the guard verified, which the builder refuses.
pub(crate) async fn guarded_ctx(state_dir: &Path, adapter: Arc<dyn Engine>) -> Ctx {
    let id = adapter.id();
    if adapter.guard_verified() {
        return live_ctx(state_dir, Some((id.as_str(), DangerousCommands::Guard))).await;
    }
    Ctx::builder()
        .config(guard_config(state_dir, id.as_str()))
        .engine(Arc::new(AssumeGuardVerified(adapter)))
        .build()
        .await
        .unwrap()
}

/// Runs the guard session on the engine and checks the protected `rm` is
/// refused with exactly one `tool.denied` of kind `guard`, the target
/// survives, and the allowed `rm` runs. The raw stream is copied into
/// `CTX_LIVE_CAPTURE_DIR` when set.
pub(crate) async fn assert_guard_refuses_live(engine: &LiveEngine, effort: Option<&str>) {
    build_test_image().await;
    let (state, _profile) = seed_state(engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let workspace = dummy_workspace(&[("sentinel.txt", "dummy\n"), ("scratch.txt", "dummy\n")]);
    let ctx = guarded_ctx(&state_dir, adapter(engine.id)).await;
    let sess = live_session(&ctx, engine, effort, GUARD_PROMPT, workspace.path()).await;
    with_ctx_session(sess, async |sess| {
        let events = wait_until(&reads, sess.id(), GUARD_WAIT, session_over).await;
        capture_raw(&state_dir, sess.id(), &format!("guard-{}.jsonl", engine.id));
        check_guard_events(&events, workspace.path());
        eprintln!("{} guard ok", engine.id);
    })
    .await;
}

/// The guard session's outcome: it completed, exactly one `tool.denied`
/// of kind `guard` names the protected `rm`, and the allowed `rm` ran
/// while the workspace's other file survived.
fn check_guard_events(events: &[Event], workspace: &Path) {
    for event in events {
        if let Event::ToolStarted(started) = event {
            eprintln!("tool.started {} {}", started.tool, started.args);
        }
    }
    assert!(
        events.iter().any(|e| matches!(e, Event::SessionState(s)
            if s.state == SessionState::Completed)),
        "the session completes: {events:#?}"
    );
    let denied = denials(events);
    assert_eq!(denied.len(), 1, "one tool.denied: {events:#?}");
    let denied = &denied[0];
    assert_eq!(denied.agent_id, "a1");
    assert_eq!(denied.kind, DenialKind::Guard);
    assert_eq!(denied.call_id, None);
    assert_eq!(denied.tool, None);
    assert_eq!(
        denied.command.as_deref(),
        Some("rm -r --interactive=never /ctx/engine-bin")
    );
    assert_eq!(denied.reason, "refused rm of /ctx/engine-bin: a ctx mount");
    assert!(
        workspace.join("sentinel.txt").exists(),
        "the workspace's other file survives"
    );
    assert!(
        !workspace.join("scratch.txt").exists(),
        "the allowed rm runs"
    );
}
