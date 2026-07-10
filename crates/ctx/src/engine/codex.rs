//! The codex engine adapter: builds `codex exec` turn execs and the
//! session-owned files codex reads from `CODEX_HOME`.
//!
//! Turns run headless with `--dangerously-bypass-approvals-and-sandbox`;
//! the ctx sandbox is the containment. The prompt rides on stdin behind
//! the trailing `-` argument, never argv. First turns pass `--cd
//! /workspace`; a resume must not (`codex exec resume` rejects the
//! flag) and runs in the recorded session's cwd. The harness prologue
//! has no exec flag: it rides the session-owned `CODEX_HOME/AGENTS.md`,
//! which codex merges as global instructions ahead of any workspace
//! `AGENTS.md`. The turn caps in [`TurnSpec`] have no `codex exec`
//! surface and stay off the argv.

use async_trait::async_trait;

use super::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx, LoginFlow,
    ModelInfo, Profile, Sandbox, SessionFile, TurnOutcome, TurnParser, TurnSpec, UsageInfo,
    degraded, proxy_env, unsupported,
};
use crate::wire::Event;

/// The codex CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/codex`.
const BIN: &str = "/ctx/engine-bin/codex/codex";

/// The pinned settings every turn reads from `CODEX_HOME/config.toml`.
const CONFIG_TOML: &str = "web_search = \"cached\"\n";

/// The codex engine adapter.
#[derive(Debug, Clone, Default)]
pub struct CodexEngine;

impl CodexEngine {
    /// Builds the codex adapter.
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Engine for CodexEngine {
    fn id(&self) -> EngineId {
        EngineId::new("codex")
    }

    fn provider_domains(&self) -> Vec<String> {
        ["api.openai.com", "chatgpt.com", "auth.openai.com"]
            .map(str::to_owned)
            .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv = vec![BIN.to_owned(), "exec".to_owned()];
        match t.engine_session.as_deref() {
            // `exec resume` rejects `--cd`; the resumed session's
            // recorded cwd applies instead.
            Some(session) => {
                argv.push("resume".to_owned());
                argv.push(session.to_owned());
                argv.extend(["--json", "--skip-git-repo-check"].map(str::to_owned));
            }
            None => {
                argv.extend(
                    ["--json", "--skip-git-repo-check", "--cd", "/workspace"].map(str::to_owned),
                );
            }
        }
        argv.push("--dangerously-bypass-approvals-and-sandbox".to_owned());
        argv.push("--model".to_owned());
        argv.push(t.model.clone());
        // `-c` values parse as TOML; the quotes pin a string value.
        // Codex accepts minimal|low|medium|high|xhigh.
        if let Some(effort) = &t.effort {
            argv.push("-c".to_owned());
            argv.push(format!("model_reasoning_effort=\"{effort}\""));
        }
        // The trailing `-` takes the prompt from stdin.
        argv.push("-".to_owned());
        ExecSpec::Sandbox {
            argv,
            env: codex_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(t.prompt.clone()),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(CodexParser)
    }

    fn session_files(&self, prologue: Option<&str>) -> Vec<SessionFile> {
        let mut files = vec![SessionFile {
            name: "config.toml".to_owned(),
            content: CONFIG_TOML.to_owned(),
        }];
        if let Some(prologue) = prologue {
            files.push(SessionFile {
                name: "AGENTS.md".to_owned(),
                content: prologue.to_owned(),
            });
        }
        files
    }

    async fn login(&self, _l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Err(unsupported("login"))
    }

    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Err(unsupported("auth status"))
    }

    async fn models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        Err(unsupported("models"))
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Err(unsupported("usage"))
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// The env every codex exec gets: the profile as home and the loopback
/// proxy bridge.
fn codex_env() -> Vec<(String, String)> {
    let mut env = vec![("CODEX_HOME".to_owned(), "/ctx/profile/codex".to_owned())];
    env.extend(proxy_env());
    env
}

/// The codex stream normalizer, one per turn: a skeleton that degrades
/// every line to a log event and harvests nothing; the raw turn log
/// carries the stream verbatim.
#[derive(Debug, Default)]
pub struct CodexParser;

impl TurnParser for CodexParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        vec![degraded(line)]
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome::default()
    }
}
