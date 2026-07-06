//! A scripted engine: a script fully determines the streamed events and
//! turn metadata, so the layers above the adapter seam run against real
//! turns without a real engine CLI.
//!
//! The stream protocol is one JSON object per line:
//!
//! - `{"emit": {"type": "<event type>", "data": {...}}}` yields that wire
//!   event.
//! - `{"session": "<id>"}` records the engine session id.
//! - `{"usage": {"input_tokens": .., "output_tokens": .., "cost_usd": ..}}`
//!   records the turn's usage; `cost_usd` is optional.
//! - `{"occupancy": <tokens>}` sets the engine-reported context
//!   occupancy snapshot, latest wins.
//! - `{"final": "<text>"}` records the final assistant text.
//! - `{"exit": "completed" | "failed" | "interrupted"}` records the turn
//!   end classification.
//! - `{"rate_limit": {"reset_unix": <secs>?, "detail": "<text>"}}` flags
//!   the turn as rate limited.
//!
//! Anything else - unknown event types, unknown records, unparseable
//! lines - degrades to a `log` event and never fails the turn.
//!
//! [`FakeEngine::turn_command`] invokes the `ctx-fake-engine` binary,
//! which plays such a script to stdout: the script rides inline in the
//! [`SCRIPT_ENV`] environment variable, `#sleep <ms>` lines pause
//! playback, and a `#exit <code>` line sets the process exit code.

use async_trait::async_trait;
use serde_json::Value;

use super::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx, LoginFlow,
    ModelInfo, Profile, Sandbox, TurnOutcome, TurnParser, TurnSpec, UsageInfo, degraded,
};
use crate::wire::Event;

/// The environment variable the fake engine CLI reads its inline script
/// from.
pub const SCRIPT_ENV: &str = "CTX_FAKE_SCRIPT";

/// The fake engine CLI's binary name.
const BIN: &str = "ctx-fake-engine";

/// A scripted engine adapter; every turn plays the same script.
#[derive(Debug, Clone)]
pub struct FakeEngine {
    script: String,
}

impl FakeEngine {
    /// Builds a fake engine whose turns play the given script.
    pub fn new(script: impl Into<String>) -> Self {
        Self {
            script: script.into(),
        }
    }
}

#[async_trait]
impl Engine for FakeEngine {
    fn id(&self) -> EngineId {
        EngineId::new("fake")
    }

    fn provider_domains(&self) -> Vec<String> {
        vec!["fake.test".to_owned()]
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv = vec![BIN.to_owned()];
        if let Some(session) = &t.engine_session {
            argv.push("--resume".to_owned());
            argv.push(session.clone());
        }
        ExecSpec::Sandbox {
            argv,
            env: vec![(SCRIPT_ENV.to_owned(), self.script.clone())],
            cwd: None,
            stdin: None,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(FakeParser::default())
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Ok(LoginFlow {
            login_id: format!("fake-{}", l.profile.name),
        })
    }

    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Ok(AuthStatus::Authenticated)
    }

    async fn models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        Ok(vec![ModelInfo {
            id: "fake-1".to_owned(),
        }])
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Ok(UsageInfo::default())
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Ok(HealthReport {
            ok: true,
            detail: None,
        })
    }
}

/// The fake stream normalizer; one per turn.
#[derive(Debug, Default)]
pub struct FakeParser {
    outcome: TurnOutcome,
    occupancy: Option<u64>,
}

impl TurnParser for FakeParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        if let Some(emit) = record.get("emit") {
            let event = emit
                .get("type")
                .and_then(Value::as_str)
                .and_then(|t| Event::decode(t, emit.get("data").unwrap_or(&Value::Null)).ok());
            return vec![event.unwrap_or_else(|| degraded(line))];
        }
        if let Some(session) = record.get("session").and_then(Value::as_str) {
            self.outcome.engine_session = Some(session.to_owned());
            return Vec::new();
        }
        if let Some(usage) = record.get("usage") {
            return match serde_json::from_value(usage.clone()) {
                Ok(usage) => {
                    self.outcome.usage = Some(usage);
                    Vec::new()
                }
                Err(_) => vec![degraded(line)],
            };
        }
        if let Some(tokens) = record.get("occupancy") {
            return match tokens.as_u64() {
                Some(tokens) => {
                    self.occupancy = Some(tokens);
                    Vec::new()
                }
                None => vec![degraded(line)],
            };
        }
        if let Some(text) = record.get("final").and_then(Value::as_str) {
            self.outcome.final_text = Some(text.to_owned());
            return Vec::new();
        }
        if let Some(end) = record.get("exit") {
            return match serde_json::from_value(end.clone()) {
                Ok(end) => {
                    self.outcome.end = Some(end);
                    Vec::new()
                }
                Err(_) => vec![degraded(line)],
            };
        }
        if let Some(signal) = record.get("rate_limit") {
            self.outcome.rate_limit = Some(super::RateLimitSignal {
                reset_unix: signal.get("reset_unix").and_then(Value::as_i64),
                detail: signal
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("rate limited")
                    .to_owned(),
            });
            return Vec::new();
        }
        vec![degraded(line)]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        self.outcome
    }
}
