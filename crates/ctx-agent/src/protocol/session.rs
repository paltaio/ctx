use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::request::Effort;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    /// No turn has run.
    Created,
    Running,
    /// The turn is blocked only on callback calls.
    WaitingInput,
    /// The last turn ended normally or was interrupted.
    Completed,
    Failed,
    /// Terminal.
    Killed,
    /// A state this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

impl SessionState {
    /// `running` or `waiting_input`: a turn is in progress.
    pub fn in_turn(self) -> bool {
        matches!(self, Self::Running | Self::WaitingInput)
    }
}

/// Why a session is in its state: `interrupted` on a completed session,
/// the turn's `error.kind` on a failed one; absent in every other case.
/// Every value but `interrupted` is also a `turn.finished` `error.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Interrupted,
    /// A non-retryable provider error.
    Provider,
    Auth,
    RateLimited,
    ContextOverflow,
    Refusal,
    EmptyReply,
    OutputLimit,
    CompactionFailed,
    LoopDetected,
    StepLimit,
    TurnTimeout,
    /// A transcript append failed.
    Storage,
    CrashLoop,
    ProviderUnavailable,
    Internal,
    /// A reason this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

/// Token counts summed over steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Every prompt token, cache reads and writes included.
    pub input_tokens: u64,
    /// Reasoning tokens included.
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    /// Absent when the provider does not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

impl Usage {
    /// Adds `other`'s counts; reasoning tokens stay absent only when both
    /// lack them.
    pub fn add(&mut self, other: &Usage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.reasoning_tokens = match (self.reasoning_tokens, other.reasoning_tokens) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextUsage {
    /// Projected context size after the last step.
    pub tokens: u64,
    pub window: u64,
    /// The compaction trigger; equal to `window` with compaction off.
    pub ceiling: u64,
    pub estimated: bool,
}

/// The state returned by `session.attach`. Live events with a larger
/// `seq` follow it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub session: String,
    /// The last seq stamped for the session when the connection was
    /// subscribed.
    pub seq: u64,
    pub state: SessionState,
    pub turn: u64,
    pub parent: Option<String>,
    pub provider: String,
    pub model: String,
    /// Null when no effort is set and the provider default applies.
    pub effort: Option<Effort>,
    pub compaction: bool,
    pub last_item: u64,
    /// Pending inputs not yet consumed by a turn.
    pub queued: u32,
    /// The session's cumulative total.
    pub usage: Usage,
    /// Null until a worker reports context usage after the supervisor
    /// starts.
    pub context: Option<ContextUsage>,
    /// Callback calls awaiting a `tool.result`.
    pub pending: Vec<PendingCallback>,
    /// Null when no step is in progress.
    pub inflight: Option<Inflight>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingCallback {
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    pub timeout_s: u32,
    /// RFC 3339 UTC.
    pub started: String,
}

/// The step in progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inflight {
    pub step: u64,
    /// The step's streamed text so far, last 64 KiB.
    pub text: String,
    /// The step's streamed reasoning summary so far, last 64 KiB.
    pub reasoning: String,
    /// Leading bytes of the step's text left out of `text`.
    pub text_omitted: u64,
    /// Leading bytes of the step's reasoning left out of `reasoning`.
    pub reasoning_omitted: u64,
    pub tools: Vec<InflightTool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InflightTool {
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    /// The last 4 KiB of the tool's output.
    pub output_tail: String,
}

/// One row of `session.list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRow {
    pub session: String,
    pub parent: Option<String>,
    pub root: String,
    pub depth: u32,
    pub state: SessionState,
    pub reason: Option<Reason>,
    /// Waiting in the run queue.
    pub scheduled: bool,
    pub title: Option<String>,
    /// The first 120 Unicode scalar values of the first text part of the
    /// session's first client input.
    pub preview: Option<String>,
    pub provider: String,
    pub model: String,
    pub cwd: String,
    /// RFC 3339 UTC.
    pub created: String,
    /// RFC 3339 UTC.
    pub updated: String,
    pub last_item: u64,
    pub turns: u32,
    pub queued: u32,
    pub pending_callbacks: u32,
    pub children: u32,
    /// Another process holds the session lock.
    pub owned_elsewhere: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::tests::value_round_trip;

    #[test]
    fn snapshot_example_round_trips() {
        value_round_trip::<Snapshot>(
            r#"{
              "session": "s0192f3a1b2c3d4e5f6a7",
              "seq": 1187,
              "state": "running",
              "turn": 12,
              "parent": null,
              "provider": "anthropic",
              "model": "claude-sonnet-5-5",
              "effort": "medium",
              "compaction": true,
              "last_item": 214,
              "queued": 1,
              "usage": {"input_tokens": 912000, "output_tokens": 18400, "cache_read_tokens": 801000, "cache_write_tokens": 64000, "reasoning_tokens": 3100},
              "context": {"tokens": 61234, "window": 1000000, "ceiling": 850000, "estimated": false},
              "pending": [{"call_id": "toolu_01A", "tool": "pick_file", "args": {"glob": "*.md"}, "timeout_s": 300, "started": "2026-10-20T14:03:11.402Z"}],
              "inflight": {
                "step": 4,
                "text": "Reading the config next.",
                "reasoning": "",
                "text_omitted": 0,
                "reasoning_omitted": 0,
                "tools": [{"call_id": "toolu_01B", "tool": "shell", "args": {"command": "make"}, "output_tail": "cc -O2 ..."}]
              }
            }"#,
        );
    }

    #[test]
    fn snapshot_of_a_session_without_a_worker_round_trips() {
        let snapshot: Snapshot = value_round_trip(
            r#"{"session":"s0192f3a1b2c3d4e5f6a7","seq":0,"state":"completed","turn":3,"parent":"s0192f3a1b2c3d4e5f6a0","provider":"inline","model":"deepseek-chat","effort":null,"compaction":false,"last_item":9,"queued":0,"usage":{"input_tokens":5100,"output_tokens":240,"cache_read_tokens":0,"cache_write_tokens":0},"context":{"tokens":900,"window":128000,"ceiling":128000,"estimated":true},"pending":[],"inflight":null}"#,
        );
        assert_eq!(snapshot.inflight, None);
        assert_eq!(snapshot.usage.reasoning_tokens, None);
    }

    #[test]
    fn list_row_example_round_trips() {
        value_round_trip::<SessionRow>(
            r#"{"session":"s0192f3a1b2c3d4e5f6a7","parent":null,"root":"s0192f3a1b2c3d4e5f6a7","depth":0,
             "state":"completed","reason":null,"scheduled":false,"title":null,
             "preview":"Fix the failing build in ~/src/app",
             "provider":"anthropic","model":"claude-sonnet-5-5","cwd":"/root/src/app",
             "created":"2026-10-20T13:59:02.118Z","updated":"2026-10-20T14:10:44.903Z",
             "last_item":214,"turns":12,"queued":0,"pending_callbacks":0,"children":2,"owned_elsewhere":false}"#,
        );
    }

    #[test]
    fn every_state_and_reason_round_trips() {
        for state in [
            "created",
            "running",
            "waiting_input",
            "completed",
            "failed",
            "killed",
        ] {
            value_round_trip::<SessionState>(&format!(r#""{state}""#));
        }
        for reason in [
            "interrupted",
            "provider",
            "auth",
            "rate_limited",
            "context_overflow",
            "refusal",
            "empty_reply",
            "output_limit",
            "compaction_failed",
            "loop_detected",
            "step_limit",
            "turn_timeout",
            "storage",
            "crash_loop",
            "provider_unavailable",
            "internal",
        ] {
            value_round_trip::<Reason>(&format!(r#""{reason}""#));
        }
    }

    #[test]
    fn unknown_values_read_as_unknown() {
        let state: SessionState = serde_json::from_str(r#""paused""#).expect("unknown state");
        assert_eq!(state, SessionState::Unknown);
        let reason: Reason = serde_json::from_str(r#""quota""#).expect("unknown reason");
        assert_eq!(reason, Reason::Unknown);
        let snapshot: Snapshot = serde_json::from_str(
            r#"{"session":"s1","seq":0,"state":"completed","turn":1,"parent":null,"provider":"p","model":"m","effort":"turbo","compaction":true,"last_item":1,"queued":0,"usage":{"input_tokens":0,"output_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0},"context":{"tokens":0,"window":1,"ceiling":1,"estimated":true},"pending":[],"inflight":null}"#,
        )
        .expect("unknown effort in a snapshot");
        assert_eq!(snapshot.effort, Some(Effort::Unknown));
    }
}
