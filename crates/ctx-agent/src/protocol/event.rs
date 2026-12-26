use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::field;
use super::history::{CompactionTrigger, HistoryItem, ItemRange, Stop};
use super::request::Effort;
use super::session::{ContextUsage, Reason, SessionState, Usage};

wire_enum! {
    /// Every event the server sends, keyed by its wire type. `agent_id`
    /// in a payload is always the session id.
    Event {
        "session.state" => SessionState(SessionStateChanged),
        "turn.started" => TurnStarted(TurnStarted),
        "item.added" => ItemAdded(ItemAdded),
        "agent.text" => AgentText(AgentText),
        "agent.reasoning" => AgentReasoning(AgentReasoning),
        "tool.started" => ToolStarted(ToolStarted),
        "tool.output" => ToolOutput(ToolOutput),
        "tool.callback" => ToolCallback(ToolCallback),
        "tool.finished" => ToolFinished(ToolFinished),
        "usage" => Usage(UsageReport),
        "context.usage" => ContextUsage(ContextUsageReport),
        "agent.compacted" => AgentCompacted(AgentCompacted),
        "agent.model" => AgentModel(AgentModel),
        "provider.retrying" => ProviderRetrying(ProviderRetrying),
        "rate.limited" => RateLimited(RateLimited),
        "turn.interrupted" => TurnInterrupted(TurnInterrupted),
        "turn.finished" => TurnFinished(TurnFinished),
        "child.started" => ChildStarted(ChildStarted),
        "child.finished" => ChildFinished(ChildFinished),
        "engine.died" => EngineDied(EngineRestart),
        "engine.resumed" => EngineResumed(EngineRestart),
        "session.deleted" => SessionDeleted(SessionDeleted),
        "log" => Log(Log),
        "agent.hello" => AgentHello(AgentHello),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStateChanged {
    pub state: SessionState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnStarted {
    pub agent_id: String,
    pub turn: u64,
    pub cause: TurnCause,
    /// Ids of the user items the turn consumes.
    pub inputs: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnCause {
    Input,
    Wake,
    Resume,
    Compact,
    /// A cause this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemAdded {
    pub item: HistoryItem,
}

/// A text delta, or with `final: true` the full text block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentText {
    pub agent_id: String,
    pub text: String,
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub r#final: bool,
}

/// A reasoning summary delta, or with `final: true` the full summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentReasoning {
    pub agent_id: String,
    pub summary: String,
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub r#final: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolStarted {
    pub agent_id: String,
    pub call_id: String,
    pub tool: String,
    pub args: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutput {
    pub call_id: String,
    pub chunk: String,
}

/// A callback tool call that awaits `tool.result`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallback {
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    pub agent_id: String,
    pub timeout_s: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFinished {
    pub call_id: String,
    pub ok: bool,
    /// The text the model received, cut to 64 KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Usage of one step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageReport {
    pub agent_id: String,
    #[serde(flatten)]
    pub usage: Usage,
    pub provider: String,
    pub model: String,
    /// The counts come from the local estimate.
    pub estimated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextUsageReport {
    pub agent_id: String,
    #[serde(flatten)]
    pub context: ContextUsage,
}

/// Sent after a summarize or a tool-output clear.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentCompacted {
    pub agent_id: String,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub window: u64,
    pub elision: Elision,
    pub trigger: CompactionTrigger,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Elision {
    /// Tool results the clear pass cleared; 0 after a summarize.
    pub cleared_tool_results: u32,
    /// Present after a summarize.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summarized: Option<ItemRange>,
}

/// A send's model switch was accepted; it applies from the turn that
/// consumes the send.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentModel {
    pub agent_id: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<Effort>,
    pub provider: String,
}

/// A step failed and will be sent again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderRetrying {
    pub agent_id: String,
    pub attempt: u32,
    pub delay_ms: u64,
    pub reason: RetryReason,
    /// Clients drop the step's streamed text.
    pub discard_partial: bool,
    /// Why the attempt failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryReason {
    /// Connect, TLS or read failure.
    Network,
    IdleTimeout,
    RateLimited,
    Overloaded,
    Server,
    /// The thinking mode was switched for the model; no delay.
    ThinkingMode,
    /// The context was summarized after an overflow; no delay.
    ContextOverflow,
    /// A reason this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimited {
    pub agent_id: String,
    /// Always `ctx-agent`.
    pub engine: String,
    pub profile: String,
    /// RFC 3339 UTC with milliseconds, from the response's `retry-after`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at: Option<String>,
    pub action: RateLimitAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateLimitAction {
    /// The 429 is being waited out.
    Waiting,
    /// The 429 ends the turn.
    Failing,
    /// An action this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnInterrupted {
    pub agent_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnFinished {
    pub agent_id: String,
    pub turn: u64,
    pub status: TurnStatus,
    /// The stop of the last assistant item the turn stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Stop>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<TurnError>,
    /// Totals of the turn's steps, summary requests included.
    pub usage: Usage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    Completed,
    Failed,
    Interrupted,
    Timeout,
    /// A status this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnError {
    /// Never `interrupted`.
    pub kind: Reason,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildStarted {
    pub agent_id: String,
    pub child: String,
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildFinished {
    pub agent_id: String,
    pub child: String,
    pub child_turn: u64,
    pub status: TurnStatus,
}

/// The payload of `engine.died` and `engine.resumed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineRestart {
    pub agent_id: String,
    pub attempt: u32,
    pub detail: String,
}

/// Sent before the session is removed; attached connections are detached.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionDeleted {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Log {
    pub level: LogLevel,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    /// A level this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

/// The first frame on a connect-out link, sent before the remote's
/// `hello`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentHello {
    pub proto: Vec<u32>,
    pub build: String,
    pub id: String,
    pub hostname: String,
    pub target: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::tests::{event_round_trip, value_round_trip};

    const SID: &str = "s0192f3a1b2c3d4e5f6a7";

    fn frame(kind: &str, data: &str) -> String {
        format!(r#"{{"v":1,"kind":"event","sid":"{SID}","seq":7,"type":"{kind}","data":{data}}}"#)
    }

    #[test]
    fn every_event_round_trips() {
        let a = format!(r#""agent_id":"{SID}""#);
        let usage = r#""input_tokens":5200,"output_tokens":310,"cache_read_tokens":4000,"cache_write_tokens":1100"#;
        for (kind, data) in [
            ("session.state", r#"{"state":"running"}"#.to_owned()),
            ("session.state", r#"{"state":"failed","reason":"turn_timeout"}"#.to_owned()),
            ("session.state", r#"{"state":"completed","reason":"interrupted"}"#.to_owned()),
            ("turn.started", format!(r#"{{{a},"turn":3,"cause":"input","inputs":[41,42]}}"#)),
            ("turn.started", format!(r#"{{{a},"turn":4,"cause":"wake","inputs":[50]}}"#)),
            ("turn.started", format!(r#"{{{a},"turn":4,"cause":"resume","inputs":[]}}"#)),
            ("turn.started", format!(r#"{{{a},"turn":5,"cause":"compact","inputs":[]}}"#)),
            (
                "item.added",
                r#"{"item":{"kind":"user","id":42,"turn":3,"at":"2026-10-20T14:00:00.000Z","origin":"client","content":[{"type":"image","media_type":"image/webp","bytes":5120}]}}"#.to_owned(),
            ),
            ("agent.text", format!(r#"{{{a},"text":"Read"}}"#)),
            ("agent.text", format!(r#"{{{a},"text":"Reading the config next.","final":true}}"#)),
            ("agent.reasoning", format!(r#"{{{a},"summary":"Check the Makefile.","final":true}}"#)),
            (
                "tool.started",
                format!(r#"{{{a},"call_id":"toolu_01B","tool":"shell","args":{{"command":"make"}}}}"#),
            ),
            ("tool.output", r#"{"call_id":"toolu_01B","chunk":"cc -O2 main.c\n"}"#.to_owned()),
            (
                "tool.callback",
                format!(r#"{{"call_id":"toolu_01A","tool":"pick_file","args":{{"glob":"*.md"}},{a},"timeout_s":300}}"#),
            ),
            ("tool.finished", r#"{"call_id":"toolu_01A","ok":true,"result":"README.md"}"#.to_owned()),
            (
                "tool.finished",
                r#"{"call_id":"toolu_01A","ok":false,"error":"callback tool pick_file got no result within 300 s"}"#.to_owned(),
            ),
            (
                "usage",
                format!(r#"{{{a},{usage},"reasoning_tokens":120,"provider":"anthropic","model":"claude-sonnet-5-5","estimated":false}}"#),
            ),
            (
                "usage",
                format!(r#"{{{a},{usage},"provider":"local","model":"qwen3","estimated":true}}"#),
            ),
            (
                "context.usage",
                format!(r#"{{{a},"tokens":61234,"window":1000000,"ceiling":850000,"estimated":false}}"#),
            ),
            (
                "agent.compacted",
                format!(r#"{{{a},"tokens_before":851000,"tokens_after":41000,"window":1000000,"elision":{{"cleared_tool_results":0,"summarized":{{"from":2,"to":80}}}},"trigger":"overflow"}}"#),
            ),
            (
                "agent.compacted",
                format!(r#"{{{a},"tokens_before":851000,"tokens_after":600000,"window":1000000,"elision":{{"cleared_tool_results":12}},"trigger":"auto"}}"#),
            ),
            (
                "agent.model",
                format!(r#"{{{a},"model":"gpt-6-luna","effort":"low","provider":"openai"}}"#),
            ),
            ("agent.model", format!(r#"{{{a},"model":"claude-sonnet-5-5","provider":"anthropic"}}"#)),
            (
                "provider.retrying",
                format!(r#"{{{a},"attempt":2,"delay_ms":2400,"reason":"overloaded","discard_partial":true,"message":"Overloaded"}}"#),
            ),
            (
                "rate.limited",
                format!(r#"{{{a},"engine":"ctx-agent","profile":"anthropic","reset_at":"2026-10-20T15:00:00.000Z","action":"waiting"}}"#),
            ),
            (
                "rate.limited",
                format!(r#"{{{a},"engine":"ctx-agent","profile":"openai","action":"failing"}}"#),
            ),
            ("turn.interrupted", format!("{{{a}}}")),
            (
                "turn.finished",
                format!(r#"{{{a},"turn":3,"status":"completed","stop":"tool_use","usage":{{{usage}}}}}"#),
            ),
            (
                "turn.finished",
                format!(r#"{{{a},"turn":3,"status":"failed","error":{{"kind":"auth","message":"invalid x-api-key","http_status":401}},"usage":{{{usage},"reasoning_tokens":0}}}}"#),
            ),
            (
                "turn.finished",
                format!(r#"{{{a},"turn":3,"status":"timeout","error":{{"kind":"turn_timeout","message":"turn ran past 3600 s"}},"usage":{{{usage}}}}}"#),
            ),
            ("turn.finished", format!(r#"{{{a},"turn":3,"status":"interrupted","usage":{{{usage}}}}}"#)),
            (
                "child.started",
                format!(r#"{{{a},"child":"s0192f3a1b2c3d4e5f6b0","provider":"openai","model":"gpt-6-luna","title":"Run the tests"}}"#),
            ),
            (
                "child.finished",
                format!(r#"{{{a},"child":"s0192f3a1b2c3d4e5f6b0","child_turn":1,"status":"failed"}}"#),
            ),
            ("engine.died", format!(r#"{{{a},"attempt":1,"detail":"worker killed by signal 9"}}"#)),
            ("engine.resumed", format!(r#"{{{a},"attempt":1,"detail":"resumed turn 3"}}"#)),
            ("session.deleted", "{}".to_owned()),
            ("log", r#"{"level":"warn","message":"effort forced to none for gpt-6-luna"}"#.to_owned()),
        ] {
            event_round_trip(&frame(kind, &data));
        }
    }

    #[test]
    fn agent_hello_example_round_trips() {
        event_round_trip(
            r#"{"v":1,"kind":"event","sid":"","seq":0,"type":"agent.hello",
             "data":{"proto":[1],"build":"ctx-agent 0.1.0 (armv7-unknown-linux-musleabihf)",
                     "id":"glkvm-01","hostname":"glkvm","target":"armv7-unknown-linux-musleabihf"}}"#,
        );
    }

    #[test]
    fn every_retry_reason_and_log_level_round_trips() {
        for reason in [
            "network",
            "idle_timeout",
            "rate_limited",
            "overloaded",
            "server",
            "thinking_mode",
            "context_overflow",
        ] {
            value_round_trip::<RetryReason>(&format!(r#""{reason}""#));
        }
        for level in ["error", "warn", "info"] {
            value_round_trip::<LogLevel>(&format!(r#""{level}""#));
        }
    }

    #[test]
    fn unknown_values_read_as_unknown() {
        let Event::TurnFinished(finished) = Event::decode(
            "turn.finished",
            serde_json::json!({
                "agent_id": SID, "turn": 1, "status": "paused", "stop": "pause",
                "error": {"kind": "quota", "message": "m"},
                "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
            }),
        )
        .expect("unknown values are not a frame error") else {
            unreachable!("decoded as turn.finished");
        };
        assert_eq!(finished.status, TurnStatus::Unknown);
        assert_eq!(finished.stop, Some(Stop::Unknown));
        assert_eq!(finished.error.map(|e| e.kind), Some(Reason::Unknown));
        let cause: TurnCause = serde_json::from_str(r#""poll""#).expect("unknown cause");
        assert_eq!(cause, TurnCause::Unknown);
        let reason: RetryReason = serde_json::from_str(r#""dns""#).expect("unknown reason");
        assert_eq!(reason, RetryReason::Unknown);
        let level: LogLevel = serde_json::from_str(r#""debug""#).expect("unknown level");
        assert_eq!(level, LogLevel::Unknown);
        let action: RateLimitAction =
            serde_json::from_str(r#""failover""#).expect("unknown action");
        assert_eq!(action, RateLimitAction::Unknown);
        let Event::AgentModel(model) = Event::decode(
            "agent.model",
            serde_json::json!({"agent_id": SID, "model": "m", "effort": "turbo", "provider": "p"}),
        )
        .expect("unknown effort in agent.model") else {
            unreachable!("decoded as agent.model");
        };
        assert_eq!(model.effort, Some(Effort::Unknown));
    }
}
