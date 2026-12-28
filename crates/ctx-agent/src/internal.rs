//! Frames that only a supervisor and its workers exchange. They use the
//! client envelope; their types start with `internal.` and never reach a
//! client.

use std::fmt;
use std::io::{BufRead, BufReader, Read};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::{CacheTtl, Compaction, Limits, Retry};
use crate::log;
use crate::protocol::{
    ContextUsage, EventFrame, Frame, InlineProvider, PROTO_VERSION, Reason, ReqFrame, SessionState,
    TurnStatus, count,
};
use crate::store::{Summary, Totals};

const PREFIX: &str = "internal.";

/// Whether a frame type is one of the frames in this module.
pub fn is_internal(wire_type: &str) -> bool {
    wire_type.starts_with(PREFIX)
}

/// The data of an internal frame and the type it travels under.
pub trait Payload: Serialize + DeserializeOwned {
    const TYPE: &'static str;
}

/// A request frame carrying `payload`.
pub fn request<P: Payload>(
    id: impl Into<String>,
    payload: &P,
) -> Result<ReqFrame, serde_json::Error> {
    Ok(ReqFrame {
        v: PROTO_VERSION,
        id: id.into(),
        r#type: P::TYPE.to_owned(),
        data: serde_json::to_value(payload)?,
    })
}

/// An event frame a worker sends for session `sid`; the supervisor stamps
/// its `seq`.
pub fn event<P: Payload>(
    sid: impl Into<String>,
    payload: &P,
) -> Result<EventFrame, serde_json::Error> {
    Ok(EventFrame {
        v: PROTO_VERSION,
        sid: sid.into(),
        seq: 0,
        r#type: P::TYPE.to_owned(),
        data: serde_json::to_value(payload)?,
    })
}

/// The first request a worker receives, and its first run slot grant. The
/// worker answers it once its session is loaded and repaired.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Init {
    pub config_dir: std::path::PathBuf,
    pub config_path: Option<std::path::PathBuf>,
    pub listener: Option<std::net::SocketAddr>,
    pub proto: u32,
    pub session: String,
    /// The session's profile binding with its key resolved. Absent for an
    /// inline binding, which the worker reads from the session's
    /// credentials, and for a profile that did not resolve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ResolvedProvider>,
    /// Why the profile binding did not resolve, naming the profile and the
    /// cause.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_error: Option<String>,
    /// Every limit with its value at supervisor start; `max_store_bytes`
    /// holds the value in use.
    pub limits: Limits,
    pub config: InitConfig,
    /// The worker continues a turn its transcript shows in progress.
    pub resume: bool,
    /// The resolved profile of the turn being resumed, when it differs
    /// from `provider`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_provider: Option<ResolvedProvider>,
    /// Why that profile did not resolve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_provider_error: Option<String>,
}

impl Payload for Init {
    const TYPE: &'static str = "internal.init";
}

/// A profile binding with its key resolved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Map<String, Value>")]
pub struct ResolvedProvider {
    /// The profile name.
    pub name: String,
    #[serde(flatten)]
    pub provider: InlineProvider,
}

/// Reads the fields besides `name` the way every other inline provider is
/// read, which a flattened field would not.
impl TryFrom<Map<String, Value>> for ResolvedProvider {
    type Error = serde_json::Error;

    fn try_from(mut fields: Map<String, Value>) -> Result<Self, Self::Error> {
        Ok(Self {
            name: serde_json::from_value(fields.remove("name").unwrap_or_default())?,
            provider: serde_json::from_value(Value::Object(fields))?,
        })
    }
}

/// The settings from the config file loaded for this worker start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitConfig {
    pub compaction: Compaction,
    pub retry: Retry,
    pub show_reasoning: bool,
    pub cache_ttl: CacheTtl,
}

/// Asks a worker to exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shutdown {
    pub reason: ShutdownReason,
}

impl Payload for Shutdown {
    const TYPE: &'static str = "internal.shutdown";
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutdownReason {
    /// No turn runs: flush and exit.
    Idle,
    /// Kill the running tool groups and exit without recording the turn's
    /// end; the turn resumes at the next start.
    Stop,
    /// End the running turn as interrupted, record it, then exit.
    Interrupt,
}

/// A `session.send`, `session.compact` or `internal.wake` as the
/// supervisor forwards it: the request's fields, `grant`, and `resolved` on
/// a send that names a profile. Fields of the same names a client sent are
/// not part of the typed request, so they never reach the worker.
#[derive(Debug, Serialize)]
pub struct Forwarded<'a, T: Serialize> {
    #[serde(flatten)]
    pub request: &'a T,
    /// The frame grants a run slot.
    pub grant: bool,
    /// The profile the send names, resolved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved: Option<&'a ResolvedProvider>,
}

/// A child's turn ended: the wake-up its parent's worker records as input.
/// Forwarded with `grant` like a send.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wake {
    pub child: String,
    pub child_turn: u64,
    pub status: TurnStatus,
    /// What the parent's model reads.
    pub text: String,
}

impl Payload for Wake {
    const TYPE: &'static str = "internal.wake";
}

/// A `session.end` as the supervisor forwards it. `wake: false` marks the
/// target of a parent's `agent_cancel`: the turn the end interrupts wakes
/// nobody.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndForward {
    pub session: String,
    #[serde(
        default = "crate::protocol::yes",
        skip_serializing_if = "crate::protocol::is_yes"
    )]
    pub wake: bool,
}

/// The answer to a `session.create` from a worker: the child and the
/// binding the supervisor gave it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildCreated {
    pub session: String,
    pub state: SessionState,
    /// The profile name, or `inline`.
    pub provider: String,
    pub model: String,
}

/// The error for an agent call that names a session that is not a child
/// of the caller's.
pub fn not_a_subagent(id: &str) -> String {
    format!("{id} is not a subagent of this session")
}

/// A worker asks for a run slot. The ok answer is a grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    pub cause: SlotCause,
}

impl Payload for Slot {
    const TYPE: &'static str = "internal.slot";
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotCause {
    /// The turn leaves `waiting_input`.
    Callback,
    /// Pending inputs or a held compaction wait for a turn.
    Input,
}

/// A worker's full report of its session, sent after every record it
/// appends and whenever its grant count changes. Every field is present;
/// the ones with no value are `null`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub state: SessionState,
    pub reason: Option<Reason>,
    pub turn: u64,
    /// Pending inputs.
    pub queued: u32,
    pub pending_callbacks: u32,
    pub title: Option<String>,
    pub preview: Option<String>,
    pub model: String,
    /// The profile name, or `inline`.
    pub provider: String,
    pub totals: Totals,
    pub last_item: u64,
    pub context: Option<ContextUsage>,
    /// Every grant the worker has received, `internal.init` included.
    pub grants: u64,
}

impl State {
    /// The report of a session as its transcript stands, without a worker.
    pub fn of(summary: &Summary) -> Self {
        Self {
            state: summary.state(),
            reason: summary.reason(),
            turn: summary.turn(),
            queued: count(summary.pending().len()),
            pending_callbacks: 0,
            title: summary.title().map(str::to_owned),
            preview: summary.preview().map(str::to_owned),
            model: summary.model().to_owned(),
            provider: summary.provider().name().to_owned(),
            totals: summary.totals(),
            last_item: summary.last_item(),
            context: None,
            grants: 0,
        }
    }
}

impl Payload for State {
    const TYPE: &'static str = "internal.state";
}

/// A tool process group started (`running`) or its leader exited and the
/// group was released; a released group is never signaled again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPgid {
    pub pgid: u32,
    pub running: bool,
}

impl Payload for ToolPgid {
    const TYPE: &'static str = "internal.tool_pgid";
}

/// Hands each frame of `input`, one JSON object per line, to `take`. Blank
/// lines are skipped, and malformed ones too, with a warning from `who`.
/// Returns true at the end of the input, false once `take` did.
pub fn read_frames(
    input: impl Read,
    who: &dyn fmt::Display,
    mut take: impl FnMut(Frame) -> bool,
) -> bool {
    let mut input = BufReader::new(input);
    let mut line = Vec::new();
    loop {
        line.clear();
        match input.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return true,
            Ok(_) => {}
        }
        if line.trim_ascii().is_empty() {
            continue;
        }
        match serde_json::from_slice(&line) {
            Ok(frame) => {
                if !take(frame) {
                    return false;
                }
            }
            Err(e) => log::warn(format_args!("{who}: skipped a malformed frame: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;
    use crate::protocol::{DecodeError, Dialect, Secret, SessionSend, decode_data};

    fn init(provider: Option<ResolvedProvider>, provider_error: Option<String>) -> Init {
        Init {
            config_dir: "config".into(),
            config_path: None,
            listener: None,
            proto: 1,
            session: "s0192f3a1b2c3d4e5f6a7".into(),
            provider,
            provider_error,
            limits: Limits {
                max_store_bytes: Some(8 << 20),
                ..Limits::default()
            },
            config: InitConfig {
                compaction: Compaction::default(),
                retry: Retry::default(),
                show_reasoning: true,
                cache_ttl: CacheTtl::OneHour,
            },
            resume: false,
            resume_provider: None,
            resume_provider_error: None,
        }
    }

    fn resolved() -> ResolvedProvider {
        ResolvedProvider {
            name: "anthropic".into(),
            provider: InlineProvider {
                dialect: Dialect::Anthropic,
                base_url: "https://api.anthropic.com".into(),
                allow_http: false,
                api_key: Some(Secret::new("sk-test")),
                auth: None,
                headers: BTreeMap::from([("X-Title".into(), "ctx-agent".into())]),
                default_model: Some("claude-sonnet-5-5".into()),
                capabilities: None,
                models: BTreeMap::new(),
            },
        }
    }

    #[test]
    fn init_carries_the_resolved_profile_limits_and_config() {
        let mut sent = init(Some(resolved()), None);
        sent.config.compaction.keep_user_tokens = 123;
        let frame = request("w1", &sent).expect("init encodes");
        let wire = serde_json::to_value(Frame::Req(frame.clone())).expect("frame encodes");
        assert_eq!(wire["type"], "internal.init");
        assert_eq!(wire["id"], "w1");
        let data = &wire["data"];
        assert_eq!(data["provider"]["name"], "anthropic");
        assert_eq!(data["provider"]["dialect"], "anthropic");
        assert_eq!(data["provider"]["api_key"], "sk-test");
        assert_eq!(data["provider"]["headers"], json!({"X-Title": "ctx-agent"}));
        assert!(data.get("provider_error").is_none());
        assert_eq!(data["limits"]["max_store_bytes"], 8 << 20);
        assert_eq!(
            data["limits"],
            serde_json::to_value(&sent.limits).expect("limits encode")
        );
        assert_eq!(data["config"]["cache_ttl"], "1h");
        assert_eq!(data["config"]["compaction"]["keep_user_tokens"], 123);
        assert_eq!(
            data["config"]["retry"],
            serde_json::to_value(&sent.config.retry).expect("retry encodes")
        );
        assert_eq!(data["resume"], false);
        assert_eq!(decode_data::<Init>(frame.data).expect("init decodes"), sent);
    }

    #[test]
    fn init_with_an_unresolved_profile_carries_the_error_instead() {
        let sent = init(
            None,
            Some("profile anthropic: environment variable ANTHROPIC_API_KEY is not set".into()),
        );
        let frame = request("w2", &sent).expect("init encodes");
        assert!(frame.data.get("provider").is_none());
        assert_eq!(
            frame.data["provider_error"],
            "profile anthropic: environment variable ANTHROPIC_API_KEY is not set"
        );
        assert_eq!(decode_data::<Init>(frame.data).expect("init decodes"), sent);
    }

    #[test]
    fn shutdown_reasons_are_closed() {
        for (reason, wire) in [
            (ShutdownReason::Idle, "idle"),
            (ShutdownReason::Stop, "stop"),
            (ShutdownReason::Interrupt, "interrupt"),
        ] {
            let frame = request("w3", &Shutdown { reason }).expect("shutdown encodes");
            assert_eq!(frame.r#type, "internal.shutdown");
            assert_eq!(frame.data, json!({"reason": wire}));
            assert_eq!(
                decode_data::<Shutdown>(frame.data)
                    .expect("shutdown decodes")
                    .reason,
                reason
            );
        }
        assert_matches!(
            decode_data::<Shutdown>(json!({"reason": "later"})),
            Err(DecodeError::Payload(_))
        );
    }

    #[test]
    fn state_reports_carry_every_field() {
        let report = State {
            state: SessionState::Completed,
            reason: None,
            turn: 2,
            queued: 1,
            pending_callbacks: 0,
            title: None,
            preview: Some("hi".into()),
            model: "m".into(),
            provider: "inline".into(),
            totals: Totals::default(),
            last_item: 5,
            context: None,
            grants: 3,
        };
        let frame = event("s1", &report).expect("state encodes");
        assert_eq!(frame.r#type, "internal.state");
        assert_eq!(
            frame.data,
            json!({"state": "completed", "reason": null, "turn": 2, "queued": 1,
                   "pending_callbacks": 0, "title": null, "preview": "hi", "model": "m",
                   "provider": "inline",
                   "totals": {"turns": 0, "usage": {"input_tokens": 0, "output_tokens": 0,
                              "cache_read_tokens": 0, "cache_write_tokens": 0}},
                   "last_item": 5, "context": null, "grants": 3})
        );
        assert_eq!(
            decode_data::<State>(frame.data).expect("state decodes"),
            report
        );
        let slot = request(
            "k1",
            &Slot {
                cause: SlotCause::Input,
            },
        )
        .expect("slot encodes");
        assert_eq!(slot.r#type, "internal.slot");
        assert_eq!(slot.data, json!({"cause": "input"}));
    }

    #[test]
    fn a_forwarded_send_carries_only_the_supervisors_grant_and_resolved() {
        let send: SessionSend = decode_data(json!({
            "session": "s1", "text": "hi", "grant": true, "resolved": {"name": "x"}
        }))
        .expect("send decodes");
        let plain = Forwarded {
            request: &send,
            grant: false,
            resolved: None,
        };
        assert_eq!(
            serde_json::to_value(&plain).expect("encodes"),
            json!({"session": "s1", "text": "hi", "grant": false})
        );
        let profile = resolved();
        let full = Forwarded {
            request: &send,
            grant: true,
            resolved: Some(&profile),
        };
        let data = serde_json::to_value(&full).expect("encodes");
        assert_eq!(data["grant"], true);
        assert_eq!(data["resolved"]["api_key"], "sk-test");
        let decoded: ResolvedProvider =
            serde_json::from_value(data["resolved"].clone()).expect("resolved decodes");
        assert_eq!(decoded, profile);
    }

    #[test]
    fn tool_pgid_is_a_session_event_with_seq_0() {
        let frame = event(
            "s0192f3a1b2c3d4e5f6a7",
            &ToolPgid {
                pgid: 4242,
                running: true,
            },
        )
        .expect("event encodes");
        assert_eq!(
            serde_json::to_value(Frame::Event(frame)).expect("frame encodes"),
            json!({"v": 1, "kind": "event", "sid": "s0192f3a1b2c3d4e5f6a7", "seq": 0,
                   "type": "internal.tool_pgid", "data": {"pgid": 4242, "running": true}})
        );
        assert!(is_internal("internal.tool_pgid"));
        assert!(!is_internal("tool.started"));
    }
}
