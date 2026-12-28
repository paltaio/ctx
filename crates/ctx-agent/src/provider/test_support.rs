//! What the codec tests share: a binding, its capability set and tools,
//! the messages of a conversation, the canonical form every request body
//! is checked for, and one step sent to the fake provider and read the way
//! the worker's main thread reads it.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::{Value, json};

use super::fake::{FakeProvider, Frame, Reply};
use super::http::{self, AttemptEvent, HttpRequest};
use super::{
    CapabilitySet, CapabilitySource, Emit, Failure, Message, Messages, Outcome, RequestInput,
    Response, StepId, StepOutput, ToolDef, ToolResultMessage, request_fields,
};
use crate::config::CacheTtl;
use crate::protocol::{Dialect, Effort, InlineProvider, Secret, Stop, Usage};
use crate::store::{AssistantRecord, Native, NeutralPart, StoredPart};

const WAIT: Duration = Duration::from_secs(10);
/// The step every scripted response belongs to.
pub(crate) const STEP: StepId = StepId { turn: 3, step: 2 };
/// The provider name of every binding and stored assistant message.
pub(crate) const NAME: &str = "p";

/// A dialect's request function.
pub(crate) type Request = fn(&RequestInput<'_>) -> HttpRequest;

/// A binding on `dialect` at `base_url` with the key `sk-test`.
pub(crate) fn provider(dialect: Dialect, base_url: &str) -> InlineProvider {
    InlineProvider {
        dialect,
        base_url: base_url.to_owned(),
        allow_http: false,
        api_key: Some(Secret::new("sk-test")),
        auth: None,
        headers: BTreeMap::new(),
        default_model: None,
        capabilities: None,
        models: BTreeMap::new(),
    }
}

pub(crate) fn caps(provider: &InlineProvider, model: &str) -> CapabilitySet {
    CapabilitySet::resolve(CapabilitySource::from(provider), model)
}

pub(crate) fn tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "read".into(),
            description: "Read a file.".into(),
            schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        },
        ToolDef {
            name: "shell".into(),
            description: "Run a command.".into(),
            schema: json!({"type": "object"}),
        },
    ]
}

pub(crate) fn user(text: &str) -> Message {
    Message::User(vec![StoredPart::Text { text: text.into() }])
}

pub(crate) fn call_part(id: &str, name: &str, args: &str) -> NeutralPart {
    NeutralPart::ToolCall {
        call_id: id.into(),
        name: name.into(),
        args: args.into(),
    }
}

pub(crate) fn text(text: &str) -> StoredPart {
    StoredPart::Text { text: text.into() }
}

/// The result of a `read` call.
pub(crate) fn result(call_id: &str, ok: bool, content: Vec<StoredPart>) -> Message {
    Message::ToolResult(ToolResultMessage {
        call_id: call_id.into(),
        name: "read".into(),
        ok,
        content,
    })
}

/// An assistant message stored from `model` on `dialect` at `base_url`.
pub(crate) fn assistant(
    dialect: Dialect,
    base_url: &str,
    model: &str,
    native: Value,
    parts: Vec<NeutralPart>,
) -> Message {
    Message::from(AssistantRecord {
        cut_call: false,
        boot_id: None,
        at: String::new(),
        id: 3,
        turn: 1,
        step: 1,
        provider: NAME.into(),
        dialect,
        base_url: base_url.into(),
        model: model.into(),
        parts,
        native: Native {
            dialect,
            json: native,
        },
        stop: Stop::ToolUse,
        usage: Usage::default(),
        cred: None,
    })
}

/// An assistant message from `claude-opus-5-5` at the Anthropic API with
/// `parts` and no native blocks.
pub(crate) fn anthropic_item(parts: Vec<NeutralPart>) -> Message {
    assistant(
        Dialect::Anthropic,
        "https://api.anthropic.com",
        "claude-opus-5-5",
        json!([]),
        parts,
    )
}

/// A stored call id of 41 bytes.
pub(crate) const LONG_ID: &str = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
/// [`LONG_ID`] on the wire: `call_` and the first 32 hex digits of its
/// SHA-256.
pub(crate) const LONG_WIRE: &str = "call_3164596df4fdd018b2c567ec8c03e79b";
/// `a.b` on the wire.
pub(crate) const DOTTED_WIRE: &str = "call_2e7336dc8eba87ef472df568c35482ab";
/// The id of the call in the native item of [`foreign_ids`].
pub(crate) const NATIVE_ID: &str = "n.1";

/// Calls `LONG_ID` and `a.b` from Anthropic's `claude-opus-5-5` with their
/// results `A` and `B`, then an item stored from `model` on `dialect` at
/// `base_url` with `native` as its output and one call, [`NATIVE_ID`],
/// with its result `C`.
pub(crate) fn foreign_ids(
    dialect: Dialect,
    base_url: &str,
    model: &str,
    native: Value,
) -> Vec<Message> {
    vec![
        user("hi"),
        anthropic_item(vec![
            call_part(LONG_ID, "read", "{}"),
            call_part("a.b", "read", "{}"),
        ]),
        result(LONG_ID, true, vec![text("A")]),
        result("a.b", true, vec![text("B")]),
        assistant(
            dialect,
            base_url,
            model,
            native,
            vec![call_part(NATIVE_ID, "read", "{}")],
        ),
        result(NATIVE_ID, true, vec![text("C")]),
    ]
}

pub(crate) fn sent_json(sent: &HttpRequest) -> Value {
    serde_json::from_slice(&sent.body).expect("a JSON body")
}

/// The top-level keys of a Chat body, in the order they go out.
const CHAT_KEYS: [&str; 10] = [
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "prompt_cache_key",
];

/// The top-level keys of a Responses body, in the order they go out.
const RESPONSES_KEYS: [&str; 11] = [
    "model",
    "instructions",
    "input",
    "tools",
    "tool_choice",
    "store",
    "stream",
    "include",
    "reasoning",
    "max_output_tokens",
    "prompt_cache_key",
];

/// A JSON object's entries in the order they are written.
struct Entries(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Entries {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Read;

        impl<'de> Visitor<'de> for Read {
            type Value = Entries;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Entries(entries))
            }
        }

        deserializer.deserialize_map(Read)
    }
}

/// Asserts that `body` is compact JSON and that every object below the top
/// level has sorted keys. Top-level keys are sorted for Anthropic and follow
/// `CHAT_KEYS` or `RESPONSES_KEYS` for Chat and Responses.
fn assert_canonical(dialect: Dialect, body: &[u8]) {
    let probe: Value = serde_json::from_str(r#"{"b":0,"a":0}"#).expect("a JSON object");
    assert_eq!(
        probe.to_string(),
        r#"{"a":0,"b":0}"#,
        "serde_json objects keep insertion order: its preserve_order feature is on"
    );
    let Entries(entries) = serde_json::from_slice(body).expect("a JSON object");
    let mut written = b"{".to_vec();
    for (at, (key, value)) in entries.iter().enumerate() {
        if at > 0 {
            written.push(b',');
        }
        serde_json::to_writer(&mut written, key).expect("a key serializes");
        written.push(b':');
        serde_json::to_writer(&mut written, value).expect("a value serializes");
    }
    written.push(b'}');
    assert_eq!(
        String::from_utf8_lossy(body),
        String::from_utf8_lossy(&written),
        "the body is not in canonical form"
    );
    let keys: Vec<&str> = entries.iter().map(|(key, _)| key.as_str()).collect();
    let order: &[&str] = match dialect {
        Dialect::Anthropic => {
            assert!(
                keys.array_windows().all(|[a, b]| a < b),
                "{dialect:?} top-level keys out of order or unknown: {keys:?}"
            );
            return;
        }
        Dialect::Chat => &CHAT_KEYS,
        Dialect::Responses => &RESPONSES_KEYS,
    };
    let places: Option<Vec<usize>> = keys
        .iter()
        .map(|key| order.iter().position(|known| known == key))
        .collect();
    let ordered = places.is_some_and(|places| places.array_windows().all(|[a, b]| a < b));
    assert!(
        ordered,
        "{dialect:?} top-level keys out of order or unknown: {keys:?}"
    );
}

/// The request `request` makes for `input`, its body checked by
/// [`assert_canonical`].
pub(crate) fn checked(request: Request, input: &RequestInput<'_>) -> HttpRequest {
    let sent = request(input);
    assert_canonical(input.provider.dialect, &sent.body);
    sent
}

/// The request `request` makes for one step on `provider` that sends
/// `messages` with `system` and the two tools at `effort`.
pub(crate) fn build(
    request: Request,
    provider: &InlineProvider,
    model: &str,
    system: &str,
    messages: &[Message],
    effort: Option<Effort>,
) -> HttpRequest {
    send(
        request,
        provider,
        model,
        system,
        Messages::new(messages),
        effort,
    )
}

/// The request function of `dialect` and the model its bodies are built for.
pub(crate) fn codec(dialect: Dialect) -> (Request, &'static str) {
    match dialect {
        Dialect::Anthropic => (super::anthropic::request, "claude-sonnet-5-5"),
        Dialect::Responses => (super::responses::request, "gpt-6-luna"),
        Dialect::Chat => (super::chat::request, "gpt-6-luna"),
    }
}

/// The body a step on a `dialect` binding writes for `messages`, with
/// system text and the two tools.
pub(crate) fn body(dialect: Dialect, messages: Messages<'_>) -> Vec<u8> {
    let (request, model) = codec(dialect);
    let provider = provider(dialect, "https://example.com/v1");
    send(request, &provider, model, "be brief", messages, None).body
}

/// [`build`] for a [`Messages`] view.
pub(super) fn send(
    request: Request,
    provider: &InlineProvider,
    model: &str,
    system: &str,
    messages: Messages<'_>,
    effort: Option<Effort>,
) -> HttpRequest {
    let caps = caps(provider, model);
    let fields =
        request_fields(provider.dialect, model, &caps, effort, true).expect("the binding runs");
    checked(
        request,
        &RequestInput {
            provider,
            name: NAME,
            cred: None,
            model,
            session: "s1",
            system,
            messages,
            tools: &tools(),
            tool_choice: crate::provider::ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: CacheTtl::FiveMinutes,
            dir: Path::new("/nonexistent"),
        },
    )
}

/// Sends a `hi` step on `dialect`, made by `request`, to a fake with
/// `reply` scripted and reads its response to the end.
pub(crate) fn step(
    dialect: Dialect,
    request: Request,
    reply: Reply,
) -> (Vec<Emit>, Outcome, FakeProvider) {
    run(dialect, reply, |base_url| {
        build(
            request,
            &provider(dialect, base_url),
            "fake-model",
            "be brief",
            &[user("hi")],
            None,
        )
    })
}

/// [`step`] with a stream of `frames`.
pub(crate) fn stream(
    dialect: Dialect,
    request: Request,
    frames: Vec<Frame>,
) -> (Vec<Emit>, Outcome) {
    let (emits, outcome, _fake) = step(dialect, request, Reply::sse(frames));
    (emits, outcome)
}

/// Starts a fake with `reply` scripted, sends it the request `build`
/// makes for the fake's base URL, and reads the response on `dialect` to
/// its outcome.
pub(crate) fn run(
    dialect: Dialect,
    reply: Reply,
    build: impl FnOnce(&str) -> HttpRequest,
) -> (Vec<Emit>, Outcome, FakeProvider) {
    let fake = FakeProvider::start([reply]);
    let request = build(&fake.base_url());
    let (tx, rx) = mpsc::channel();
    let _attempt = http::start(request, 256 << 10, move |event| tx.send(event).is_ok())
        .expect("the attempt starts");
    let mut response = Response::new(dialect, STEP);
    let mut emits = Vec::new();
    loop {
        let event: AttemptEvent = rx.recv_timeout(WAIT).expect("the attempt goes on");
        if let Some(outcome) = response.on_event(event, &mut emits) {
            return (emits, outcome, fake);
        }
    }
}

pub(crate) fn output(outcome: Outcome) -> StepOutput {
    outcome.expect("the step completes")
}

pub(crate) fn failed(outcome: Outcome) -> Failure {
    match outcome {
        Err(failure) => failure,
        Ok(output) => unreachable!("the step should fail, got {output:?}"),
    }
}
