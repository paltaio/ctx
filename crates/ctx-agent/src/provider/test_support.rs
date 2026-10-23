//! What the codec tests share: a binding, its capability set and tools,
//! the messages of a conversation, and one step sent to the fake provider
//! and read the way the worker's main thread reads it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{Value, json};

use super::fake::{FakeProvider, Frame, Reply};
use super::http::{self, AttemptEvent, HttpRequest};
use super::{
    CapabilitySet, CapabilitySource, Emit, Failure, Message, Messages, Outcome, RequestInput,
    Response, StepId, StepOutput, ToolDef, ToolResultMessage, anthropic, chat, oracle,
    request_fields, responses,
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
        extras: None,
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
    let caps = caps(provider, model);
    let fields =
        request_fields(provider.dialect, model, &caps, effort, true).expect("the binding runs");
    request(&RequestInput {
        provider,
        name: NAME,
        cred: None,
        model,
        session: "s1",
        system,
        messages: Messages::new(messages),
        tools: &tools(),
        tool_choice: crate::provider::ToolChoice::Auto,
        caps: &caps,
        fields: &fields.fields,
        cache_ttl: CacheTtl::FiveMinutes,
        dir: Path::new("/nonexistent"),
    })
}

/// Asserts that the request of a step on `dialect` that sends `messages`
/// has the body the reference encoder builds for `expected`.
pub(crate) fn assert_body(dialect: Dialect, messages: Messages<'_>, expected: &[Message]) {
    let (model, request): (&str, Request) = match dialect {
        Dialect::Anthropic => ("claude-sonnet-5-5", anthropic::request),
        Dialect::Responses => ("gpt-6-luna", responses::request),
        Dialect::Chat => ("gpt-6-luna", chat::request),
    };
    let provider = provider(dialect, "https://example.com/v1");
    let caps = caps(&provider, model);
    let fields = request_fields(dialect, model, &caps, None, true).expect("the binding runs");
    let input = RequestInput {
        provider: &provider,
        name: NAME,
        cred: None,
        model,
        session: "s1",
        system: "be brief",
        messages,
        tools: &tools(),
        tool_choice: crate::provider::ToolChoice::Auto,
        caps: &caps,
        fields: &fields.fields,
        cache_ttl: CacheTtl::FiveMinutes,
        dir: Path::new("/nonexistent"),
    };
    let sent = request(&input);
    assert_eq!(
        String::from_utf8_lossy(&sent.body),
        String::from_utf8_lossy(&oracle::body(&input, expected)),
        "{dialect:?}"
    );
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
