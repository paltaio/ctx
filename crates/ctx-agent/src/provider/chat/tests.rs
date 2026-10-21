//! The Chat Completions codec against the fake provider: each request goes
//! out on an attempt thread and its events are read the way the worker's
//! main thread reads them.

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::config::CacheTtl;
use crate::protocol::{Capabilities, Effort, InlineProvider, RetryReason, Secret, Stop, Usage};
use crate::provider::fake::{
    Block as FakeBlock, FakeProvider, Frame, Reply, Tokens, chat_stream, openai_error,
};
use crate::provider::http::{self, AttemptEvent};
use crate::provider::{
    CapabilitySource, Codec, FailureKind, Response, ToolDef, ToolResultMessage, request_fields,
};
use crate::store::AssistantRecord;

const WAIT: Duration = Duration::from_secs(10);
const TOKENS: Tokens = Tokens {
    input: 120,
    output: 7,
    cache_read: 100,
    cache_write: 3,
    reasoning: 2,
};

fn provider(base_url: &str) -> InlineProvider {
    InlineProvider {
        dialect: Dialect::Chat,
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

fn caps(provider: &InlineProvider, model: &str) -> CapabilitySet {
    CapabilitySet::resolve(CapabilitySource::from(provider), model)
}

fn tools() -> Vec<ToolDef> {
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

fn user(text: &str) -> Message {
    Message::User(vec![StoredPart::Text { text: text.into() }])
}

/// The request of one step that sends `messages` with `system` and the
/// two tools on `provider` at `effort`.
fn build(
    provider: &InlineProvider,
    model: &str,
    system: &str,
    messages: &[Message],
    effort: Option<Effort>,
) -> HttpRequest {
    let caps = caps(provider, model);
    let fields =
        request_fields(Dialect::Chat, model, &caps, effort, true).expect("the binding runs");
    request(&RequestInput {
        provider,
        model,
        session: "s1",
        system,
        messages,
        tools: &tools(),
        caps: &caps,
        fields: &fields.fields,
        cache_ttl: CacheTtl::FiveMinutes,
        dir: Path::new("/nonexistent"),
    })
}

fn sent_json(sent: &HttpRequest) -> Value {
    serde_json::from_slice(&sent.body).expect("a JSON body")
}

/// Sends one step to a fake with `reply` scripted and reads its response
/// to the end.
fn run(reply: Reply) -> (Vec<Emit>, Outcome, FakeProvider) {
    let fake = FakeProvider::start([reply]);
    let provider = provider(&fake.base_url());
    let request = build(&provider, "fake-model", "be brief", &[user("hi")], None);
    let (tx, rx) = mpsc::channel();
    let _attempt = http::start(request, 256 << 10, move |event| tx.send(event).is_ok())
        .expect("the attempt starts");
    let mut response = Response::new(Codec::Chat);
    let mut emits = Vec::new();
    loop {
        let event: AttemptEvent = rx.recv_timeout(WAIT).expect("the attempt goes on");
        if let Some(outcome) = response.on_event(event, &mut emits) {
            return (emits, outcome, fake);
        }
    }
}

/// Runs a stream of `frames`.
fn stream(frames: Vec<Frame>) -> (Vec<Emit>, Outcome) {
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    (emits, outcome)
}

/// A chunk whose choice 0 carries `delta`.
fn delta(delta: &Value) -> Frame {
    Frame::data(&json!({"id": "c1", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]}))
}

/// A chunk whose choice 0 carries the call fragments `calls`.
fn calls(calls: &Value) -> Frame {
    delta(&json!({"tool_calls": calls}))
}

fn finish(reason: &str) -> Frame {
    Frame::data(&json!({"id": "c1", "choices": [{"index": 0, "delta": {},
        "finish_reason": reason}]}))
}

fn chat_usage(prompt: u64, completion: u64) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion,
           "total_tokens": prompt + completion})
}

fn output(outcome: Outcome) -> StepOutput {
    outcome.expect("the step completes")
}

fn failed(outcome: Outcome) -> Failure {
    match outcome {
        Err(failure) => failure,
        Ok(output) => unreachable!("the step should fail, got {output:?}"),
    }
}

fn call_part(id: &str, name: &str, args: &str) -> NeutralPart {
    NeutralPart::ToolCall {
        call_id: id.into(),
        name: name.into(),
        args: args.into(),
        extras: None,
    }
}

fn tool_calls(output: &StepOutput) -> Vec<(String, String, String)> {
    output
        .parts
        .iter()
        .filter_map(|part| match part {
            NeutralPart::ToolCall {
                call_id,
                name,
                args,
                ..
            } => Some((call_id.clone(), name.clone(), args.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn reasoning_and_text_stream_as_deltas_with_finals_at_completion() {
    let blocks = [
        FakeBlock::thinking(&["let me ", "look"], ""),
        FakeBlock::text(&["Hel", "lo"]),
    ];
    let (emits, outcome, fake) = run(Reply::sse(chat_stream(&blocks, "stop", TOKENS)));
    assert_eq!(
        emits,
        [
            Emit::Reasoning("let me ".into()),
            Emit::Reasoning("look".into()),
            Emit::Text("Hel".into()),
            Emit::Text("lo".into()),
            Emit::ReasoningFinal("let me look".into()),
            Emit::TextFinal("Hello".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert_eq!(
        output.native.json,
        json!({"role": "assistant", "content": "Hello", "reasoning_content": "let me look"})
    );
    assert_eq!(
        output.parts,
        [
            NeutralPart::Reasoning {
                dialect: Dialect::Chat,
                summary: Some("let me look".into()),
                data: json!({"reasoning_content": "let me look"}),
            },
            NeutralPart::Text {
                text: "Hello".into()
            },
        ]
    );
    assert_eq!(
        output.usage,
        Some(Usage {
            input_tokens: 120,
            output_tokens: 7,
            cache_read_tokens: 100,
            cache_write_tokens: 3,
            reasoning_tokens: Some(2),
        })
    );
    let sent = &fake.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/chat/completions")
    );
}

#[test]
fn calls_keyed_by_index_assemble_in_the_order_they_opened() {
    let (emits, outcome) = stream(vec![
        calls(&json!([{"index": 1, "id": "b", "type": "function",
                      "function": {"name": "shell", "arguments": "{\"command\":"}}])),
        calls(&json!([{"index": 0, "id": "a", "type": "function",
                      "function": {"name": "read", "arguments": ""}}])),
        calls(
            &json!([{"index": 1, "id": "other", "function": {"name": "shell",
                      "arguments": "\"ls\"}"}, "extra_content": {"sig": 1}}]),
        ),
        calls(
            &json!([{"index": 0, "function": {"arguments": "{\"path\":\"x\"}"},
                      "extra_content": {"sig": 2}}]),
        ),
        calls(&json!([{"index": 0, "extra_content": {"sig": 3}}])),
        finish("tool_calls"),
        Frame::done(),
    ]);
    assert!(emits.is_empty(), "{emits:?}");
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::ToolUse);
    assert_eq!(
        output.parts,
        [
            NeutralPart::ToolCall {
                call_id: "b".into(),
                name: "shell".into(),
                args: "{\"command\":\"ls\"}".into(),
                extras: Some(json!({"extra_content": {"sig": 1}})),
            },
            NeutralPart::ToolCall {
                call_id: "a".into(),
                name: "read".into(),
                args: "{\"path\":\"x\"}".into(),
                extras: Some(json!({"extra_content": {"sig": 3}})),
            },
        ]
    );
    assert_eq!(
        output.native.json,
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "b", "type": "function", "extra_content": {"sig": 1},
             "function": {"name": "shell", "arguments": "{\"command\":\"ls\"}"}},
            {"id": "a", "type": "function", "extra_content": {"sig": 3},
             "function": {"name": "read", "arguments": "{\"path\":\"x\"}"}}
        ]})
    );
}

#[test]
fn calls_without_an_index_are_keyed_by_id_then_continue_the_last_call() {
    let (_, outcome) = stream(vec![
        calls(&json!([{"id": "a", "function": {"name": "read", "arguments": "{\"path\":"}}])),
        calls(&json!([{"id": "b", "function": {"name": "shell", "arguments": "{\"command\":"}}])),
        calls(&json!([{"id": "a", "function": {"arguments": "\"x\"}"}}])),
        calls(&json!([{"function": {"arguments": "\"ls\"}"}}])),
        finish("tool_calls"),
        Frame::done(),
    ]);
    let output = output(outcome);
    assert_eq!(
        tool_calls(&output),
        [
            ("a".into(), "read".into(), "{\"path\":\"x\"}".into()),
            ("b".into(), "shell".into(), "{\"command\":\"ls\"}".into()),
        ]
    );
}

#[test]
fn arguments_whole_in_one_chunk_or_sent_as_an_object_are_kept_as_text() {
    let (_, outcome) = stream(vec![
        calls(&json!([{"index": 0, "id": "a", "type": "function",
                      "function": {"name": "read", "arguments": "{\"path\": \"whole\"}"}}])),
        calls(&json!([{"index": 1, "id": "b", "type": "function",
                      "function": {"name": "read", "arguments": {"path": "object"}}}])),
        finish("tool_calls"),
        Frame::done(),
    ]);
    let output = output(outcome);
    assert_eq!(
        tool_calls(&output),
        [
            ("a".into(), "read".into(), "{\"path\": \"whole\"}".into()),
            ("b".into(), "read".into(), "{\"path\":\"object\"}".into()),
        ]
    );
}

#[test]
fn calls_without_an_id_get_one_from_their_position() {
    let (_, outcome) = stream(vec![
        calls(&json!([{"index": 0, "function": {"name": "read", "arguments": "{}"}}])),
        calls(
            &json!([{"index": 1, "id": "real", "function": {"name": "shell",
                      "arguments": "{}"}}]),
        ),
        calls(&json!([{"function": {"name": "read", "arguments": "{}"}}])),
        calls(&json!([{"index": 3, "function": {"arguments": "{}"}}])),
        finish("stop"),
        Frame::done(),
    ]);
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::ToolUse);
    assert_eq!(
        tool_calls(&output),
        [
            ("call_1".into(), "read".into(), "{}".into()),
            ("real".into(), "shell".into(), "{}".into()),
            ("call_3".into(), "read".into(), "{}".into()),
            ("call_4".into(), String::new(), "{}".into()),
        ]
    );
    let ids: Vec<&Value> = output.native.json["tool_calls"]
        .as_array()
        .expect("tool calls")
        .iter()
        .map(|call| &call["id"])
        .collect();
    assert_eq!(ids, ["call_1", "real", "call_3", "call_4"]);
}

#[test]
fn the_reasoning_field_is_stored_and_shown() {
    let (emits, outcome) = stream(vec![
        delta(&json!({"reasoning": "a"})),
        delta(&json!({"reasoning": "b", "content": "ok"})),
        finish("stop"),
        Frame::done(),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("a".into()),
            Emit::Reasoning("b".into()),
            Emit::Text("ok".into()),
            Emit::ReasoningFinal("ab".into()),
            Emit::TextFinal("ok".into()),
        ]
    );
    assert_eq!(
        output(outcome).native.json,
        json!({"role": "assistant", "content": "ok", "reasoning": "ab"})
    );
}

#[test]
fn reasoning_details_are_joined_and_show_their_readable_text() {
    let encrypted = json!({"type": "reasoning.encrypted", "data": "opaque", "index": 2});
    let (emits, outcome) = stream(vec![
        delta(&json!({"reasoning_details": [
            {"type": "reasoning.summary", "summary": "plan", "index": 0}
        ]})),
        delta(&json!({"reasoning_details": [
            {"type": "reasoning.text", "text": " it", "signature": null, "index": 1},
            encrypted
        ]})),
        delta(&json!({"content": "done"})),
        finish("stop"),
        Frame::done(),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("plan".into()),
            Emit::Reasoning(" it".into()),
            Emit::Text("done".into()),
            Emit::ReasoningFinal("plan it".into()),
            Emit::TextFinal("done".into()),
        ]
    );
    let output = output(outcome);
    let details = json!([
        {"type": "reasoning.summary", "summary": "plan", "index": 0},
        {"type": "reasoning.text", "text": " it", "signature": null, "index": 1},
        encrypted
    ]);
    assert_eq!(output.native.json["reasoning_details"], details);
    assert_eq!(
        output.parts[0],
        NeutralPart::Reasoning {
            dialect: Dialect::Chat,
            summary: Some("plan it".into()),
            data: json!({"reasoning_details": details}),
        }
    );
}

#[test]
fn reasoning_streamed_in_two_fields_is_shown_from_one() {
    let (emits, outcome) = stream(vec![
        delta(&json!({"reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]})),
        delta(&json!({"reasoning": "think",
                     "reasoning_details": [{"type": "reasoning.text", "text": "think"}]})),
        delta(&json!({"reasoning": " more",
                     "reasoning_details": [{"type": "reasoning.text", "text": " more"}]})),
        finish("stop"),
        Frame::done(),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("think".into()),
            Emit::Reasoning(" more".into()),
            Emit::ReasoningFinal("think more".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert!(output.is_empty());
    assert_eq!(output.native.json["reasoning"], "think more");
    assert_eq!(
        output.native.json["reasoning_details"],
        json!([
            {"type": "reasoning.encrypted", "data": "x"},
            {"type": "reasoning.text", "text": "think"},
            {"type": "reasoning.text", "text": " more"}
        ])
    );
}

#[test]
fn empty_reasoning_fields_store_no_reasoning() {
    let (emits, outcome) = stream(vec![
        delta(&json!({"reasoning": "", "reasoning_details": [], "content": "Hel"})),
        delta(&json!({"reasoning": "", "reasoning_details": [], "content": "lo"})),
        finish("stop"),
        Frame::done(),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Text("Hel".into()),
            Emit::Text("lo".into()),
            Emit::TextFinal("Hello".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(
        output.parts,
        [NeutralPart::Text {
            text: "Hello".into()
        }]
    );
    assert_eq!(
        output.native.json,
        json!({"role": "assistant", "content": "Hello"})
    );
}

#[test]
fn usage_comes_from_the_last_chunk_that_carries_it() {
    let last = json!({"id": "c1", "choices": [{"index": 0, "delta": {},
                      "finish_reason": "stop"}], "usage": chat_usage(50, 5)});
    let early = json!({"id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"},
                       "finish_reason": null}], "usage": chat_usage(1, 1)});
    let (_, outcome) = stream(vec![Frame::data(&early), Frame::data(&last), Frame::done()]);
    let usage = output(outcome).usage.expect("usage");
    assert_eq!((usage.input_tokens, usage.output_tokens), (50, 5));
    assert_eq!(usage.reasoning_tokens, None);

    let (_, outcome) = stream(vec![
        delta(&json!({"content": "hi"})),
        finish("stop"),
        Frame::data(&json!({"choices": [], "usage": null})),
        Frame::done(),
    ]);
    assert_eq!(output(outcome).usage, None);
}

#[test]
fn a_top_level_error_chunk_fails_the_attempt_at_the_status_of_its_code() {
    let chunk = json!({"id": "c1", "choices": [{"index": 0, "delta": {"content": ""},
                       "finish_reason": "error"}],
                       "error": {"code": 429, "message": "slow down"}});
    let (emits, outcome) = stream(vec![
        delta(&json!({"content": "partial"})),
        Frame::data(&chunk),
        Frame::done(),
    ]);
    assert_eq!(emits, [Emit::Text("partial".into())]);
    let failure = failed(outcome);
    assert_eq!(
        failure.kind,
        FailureKind::Retryable(RetryReason::RateLimited)
    );
    assert_eq!(
        (failure.message.as_str(), failure.status),
        ("slow down", None)
    );
    assert!(failure.is_rate_limit());
}

#[test]
fn an_error_body_is_classified_by_its_code() {
    let (_, outcome, _fake) = run(Reply::json(
        200,
        &json!({"error": {"code": 503, "message": "no provider"}}),
    ));
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Server));
    assert_eq!(failure.status, None);
    let (_, outcome, _fake) = run(Reply::json(
        400,
        &openai_error(
            "invalid_request_error",
            Some("context_length_exceeded"),
            "long",
        ),
    ));
    assert_eq!(failed(outcome).kind, FailureKind::Overflow);
}

#[test]
fn finish_reasons_decide_the_stop() {
    let cases = [
        ("stop", StepStop::End),
        ("tool_calls", StepStop::End),
        ("function_call", StepStop::End),
        ("length", StepStop::Length { cut_call: false }),
        (
            "content_filter",
            StepStop::Refusal {
                message: "the provider's content filter stopped the output".into(),
            },
        ),
        (
            "error",
            StepStop::Error {
                message: "the provider ended the output with an error".into(),
            },
        ),
        (
            "aborted",
            StepStop::Error {
                message: "the provider ended the output with finish_reason aborted".into(),
            },
        ),
    ];
    for (reason, stop) in cases {
        let (emits, outcome) = stream(vec![delta(&json!({"content": "hi"})), finish(reason)]);
        assert_eq!(
            emits,
            [Emit::Text("hi".into()), Emit::TextFinal("hi".into())],
            "{reason}"
        );
        assert_eq!(output(outcome).stop, stop, "{reason}");
    }
    for reason in ["stop", "tool_calls", "function_call"] {
        let (_, outcome) = stream(vec![
            calls(&json!([{"index": 0, "id": "a", "function": {"name": "read",
                          "arguments": "{}"}}])),
            finish(reason),
            Frame::done(),
        ]);
        assert_eq!(output(outcome).stop, StepStop::ToolUse, "{reason}");
    }
    let (emits, outcome) = stream(vec![
        delta(&json!({"content": "hi"})),
        finish("insufficient_system_resource"),
        Frame::done(),
    ]);
    assert_eq!(emits, [Emit::Text("hi".into())]);
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Server));
    assert_eq!(
        (failure.message.as_str(), failure.status),
        (
            "the provider ran out of resources (insufficient_system_resource)",
            None
        )
    );
}

#[test]
fn a_refusal_delta_makes_the_stop_a_refusal() {
    let (_, outcome) = stream(vec![
        delta(&json!({"refusal": "I can't"})),
        delta(&json!({"refusal": " help", "content": null})),
        finish("stop"),
        Frame::done(),
    ]);
    assert_eq!(
        output(outcome).stop,
        StepStop::Refusal {
            message: "the model refused the request: I can't help".into()
        }
    );
    let long = "é".repeat(2000);
    let (_, outcome) = stream(vec![delta(&json!({"refusal": long})), finish("stop")]);
    let StepStop::Refusal { message } = output(outcome).stop else {
        unreachable!("a refusal");
    };
    assert_eq!(message.len(), 2047);
}

#[test]
fn the_output_completes_at_done_or_at_the_end_after_a_finish_reason() {
    let (emits, outcome) = stream(vec![
        delta(&json!({"content": "hi"})),
        finish("stop"),
        Frame::data(&json!({"choices": [], "usage": chat_usage(3, 1)})),
    ]);
    assert_eq!(emits.last(), Some(&Emit::TextFinal("hi".into())));
    let at_end = output(outcome);
    assert_eq!(at_end.stop, StepStop::End);
    assert!(at_end.usage.is_some());

    let (emits, outcome) = stream(vec![
        delta(&json!({"content": "hi"})),
        finish("stop"),
        Frame::done(),
        delta(&json!({"content": "late"})),
        Frame::raw("data: not json\n\n"),
    ]);
    assert_eq!(
        emits,
        [Emit::Text("hi".into()), Emit::TextFinal("hi".into())]
    );
    assert_eq!(
        output(outcome).native.json,
        json!({"role": "assistant", "content": "hi"})
    );
}

#[test]
fn a_stream_without_a_finish_reason_fails_as_network() {
    for frames in [
        vec![delta(&json!({"content": "hi"})), Frame::done()],
        vec![delta(&json!({"content": "hi"}))],
        vec![
            delta(&json!({"content": "hi"})),
            Frame::raw("data: {\"choices\": ["),
        ],
    ] {
        let (emits, outcome) = stream(frames);
        assert_eq!(emits, [Emit::Text("hi".into())]);
        let failure = failed(outcome);
        assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Network));
        assert_eq!(failure.message, "the stream ended before a finish reason");
    }
    let (_, outcome) = stream(vec![Frame::raw("data: {\"choices\"\n\n")]);
    assert_eq!(
        failed(outcome).message,
        "the stream sent an event that is not JSON"
    );
}

#[test]
fn a_length_stop_drops_the_last_call_when_its_arguments_do_not_parse() {
    let (_, outcome) = stream(vec![
        delta(&json!({"content": "working"})),
        calls(&json!([{"index": 0, "id": "a", "function": {"name": "read",
                      "arguments": "{\"path\""}}])),
        calls(
            &json!([{"index": 1, "id": "b", "function": {"name": "shell",
                      "arguments": "{\"command\": \"ec"}}]),
        ),
        finish("length"),
        Frame::done(),
    ]);
    let output_cut = output(outcome);
    assert_eq!(output_cut.stop, StepStop::Length { cut_call: true });
    assert_eq!(
        output_cut.parts,
        [
            NeutralPart::Text {
                text: "working".into()
            },
            call_part("a", "read", "{\"path\""),
        ]
    );
    assert_eq!(
        output_cut.native.json["tool_calls"],
        json!([{"id": "a", "type": "function",
                "function": {"name": "read", "arguments": "{\"path\""}}])
    );

    let (_, outcome) = stream(vec![
        calls(&json!([{"index": 0, "id": "a", "function": {"name": "read",
                      "arguments": "{\"path\": \"x\"}"}}])),
        finish("length"),
    ]);
    let whole = output(outcome);
    assert_eq!(whole.stop, StepStop::Length { cut_call: false });
    assert_eq!(whole.parts, [call_part("a", "read", "{\"path\": \"x\"}")]);
}

#[test]
fn only_choice_zero_is_read() {
    let (emits, outcome) = stream(vec![
        Frame::data(&json!({"choices": [
            {"index": 1, "delta": {"content": "other"}, "finish_reason": "stop"},
            {"index": 0, "delta": {"content": "mine"}, "finish_reason": null}
        ]})),
        finish("stop"),
    ]);
    assert_eq!(
        emits,
        [Emit::Text("mine".into()), Emit::TextFinal("mine".into())]
    );
    assert_eq!(output(outcome).stop, StepStop::End);
}

fn chat_item(base_url: &str, model: &str, native: Value, parts: Vec<NeutralPart>) -> Message {
    Message::from(AssistantRecord {
        at: String::new(),
        id: 3,
        turn: 1,
        step: 1,
        provider: "p".into(),
        dialect: Dialect::Chat,
        base_url: base_url.into(),
        model: model.into(),
        parts,
        native: Native {
            dialect: Dialect::Chat,
            json: native,
        },
        stop: Stop::ToolUse,
        usage: Usage::default(),
    })
}

fn anthropic_item(parts: Vec<NeutralPart>) -> Message {
    Message::from(AssistantRecord {
        at: String::new(),
        id: 5,
        turn: 1,
        step: 2,
        provider: "a".into(),
        dialect: Dialect::Anthropic,
        base_url: "https://api.anthropic.com".into(),
        model: "claude-opus-5-5".into(),
        parts,
        native: Native {
            dialect: Dialect::Anthropic,
            json: json!([]),
        },
        stop: Stop::ToolUse,
        usage: Usage::default(),
    })
}

fn result(call_id: &str, ok: bool, content: Vec<StoredPart>) -> Message {
    Message::ToolResult(ToolResultMessage {
        call_id: call_id.into(),
        name: "read".into(),
        ok,
        content,
    })
}

fn text(text: &str) -> StoredPart {
    StoredPart::Text { text: text.into() }
}

#[test]
fn the_request_sends_its_keys_in_order_with_the_conversation() {
    let mut provider = provider("https://api.openai.com/v1/");
    provider.headers.insert("X-Title".into(), "ctx".into());
    provider.headers.insert(
        "Content-Type".into(),
        "application/json; charset=utf-8".into(),
    );
    let messages = vec![
        user("hi"),
        anthropic_item(vec![
            NeutralPart::Reasoning {
                dialect: Dialect::Anthropic,
                summary: Some("plan".into()),
                data: json!({}),
            },
            NeutralPart::Text {
                text: "reading".into(),
            },
            call_part("toolu_9", "read", "{\"path\": \"b\"}"),
        ]),
        result("toolu_9", true, vec![text("A"), text("B")]),
        result(
            "toolu_10",
            false,
            vec![
                StoredPart::Image {
                    media_type: "image/png".into(),
                    file: "files/shot.png".into(),
                },
                text("missing"),
            ],
        ),
        Message::User(vec![text("one"), text("two")]),
    ];
    let sent = build(
        &provider,
        "gpt-6-luna",
        "be brief",
        &messages,
        Some(Effort::High),
    );
    assert_eq!(sent.url, "https://api.openai.com/v1/chat/completions");
    let headers: Vec<(&str, &str)> = sent
        .headers
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_str()))
        .collect();
    assert_eq!(
        headers,
        [
            ("authorization", "Bearer sk-test"),
            ("Content-Type", "application/json; charset=utf-8"),
            ("X-Title", "ctx"),
        ]
    );
    let body = String::from_utf8(sent.body.clone()).expect("UTF-8");
    let mut from = 0;
    for piece in [
        r#"{"model":"gpt-6-luna","messages":["#,
        r#"],"tools":["#,
        r#"],"tool_choice":"auto","stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":32000,"reasoning_effort":"none","prompt_cache_key":"s1"}"#,
    ] {
        let at = body[from..].find(piece).map(|at| from + at);
        assert!(at.is_some(), "{piece} after byte {from} in {body}");
        from = at.unwrap_or_default() + piece.len();
    }
    assert_eq!(from, body.len());
    let body = sent_json(&sent);
    assert_eq!(
        body["tools"][0],
        json!({"type": "function", "function": {"name": "read", "description": "Read a file.",
               "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})
    );
    assert_eq!(
        body["messages"],
        json!([
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "reading", "tool_calls": [
                {"id": "toolu_9", "type": "function",
                 "function": {"name": "read", "arguments": "{\"path\": \"b\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "toolu_9", "content": "A\nB"},
            {"role": "tool", "tool_call_id": "toolu_10", "content": "Error: missing"},
            {"role": "user", "content": [{"type": "text", "text":
                "[image attached: /nonexistent/files/shot.png (image/png, 0 bytes); the current model cannot view images]"}]},
            {"role": "user", "content": [{"type": "text", "text": "one"},
                                         {"type": "text", "text": "two"}]}
        ])
    );
}

#[test]
fn a_keyless_binding_sends_only_the_fields_its_capabilities_enable() {
    let mut provider = provider("http://localhost:8080/v1");
    provider.api_key = None;
    provider.capabilities = Some(Capabilities {
        stream_usage: Some(false),
        ..Capabilities::default()
    });
    let caps = caps(&provider, "qwen");
    let fields = request_fields(Dialect::Chat, "qwen", &caps, None, true).expect("fields");
    let sent = request(&RequestInput {
        provider: &provider,
        model: "qwen",
        session: "s1",
        system: "",
        messages: &[user("hi")],
        tools: &[],
        caps: &caps,
        fields: &fields.fields,
        cache_ttl: CacheTtl::FiveMinutes,
        dir: Path::new("/nonexistent"),
    });
    assert_eq!(
        sent.headers,
        [("content-type".to_owned(), "application/json".to_owned())]
    );
    assert_eq!(
        String::from_utf8(sent.body).expect("UTF-8"),
        r#"{"model":"qwen","messages":[{"content":"hi","role":"user"}],"stream":true}"#
    );
}

#[test]
fn effort_goes_out_as_reasoning_effort() {
    let mut provider = provider("https://api.deepseek.com");
    provider.capabilities = Some(Capabilities {
        max_tokens: Some(4000),
        ..Capabilities::default()
    });
    let body = sent_json(&build(
        &provider,
        "deepseek-flash",
        "",
        &[user("hi")],
        Some(Effort::High),
    ));
    assert_eq!(body["reasoning_effort"], "high");
    assert_eq!(body["max_tokens"], 4000);
    assert!(body.get("prompt_cache_key").is_none());
}

#[test]
fn chat_cache_control_marks_the_system_text_and_the_last_part() {
    let mut provider = provider("https://openrouter.ai/api/v1");
    provider.capabilities = Some(Capabilities {
        cache: Some(CacheMode::ChatCacheControl),
        ..Capabilities::default()
    });
    let messages = [
        user("hi"),
        anthropic_item(vec![call_part("c1", "read", "{}")]),
        result("c1", true, vec![text("A")]),
    ];
    let model = "anthropic/claude-sonnet-5-5";
    let body = sent_json(&build(&provider, model, "be brief", &messages, None));
    let sent = body["messages"].as_array().expect("messages");
    assert_eq!(
        sent[0],
        json!({"role": "system", "content": [{"type": "text", "text": "be brief",
               "cache_control": {"type": "ephemeral"}}]})
    );
    assert_eq!(sent[1], json!({"role": "user", "content": "hi"}));
    assert_eq!(
        sent[3],
        json!({"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}]})
    );
    let parts = [Message::User(vec![text("a"), text("b")])];
    let body = sent_json(&build(&provider, model, "", &parts, None));
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "a"},
               {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]}])
    );
}

/// A stored Chat item with every reasoning field and a call.
fn reasoned(base_url: &str, model: &str) -> Message {
    let native = json!({"role": "assistant", "content": null,
        "reasoning": "r", "reasoning_content": "rc",
        "reasoning_details": [{"type": "reasoning.text", "text": "r"}],
        "tool_calls": [{"id": "call_1", "type": "function", "extra_content": {"sig": 1},
                        "function": {"name": "read", "arguments": "{}"}}]});
    chat_item(
        base_url,
        model,
        native,
        vec![call_part("call_1", "read", "{}")],
    )
}

#[test]
fn a_native_replay_keeps_only_the_echoed_reasoning_field() {
    let base = "https://openrouter.ai/api/v1";
    let model = "openai/gpt-4.1-nano";
    let messages = [
        user("hi"),
        reasoned(base, model),
        result("call_1", true, vec![text("A")]),
    ];
    let body = sent_json(&build(&provider(base), model, "", &messages, None));
    assert_eq!(
        body["messages"][1],
        json!({"role": "assistant", "content": null,
               "reasoning_details": [{"type": "reasoning.text", "text": "r"}],
               "tool_calls": [{"id": "call_1", "type": "function", "extra_content": {"sig": 1},
                               "function": {"name": "read", "arguments": "{}"}}]})
    );
    let local = "http://localhost:8080/v1";
    let messages = [
        user("hi"),
        reasoned(local, model),
        result("call_1", true, vec![text("A")]),
    ];
    let body = sent_json(&build(&provider(local), model, "", &messages, None));
    let replayed = body["messages"][1].as_object().expect("a message");
    let keys: Vec<&str> = replayed.keys().map(String::as_str).collect();
    assert_eq!(keys, ["content", "role", "tool_calls"]);
}

#[test]
fn a_required_echo_field_is_written_empty_when_the_message_has_none() {
    let base = "https://api.deepseek.com";
    let model = "deepseek-flash";
    let plain = json!({"role": "assistant", "content": null,
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "read", "arguments": "{}"}}]});
    let messages = [
        user("hi"),
        chat_item(base, model, plain, vec![call_part("c1", "read", "{}")]),
        result("c1", true, vec![text("A")]),
        anthropic_item(vec![NeutralPart::Text { text: "ok".into() }]),
        user("more"),
    ];
    let body = sent_json(&build(&provider(base), model, "", &messages, None));
    assert_eq!(body["messages"][1]["reasoning_content"], "");
    assert_eq!(
        body["messages"][3],
        json!({"role": "assistant", "content": "ok", "reasoning_content": ""})
    );
    let mut details = provider(base);
    details.capabilities = Some(Capabilities {
        reasoning_echo: Some(ReasoningEcho::ReasoningDetails),
        ..Capabilities::default()
    });
    let body = sent_json(&build(&details, model, "", &messages, None));
    assert_eq!(body["messages"][3]["reasoning_details"], json!([]));
    assert!(body["messages"][3].get("reasoning_content").is_none());
}
