//! The Anthropic codec against the fake provider: each request goes out on
//! an attempt thread and its events are read the way the worker's main
//! thread reads them.

use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::protocol::{Effort, InlineProvider, RetryReason, Stop, Thinking, Usage};
use crate::provider::fake::{
    Block as FakeBlock, FakeProvider, Frame, Reply, Tokens, anthropic_error, anthropic_stream,
};
use crate::provider::test_support::{
    DOTTED_WIRE, LONG_WIRE, NAME, NATIVE_ID, call_part, caps, failed, foreign_ids, output, result,
    sent_json, text, tools, user,
};
use crate::provider::{FailureKind, Message, Outcome, ToolDef, request_fields, test_support};

fn provider(base_url: &str) -> InlineProvider {
    test_support::provider(Dialect::Anthropic, base_url)
}

/// The request of one step that sends `messages` to the provider at
/// `base_url`.
fn step_request(base_url: &str, messages: &[Message]) -> HttpRequest {
    let provider = provider(base_url);
    let caps = caps(&provider, "claude-sonnet-5-5");
    let fields = request_fields(Dialect::Anthropic, "claude-sonnet-5-5", &caps, None, true)
        .expect("the binding runs");
    test_support::checked(
        request,
        &RequestInput {
            provider: &provider,
            name: NAME,
            cred: None,
            model: "claude-sonnet-5-5",
            session: "s1",
            system: "be brief",
            messages: Messages::new(messages),
            tools: &[],
            tool_choice: crate::provider::ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: CacheTtl::FiveMinutes,
            dir: Path::new("/nonexistent"),
        },
    )
}

/// Sends one step to a fake with `reply` scripted and reads its response
/// to the end.
fn run(reply: Reply) -> (Vec<Emit>, Outcome, FakeProvider) {
    test_support::run(Dialect::Anthropic, reply, |base_url| {
        step_request(base_url, &[user("hi")])
    })
}

fn event(data: &Value) -> Frame {
    Frame::event(data["type"].as_str().unwrap_or_default(), data)
}

fn start(input: u64, cache_read: u64) -> Value {
    json!({"type": "message_start", "message": {"id": "msg_1", "type": "message",
        "role": "assistant", "content": [], "model": "claude-sonnet-5-5",
        "usage": {"input_tokens": input, "cache_read_input_tokens": cache_read,
                  "cache_creation_input_tokens": 0, "output_tokens": 1}}})
}

fn block_start(index: u64, block: &Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

fn delta(index: u64, delta: &Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

fn block_stop(index: u64) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

fn message_delta(stop: &str, output: u64) -> Value {
    json!({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": null},
           "usage": {"output_tokens": output}})
}

fn message_stop() -> Value {
    json!({"type": "message_stop"})
}

fn ping() -> Frame {
    event(&json!({"type": "ping"}))
}

#[test]
fn thinking_and_text_stream_as_deltas_and_finals_into_native_blocks() {
    let blocks = [
        FakeBlock::thinking(&["let me ", "look"], "sig-1"),
        FakeBlock::text(&["Hel", "lo"]),
    ];
    let tokens = Tokens {
        input: 10,
        output: 42,
        cache_read: 1000,
        cache_write: 200,
        reasoning: 0,
    };
    let (emits, outcome, fake) = run(Reply::sse(anthropic_stream(&blocks, "end_turn", tokens)));
    assert_eq!(
        emits,
        [
            Emit::Reasoning("let me ".into()),
            Emit::Reasoning("look".into()),
            Emit::ReasoningFinal("let me look".into()),
            Emit::Text("Hel".into()),
            Emit::Text("lo".into()),
            Emit::TextFinal("Hello".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert_eq!(
        output.native.json,
        json!([
            {"type": "thinking", "thinking": "let me look", "signature": "sig-1"},
            {"type": "text", "text": "Hello"}
        ])
    );
    assert_eq!(
        output.parts,
        [
            NeutralPart::Reasoning {
                dialect: Dialect::Anthropic,
                summary: Some("let me look".into()),
                data: json!({"type": "thinking", "thinking": "let me look", "signature": "sig-1"}),
            },
            NeutralPart::Text {
                text: "Hello".into()
            },
        ]
    );
    assert_eq!(
        output.usage,
        Some(Usage {
            input_tokens: 1210,
            output_tokens: 42,
            cache_read_tokens: 1000,
            cache_write_tokens: 200,
            reasoning_tokens: None,
        })
    );
    let sent = &fake.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/messages")
    );
}

#[test]
fn pings_anywhere_in_the_stream_change_nothing() {
    let frames = vec![
        ping(),
        event(&start(5, 0)),
        ping(),
        event(&block_start(0, &json!({"type": "text", "text": ""}))),
        ping(),
        event(&delta(0, &json!({"type": "text_delta", "text": "a"}))),
        ping(),
        event(&delta(0, &json!({"type": "text_delta", "text": "b"}))),
        event(&block_stop(0)),
        ping(),
        event(&message_delta("end_turn", 3)),
        ping(),
        event(&message_stop()),
    ];
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(
        emits,
        [
            Emit::Text("a".into()),
            Emit::Text("b".into()),
            Emit::TextFinal("ab".into())
        ]
    );
    assert_eq!(
        output(outcome).native.json,
        json!([{"type": "text", "text": "ab"}])
    );
}

#[test]
fn text_in_a_block_start_is_sent_before_its_deltas() {
    let frames = vec![
        event(&start(5, 0)),
        event(&block_start(0, &json!({"type": "text", "text": "Pre"}))),
        event(&delta(0, &json!({"type": "text_delta", "text": "fix"}))),
        event(&block_stop(0)),
        event(&message_delta("end_turn", 3)),
        event(&message_stop()),
    ];
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(
        emits,
        [
            Emit::Text("Pre".into()),
            Emit::Text("fix".into()),
            Emit::TextFinal("Prefix".into())
        ]
    );
    assert_eq!(
        output(outcome).parts,
        [NeutralPart::Text {
            text: "Prefix".into()
        }]
    );
}

#[test]
fn input_json_deltas_assemble_the_call_arguments_as_received() {
    let blocks = [
        FakeBlock::text(&["Reading."]),
        FakeBlock::call(
            "toolu_1",
            "read",
            &["{\"path\":", " \"a\", ", "\"limit\": 2}"],
        ),
    ];
    let (_, outcome, _fake) = run(Reply::sse(anthropic_stream(
        &blocks,
        "tool_use",
        Tokens::default(),
    )));
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::ToolUse);
    assert_eq!(
        output.parts[1],
        NeutralPart::ToolCall {
            call_id: "toolu_1".into(),
            name: "read".into(),
            args: "{\"path\": \"a\", \"limit\": 2}".into(),
            extras: None,
        }
    );
    assert_eq!(
        output.native.json[1],
        json!({"type": "tool_use", "id": "toolu_1", "name": "read",
               "input": {"path": "a", "limit": 2}})
    );
}

#[test]
fn a_length_stop_drops_a_cut_call() {
    let frames = vec![
        event(&start(5, 0)),
        event(&block_start(0, &json!({"type": "text", "text": ""}))),
        event(&delta(
            0,
            &json!({"type": "text_delta", "text": "Writing it."}),
        )),
        event(&block_stop(0)),
        event(&block_start(
            1,
            &json!({"type": "tool_use", "id": "toolu_2", "name": "write", "input": {}}),
        )),
        event(&delta(
            1,
            &json!({"type": "input_json_delta", "partial_json": "{\"path\": \"a"}),
        )),
        event(&block_stop(1)),
        event(&message_delta("max_tokens", 8)),
        event(&message_stop()),
    ];
    let (_, outcome, _fake) = run(Reply::sse(frames));
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::Length { cut_call: true });
    assert_eq!(
        output.parts,
        [NeutralPart::Text {
            text: "Writing it.".into()
        }]
    );
    assert_eq!(
        output.native.json,
        json!([{"type": "text", "text": "Writing it."}])
    );
    assert_eq!(output.stop.stored(), Some(Stop::Length));
}

#[test]
fn each_usage_field_takes_the_last_value_seen() {
    let frames = vec![
        event(&start(10, 500)),
        event(&block_start(0, &json!({"type": "text", "text": ""}))),
        event(&delta(0, &json!({"type": "text_delta", "text": "x"}))),
        event(&block_stop(0)),
        event(
            &json!({"type": "message_delta", "delta": {"stop_reason": null},
                      "usage": {"output_tokens": 7, "input_tokens": 12}}),
        ),
        event(
            &json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                      "usage": {"output_tokens": 30, "cache_read_input_tokens": null}}),
        ),
        event(&message_stop()),
    ];
    let (_, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(
        output(outcome).usage,
        Some(Usage {
            input_tokens: 512,
            output_tokens: 30,
            cache_read_tokens: 500,
            cache_write_tokens: 0,
            reasoning_tokens: None,
        })
    );
}

#[test]
fn crlf_lines_and_data_without_a_space_are_read() {
    let line = |data: &Value| Frame::raw(format!("event: x\r\ndata:{data}\r\n\r\n"));
    let frames = vec![
        line(&start(5, 0)),
        line(&block_start(0, &json!({"type": "text", "text": ""}))),
        line(&delta(0, &json!({"type": "text_delta", "text": "ok"}))),
        Frame::raw(": a comment\r\n\r\n"),
        line(&block_stop(0)),
        line(&message_delta("end_turn", 2)),
        Frame::raw("data: {\"type\":"),
        Frame::raw("\"message_stop\"}\r\n\r\n"),
    ];
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(emits.last(), Some(&Emit::TextFinal("ok".into())));
    assert_eq!(output(outcome).stop, StepStop::End);
}

#[test]
fn an_oversize_event_fails_the_stream_as_network() {
    let big = "a".repeat(crate::provider::sse::MAX_EVENT_BYTES);
    let frames = vec![
        event(&start(5, 0)),
        Frame::raw(format!("data: {big}")),
        Frame::raw("b\n\n"),
    ];
    let (_, outcome, _fake) = run(Reply::sse(frames));
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Network));
    assert!(
        failure.message.contains("larger than"),
        "{}",
        failure.message
    );
}

#[test]
fn a_stream_that_ends_before_message_stop_fails_as_network() {
    let mut frames = anthropic_stream(&[FakeBlock::text(&["Hi"])], "end_turn", Tokens::default());
    frames.pop();
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(emits.last(), Some(&Emit::TextFinal("Hi".into())));
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Network));
    assert_eq!(failure.status, None);

    let frames = anthropic_stream(&[FakeBlock::text(&["Hi"])], "end_turn", Tokens::default());
    let (_, outcome, _fake) = run(Reply::sse(frames).cut_after(400));
    assert_eq!(
        failed(outcome).kind,
        FailureKind::Retryable(RetryReason::Network)
    );
}

#[test]
fn a_mid_stream_error_is_classified_by_its_type() {
    let error = |kind: &str| {
        vec![
            event(&start(5, 0)),
            event(&block_start(0, &json!({"type": "text", "text": ""}))),
            event(&delta(0, &json!({"type": "text_delta", "text": "partial"}))),
            event(&anthropic_error(kind, "it broke")),
        ]
    };
    let (emits, outcome, _fake) = run(Reply::sse(error("overloaded_error")));
    assert_eq!(emits, [Emit::Text("partial".into())]);
    let failure = failed(outcome);
    assert_eq!(
        failure.kind,
        FailureKind::Retryable(RetryReason::Overloaded)
    );
    assert_eq!(
        (failure.message.as_str(), failure.status),
        ("it broke", None)
    );
    let (_, outcome, _fake) = run(Reply::sse(error("api_error")));
    assert_eq!(
        failed(outcome).kind,
        FailureKind::Retryable(RetryReason::Server)
    );
    let (_, outcome, _fake) = run(Reply::sse(error("invalid_request_error")));
    assert_eq!(failed(outcome).kind, FailureKind::Other);
}

#[test]
fn error_responses_are_classified_with_their_status_and_retry_after() {
    let (_, outcome, _fake) = run(Reply::json(
        529,
        &anthropic_error("overloaded_error", "busy"),
    ));
    let failure = failed(outcome);
    assert_eq!(
        failure.kind,
        FailureKind::Retryable(RetryReason::Overloaded)
    );
    assert_eq!(failure.status, Some(529));

    let reply =
        Reply::json(429, &anthropic_error("rate_limit_error", "slow")).header("retry-after", "7");
    let (_, outcome, _fake) = run(reply);
    let failure = failed(outcome);
    assert_eq!(
        failure.kind,
        FailureKind::Retryable(RetryReason::RateLimited)
    );
    assert_eq!(
        failure.retry_after.map(|r| r.delay),
        Some(Duration::from_secs(7))
    );

    let (_, outcome, _fake) = run(Reply::json(
        401,
        &anthropic_error("authentication_error", "bad key"),
    ));
    let failure = failed(outcome);
    assert_eq!(
        (failure.kind, failure.message.as_str()),
        (FailureKind::Auth, "bad key")
    );

    let overflow = anthropic_error(
        "invalid_request_error",
        "prompt is too long: 1000001 tokens > 1000000 maximum",
    );
    let (_, outcome, _fake) = run(Reply::json(400, &overflow));
    assert_eq!(failed(outcome).kind, FailureKind::Overflow);
    let (_, outcome, _fake) = run(Reply::json(
        413,
        &anthropic_error("request_too_large", "too big"),
    ));
    assert_eq!(failed(outcome).kind, FailureKind::Overflow);

    let thinking = anthropic_error(
        "invalid_request_error",
        "\"thinking.type.enabled\" is not supported for this model",
    );
    let (_, outcome, _fake) = run(Reply::json(400, &thinking));
    assert_eq!(
        failed(outcome).kind,
        FailureKind::Thinking(Thinking::Adaptive)
    );
}

#[test]
fn a_200_that_is_not_a_stream_is_read_as_json() {
    let (_, outcome, _fake) = run(Reply::json(
        200,
        &anthropic_error("overloaded_error", "busy"),
    ));
    let failure = failed(outcome);
    assert_eq!(
        failure.kind,
        FailureKind::Retryable(RetryReason::Overloaded)
    );
    assert_eq!(failure.status, None);
    let (_, outcome, _fake) = run(Reply::json(200, &json!({"content": []})));
    assert_eq!(failed(outcome).kind, FailureKind::Other);
}

#[test]
fn a_refusal_names_its_category() {
    let frames = vec![
        event(&start(5, 0)),
        event(&json!({"type": "message_delta",
            "delta": {"stop_reason": "refusal",
                      "stop_details": {"type": "refusal", "category": "cyber", "explanation": null}},
            "usage": {"output_tokens": 0}})),
        event(&message_stop()),
    ];
    let (_, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(
        output(outcome).stop,
        StepStop::Refusal {
            message: "the model refused the request (category cyber)".into()
        }
    );
}

#[test]
fn an_omitted_thinking_block_is_stored_with_its_signature_and_shows_nothing() {
    let frames = vec![
        event(&start(5, 0)),
        event(&block_start(
            0,
            &json!({"type": "thinking", "thinking": "", "signature": ""}),
        )),
        event(&delta(
            0,
            &json!({"type": "thinking_delta", "thinking": ""}),
        )),
        event(&delta(
            0,
            &json!({"type": "signature_delta", "signature": "EqQ"}),
        )),
        event(&block_stop(0)),
        event(&block_start(
            1,
            &json!({"type": "redacted_thinking", "data": "opaque"}),
        )),
        event(&block_stop(1)),
        event(&block_start(2, &json!({"type": "text", "text": ""}))),
        event(&delta(2, &json!({"type": "text_delta", "text": "done"}))),
        event(&block_stop(2)),
        event(&message_delta("end_turn", 4)),
        event(&message_stop()),
    ];
    let (emits, outcome, _fake) = run(Reply::sse(frames));
    assert_eq!(
        emits,
        [Emit::Text("done".into()), Emit::TextFinal("done".into())]
    );
    assert_eq!(
        output(outcome).native.json,
        json!([
            {"type": "thinking", "thinking": "", "signature": "EqQ"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "done"}
        ])
    );
}

fn assistant(model: &str, native: Value, parts: Vec<NeutralPart>) -> Message {
    test_support::assistant(
        Dialect::Anthropic,
        "https://api.anthropic.com",
        model,
        native,
        parts,
    )
}

/// A conversation with a native replay, a neutral replay to another
/// model and tool results after each.
fn conversation(model: &str, native: &Value) -> Vec<Message> {
    let call = NeutralPart::ToolCall {
        call_id: "call:1".into(),
        name: "read".into(),
        args: "{\"path\": \"b\"}".into(),
        extras: None,
    };
    vec![
        user("<environment>\n</environment>"),
        user("hi"),
        assistant(model, native.clone(), Vec::new()),
        result("toolu_1", true, vec![text("A")]),
        assistant(
            "claude-opus-5-5",
            json!([]),
            vec![
                NeutralPart::Reasoning {
                    dialect: Dialect::Anthropic,
                    summary: None,
                    data: json!({}),
                },
                NeutralPart::Text {
                    text: "next".into(),
                },
                call,
            ],
        ),
        result("call:1", false, vec![text("missing")]),
        user("more"),
    ]
}

#[test]
fn the_request_carries_auth_cache_breakpoints_and_the_conversation() {
    let mut provider = provider("https://api.anthropic.com");
    provider
        .headers
        .insert("Anthropic-Version".into(), "2099-01-01".into());
    provider.headers.insert("X-Title".into(), "ctx".into());
    let model = "claude-sonnet-5-5";
    let caps = caps(&provider, model);
    assert_eq!(caps.cache, CacheMode::Anthropic);
    let fields = request_fields(Dialect::Anthropic, model, &caps, None, true).expect("fields");
    let thinking = json!({"type": "thinking", "thinking": "plan", "signature": "sig"});
    let native = json!([thinking, {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}}]);
    let messages = conversation(model, &native);
    let sent = test_support::checked(
        request,
        &RequestInput {
            provider: &provider,
            name: NAME,
            cred: None,
            model,
            session: "s1",
            system: "be brief",
            messages: Messages::new(&messages),
            tools: &tools(),
            tool_choice: crate::provider::ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: CacheTtl::OneHour,
            dir: Path::new("/nonexistent"),
        },
    );
    assert_eq!(sent.url, "https://api.anthropic.com/v1/messages");
    let headers: Vec<(&str, &str)> = sent
        .headers
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_str()))
        .collect();
    assert_eq!(
        headers,
        [
            ("content-type", "application/json"),
            ("x-api-key", "sk-test"),
            ("anthropic-beta", "thinking-binding-controls-2026-08-01"),
            ("Anthropic-Version", "2099-01-01"),
            ("X-Title", "ctx"),
        ]
    );
    let body = sent_json(&sent);
    assert_eq!(body["model"], model);
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], 32_000);
    assert_eq!(
        body["system"],
        json!([{"type": "text", "text": "be brief",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}}])
    );
    assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(
        body["tools"],
        json!([
            {"name": "read", "description": "Read a file.",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"name": "shell", "description": "Run a command.", "input_schema": {"type": "object"}}
        ])
    );
    assert!(body.get("tool_choice").is_none());
    assert!(body.get("temperature").is_none());
    // The first 32 hex digits of the SHA-256 of `call:1`.
    let wire = "call_0af6315558b41599b4a0fbfa5d31d443";
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "<environment>\n</environment>"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": native},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                          "content": [{"type": "text", "text": "A"}]}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "next"},
                {"type": "tool_use", "id": wire, "name": "read", "input": {"path": "b"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": wire,
                                          "content": [{"type": "text", "text": "missing"}],
                                          "is_error": true}]},
            {"role": "user", "content": [{"type": "text", "text": "more"}]},
        ])
    );
}

#[test]
fn neutral_call_ids_go_out_in_their_wire_form_and_native_ones_as_stored() {
    let base_url = "https://api.anthropic.com";
    let model = "claude-sonnet-5-5";
    let native = json!([{"type": "tool_use", "id": NATIVE_ID, "name": "read", "input": {}}]);
    let messages = foreign_ids(Dialect::Anthropic, base_url, model, native.clone());
    let body = sent_json(&test_support::build(
        request,
        &provider(base_url),
        model,
        "",
        &messages,
        None,
    ));
    let block = |id: &str, text: &str| json!({"type": "tool_result", "tool_use_id": id, "content": [{"type": "text", "text": text}]});
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": LONG_WIRE, "name": "read", "input": {}},
                {"type": "tool_use", "id": DOTTED_WIRE, "name": "read", "input": {}}
            ]},
            {"role": "user", "content": [block(LONG_WIRE, "A"), block(DOTTED_WIRE, "B")]},
            {"role": "assistant", "content": native},
            {"role": "user", "content": [block(NATIVE_ID, "C")]},
        ])
    );
}

#[test]
fn neutral_ids_that_differ_in_one_character_stay_distinct() {
    let messages = [
        user("hi"),
        test_support::anthropic_item(vec![
            call_part("call:1", "read", "{}"),
            call_part("call/1", "read", "{}"),
        ]),
        result("call:1", true, vec![text("A")]),
        result("call/1", true, vec![text("B")]),
    ];
    let body = sent_json(&test_support::build(
        request,
        &provider("https://api.anthropic.com"),
        "claude-sonnet-5-5",
        "",
        &messages,
        None,
    ));
    let calls: Vec<&str> = body["messages"][1]["content"]
        .as_array()
        .expect("the call blocks")
        .iter()
        .filter_map(|block| block["id"].as_str())
        .collect();
    let results: Vec<&str> = body["messages"][2]["content"]
        .as_array()
        .expect("the result blocks")
        .iter()
        .filter_map(|block| block["tool_use_id"].as_str())
        .collect();
    assert_eq!(
        calls,
        [
            "call_0af6315558b41599b4a0fbfa5d31d443",
            "call_c5fb05e4d7a4906f0d48e54e8d6dafae"
        ]
    );
    assert_eq!(results, calls);
}

#[test]
fn auth_follows_the_profile_and_no_cache_mode_sends_no_breakpoints() {
    let mut provider = provider("http://127.0.0.1:9");
    let model = "claude-sonnet-5-5";
    let caps = caps(&provider, model);
    assert_eq!(caps.cache, CacheMode::None);
    let build = |provider: &InlineProvider| {
        test_support::checked(
            request,
            &RequestInput {
                provider,
                name: NAME,
                cred: None,
                model,
                session: "s1",
                system: "",
                messages: Messages::new(&[user("hi")]),
                tools: &tools(),
                tool_choice: crate::provider::ToolChoice::Auto,
                caps: &caps,
                fields: &Map::new(),
                cache_ttl: CacheTtl::OneHour,
                dir: Path::new("/nonexistent"),
            },
        )
    };
    let names = |sent: &HttpRequest| -> Vec<String> {
        sent.headers.iter().map(|(n, _)| n.clone()).collect()
    };
    provider.auth = Some(Auth::Bearer);
    let sent = build(&provider);
    assert!(
        sent.headers
            .contains(&("authorization".into(), "Bearer sk-test".into()))
    );
    assert!(!names(&sent).contains(&"x-api-key".to_owned()));
    provider.auth = Some(Auth::Both);
    let sent = build(&provider);
    assert!(names(&sent).contains(&"x-api-key".to_owned()));
    assert!(names(&sent).contains(&"authorization".to_owned()));
    provider.api_key = None;
    let sent = build(&provider);
    assert!(
        !names(&sent)
            .iter()
            .any(|n| n == "x-api-key" || n == "authorization")
    );
    let body = sent_json(&sent);
    assert!(body.get("system").is_none());
    assert!(body.get("cache_control").is_none());
    assert!(body["tools"][1].get("cache_control").is_none());
}

#[test]
fn without_system_text_the_prefix_breakpoint_goes_on_the_last_tool() {
    let provider = provider("https://api.anthropic.com");
    let model = "claude-sonnet-5-5";
    let caps = caps(&provider, model);
    let build = |system: &str, tools: &[ToolDef]| {
        let sent = test_support::checked(
            request,
            &RequestInput {
                provider: &provider,
                name: NAME,
                cred: None,
                model,
                session: "s1",
                system,
                messages: Messages::new(&[user("hi")]),
                tools,
                tool_choice: crate::provider::ToolChoice::Auto,
                caps: &caps,
                fields: &Map::new(),
                cache_ttl: CacheTtl::FiveMinutes,
                dir: Path::new("/nonexistent"),
            },
        );
        sent_json(&sent)
    };
    let body = build("", &tools());
    assert!(body.get("system").is_none());
    assert!(body["tools"][0].get("cache_control").is_none());
    assert_eq!(
        body["tools"][1]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
    let first = build("", &tools());
    assert_eq!(body.to_string(), first.to_string());
    let body = build("be brief", &tools());
    assert!(body["tools"][1].get("cache_control").is_none());
    assert!(build("", &[]).get("tools").is_none());
}

/// The content blocks of `parts`.
fn user_content(parts: &[StoredPart], attachments: &Attachments<'_>) -> Value {
    body::to_value(&Array(|| {
        parts.iter().map(|part| ContentBlock {
            part: Part::of(part),
            attachments,
        })
    }))
}

#[test]
fn attachments_render_by_capability() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::create_dir(dir.path().join("files")).expect("files");
    std::fs::write(dir.path().join("files/2-1-image.png"), b"\x89PNG").expect("image");
    std::fs::write(dir.path().join("files/2-2-notes.txt"), "line one").expect("text");
    std::fs::write(dir.path().join("files/2-3-blob.bin"), b"\xff\xfe").expect("blob");
    let provider = provider("http://127.0.0.1:9");
    let parts = vec![
        StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/2-1-image.png".into(),
        },
        StoredPart::File {
            name: "notes.txt".into(),
            media_type: "text/plain".into(),
            file: "files/2-2-notes.txt".into(),
        },
        StoredPart::File {
            name: "blob.bin".into(),
            media_type: "application/octet-stream".into(),
            file: "files/2-3-blob.bin".into(),
        },
    ];
    let path = |name: &str| dir.path().join("files").join(name).display().to_string();
    let with = caps(&provider, "claude-sonnet-5-5");
    let messages = [Message::User(parts.clone())];
    let content = user_content(
        &parts,
        &Attachments::new(
            Messages::new(&messages),
            dir.path(),
            &with,
            Dialect::Anthropic,
        ),
    );
    assert_eq!(
        content[0],
        json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": "iVBORw=="}})
    );
    assert_eq!(
        content[1]["text"],
        format!(
            "<file name=\"notes.txt\" path=\"{}\">\nline one\n</file>",
            path("2-2-notes.txt")
        )
    );
    assert_eq!(
        content[2]["text"],
        format!(
            "[file attached: {} (application/octet-stream, 2 bytes)]",
            path("2-3-blob.bin")
        )
    );
    let without = caps(&provider, "some-local-model");
    let content = user_content(
        &parts[..1],
        &Attachments::new(
            Messages::new(&messages),
            dir.path(),
            &without,
            Dialect::Anthropic,
        ),
    );
    assert_eq!(
        content[0]["text"],
        format!(
            "[image attached: {} (image/png, 4 bytes); the current model cannot view images]",
            path("2-1-image.png")
        )
    );
}

#[test]
fn a_replay_to_the_same_model_keeps_thinking_blocks_verbatim() {
    let blocks = [
        FakeBlock::thinking(&["think"], "sig-verbatim"),
        FakeBlock::text(&["answer"]),
    ];
    let (_, outcome, fake) = run(Reply::sse(anthropic_stream(
        &blocks,
        "end_turn",
        Tokens::default(),
    )));
    let output = output(outcome);
    let replayed = test_support::assistant(
        Dialect::Anthropic,
        &fake.base_url(),
        "claude-sonnet-5-5",
        output.native.json.clone(),
        output.parts,
    );
    let messages = [user("hi"), replayed, user("again")];
    let sent = step_request(&fake.base_url(), &messages);
    let body = sent_json(&sent);
    assert_eq!(body["messages"][1]["content"], output.native.json);
    assert_eq!(
        body["messages"][1]["content"][0],
        json!({"type": "thinking", "thinking": "think", "signature": "sig-verbatim"})
    );
}

#[test]
fn a_prefix_bound_model_with_thinking_off_gets_the_beta_header_and_no_block_binding() {
    let sent = test_support::build(
        request,
        &provider("https://api.anthropic.com"),
        "claude-haiku-5-5",
        "be brief",
        &[user("hi")],
        Some(Effort::None),
    );
    assert!(sent.headers.contains(&(
        "anthropic-beta".into(),
        "thinking-binding-controls-2026-08-01".into()
    )));
    assert_eq!(sent_json(&sent)["thinking"], json!({"type": "disabled"}));
}
