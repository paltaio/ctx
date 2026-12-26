//! The Responses codec against the fake provider: each request goes out
//! on an attempt thread and its events are read the way the worker's main
//! thread reads them.

use std::path::Path;

use serde_json::{Value, json};

use super::*;
use crate::config::CacheTtl;
use crate::protocol::{Capabilities, Effort, InlineProvider, RetryReason, Usage};
use crate::provider::fake::{FakeProvider, Frame, Reply};
use crate::provider::test_support::{
    DOTTED_WIRE, LONG_WIRE, NAME, NATIVE_ID, anthropic_item, assistant, call_part, caps, failed,
    foreign_ids, output, result, sent_json, text, user,
};
use crate::provider::{FailureKind, Message, ToolResultMessage, request_fields, test_support};

fn provider(base_url: &str) -> InlineProvider {
    test_support::provider(Dialect::Responses, base_url)
}

fn build(
    provider: &InlineProvider,
    model: &str,
    system: &str,
    messages: &[Message],
    effort: Option<Effort>,
) -> HttpRequest {
    test_support::build(request, provider, model, system, messages, effort)
}

fn run(reply: Reply) -> (Vec<Emit>, Outcome, FakeProvider) {
    test_support::step(Dialect::Responses, request, reply)
}

fn stream(frames: Vec<Frame>) -> (Vec<Emit>, Outcome) {
    test_support::stream(Dialect::Responses, request, frames)
}

fn event(data: &Value) -> Frame {
    Frame::event(data["type"].as_str().unwrap_or_default(), data)
}

fn added(index: u64, item: &Value) -> Frame {
    event(&json!({"type": "response.output_item.added", "output_index": index, "item": item}))
}

fn done(index: u64, item: &Value) -> Frame {
    event(&json!({"type": "response.output_item.done", "output_index": index, "item": item}))
}

fn text_delta(index: u64, delta: &str) -> Frame {
    event(
        &json!({"type": "response.output_text.delta", "item_id": "msg_1",
                  "output_index": index, "content_index": 0, "delta": delta}),
    )
}

fn summary_delta(index: u64, summary_index: u64, delta: &str) -> Frame {
    event(
        &json!({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1",
                  "output_index": index, "summary_index": summary_index, "delta": delta}),
    )
}

fn reasoning_delta(index: u64, delta: &str) -> Frame {
    event(
        &json!({"type": "response.reasoning_text.delta", "item_id": "rs_1",
                  "output_index": index, "content_index": 0, "delta": delta}),
    )
}

fn arguments_delta(index: u64, delta: &str) -> Frame {
    event(
        &json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1",
                  "output_index": index, "delta": delta}),
    )
}

fn usage(input: u64, output: u64) -> Value {
    json!({"input_tokens": input, "input_tokens_details": {"cached_tokens": 0},
           "output_tokens": output, "output_tokens_details": {"reasoning_tokens": 0},
           "total_tokens": input + output})
}

fn completed(usage: &Value) -> Frame {
    event(&json!({"type": "response.completed",
                  "response": {"id": "resp_1", "status": "completed", "usage": usage}}))
}

fn incomplete(reason: Option<&str>) -> Frame {
    let details = reason.map_or(Value::Null, |reason| json!({"reason": reason}));
    event(&json!({"type": "response.incomplete",
                  "response": {"id": "resp_1", "status": "incomplete",
                               "incomplete_details": details, "usage": usage(5, 1)}}))
}

fn failed_event(response: &Value) -> Frame {
    event(&json!({"type": "response.failed", "response": response}))
}

fn message(id: &str, phase: &str, text: &str) -> Value {
    json!({"id": id, "type": "message", "status": "completed", "role": "assistant",
           "phase": phase, "content": [{"type": "output_text", "text": text, "annotations": []}]})
}

fn reasoning(id: &str, summary: &[&str], encrypted: Option<&str>) -> Value {
    let summary: Vec<Value> = summary
        .iter()
        .map(|text| json!({"type": "summary_text", "text": text}))
        .collect();
    let mut item = json!({"id": id, "type": "reasoning", "summary": summary});
    if let Some(encrypted) = encrypted {
        item["encrypted_content"] = encrypted.into();
    }
    item
}

fn call(id: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    json!({"id": id, "type": "function_call", "status": "completed", "call_id": call_id,
           "name": name, "arguments": arguments})
}

/// A message at output index 0 that streams `text` and is done.
fn reply_text(text: &str) -> Vec<Frame> {
    vec![
        added(
            0,
            &json!({"id": "msg_1", "type": "message", "status": "in_progress",
                    "role": "assistant", "content": []}),
        ),
        text_delta(0, text),
        done(0, &message("msg_1", "final_answer", text)),
    ]
}

#[test]
fn a_text_reply_streams_its_deltas_and_ends_with_the_done_item() {
    let frames = vec![
        event(&json!({"type": "response.created",
                      "response": {"id": "resp_1", "status": "in_progress", "output": []}})),
        event(&json!({"type": "response.in_progress",
                      "response": {"id": "resp_1", "status": "in_progress"}})),
        added(
            0,
            &json!({"id": "msg_1", "type": "message", "status": "in_progress",
                    "role": "assistant", "content": []}),
        ),
        event(
            &json!({"type": "response.content_part.added", "item_id": "msg_1",
                      "output_index": 0, "content_index": 0,
                      "part": {"type": "output_text", "text": "", "annotations": []}}),
        ),
        text_delta(0, "Hel"),
        text_delta(0, "lo"),
        event(
            &json!({"type": "response.output_text.done", "item_id": "msg_1",
                      "output_index": 0, "content_index": 0, "text": "Hello"}),
        ),
        done(0, &message("msg_1", "final_answer", "Hello")),
        completed(
            &json!({"input_tokens": 120, "input_tokens_details": {"cached_tokens": 100},
                          "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 2},
                          "total_tokens": 127}),
        ),
    ];
    let (emits, outcome, fake) = run(Reply::sse(frames));
    assert_eq!(
        emits,
        [
            Emit::Text("Hel".into()),
            Emit::Text("lo".into()),
            Emit::TextFinal("Hello".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert_eq!(
        output.parts,
        [NeutralPart::Text {
            text: "Hello".into()
        }]
    );
    assert_eq!(
        output.native,
        Native {
            dialect: Dialect::Responses,
            json: json!([message("msg_1", "final_answer", "Hello")]),
        }
    );
    assert_eq!(
        output.usage,
        Some(Usage {
            input_tokens: 120,
            output_tokens: 7,
            cache_read_tokens: 100,
            cache_write_tokens: 0,
            reasoning_tokens: Some(2),
        })
    );
    let sent = &fake.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/responses")
    );
}

#[test]
fn text_in_an_opening_item_is_shown_before_its_deltas() {
    let (emits, outcome) = stream(vec![
        added(
            0,
            &json!({"id": "msg_1", "type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hel"}]}),
        ),
        text_delta(0, "lo"),
        done(0, &message("msg_1", "final_answer", "Hello")),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Text("Hel".into()),
            Emit::Text("lo".into()),
            Emit::TextFinal("Hello".into()),
        ]
    );
    assert_eq!(output(outcome).stop, StepStop::End);
}

#[test]
fn summary_parts_are_joined_by_a_blank_line_that_is_also_a_delta() {
    let item = reasoning("rs_1", &["First part", "Second"], Some("enc-1"));
    let (emits, outcome) = stream(vec![
        added(0, &reasoning("rs_1", &[], None)),
        event(
            &json!({"type": "response.reasoning_summary_part.added", "item_id": "rs_1",
                      "output_index": 0, "summary_index": 0,
                      "part": {"type": "summary_text", "text": ""}}),
        ),
        summary_delta(0, 0, "First"),
        summary_delta(0, 0, " part"),
        summary_delta(0, 1, ""),
        summary_delta(0, 1, "Second"),
        done(0, &item),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("First".into()),
            Emit::Reasoning(" part".into()),
            Emit::Reasoning("\n\n".into()),
            Emit::Reasoning("Second".into()),
            Emit::ReasoningFinal("First part\n\nSecond".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(
        output.parts,
        [NeutralPart::Reasoning {
            summary: Some("First part\n\nSecond".into()),
        }]
    );
    assert_eq!(output.native.json, json!([item]));
    assert!(output.is_empty());
}

#[test]
fn an_empty_summary_entry_adds_no_separator() {
    let item = reasoning("rs_1", &["a", "", "b"], Some("enc-1"));
    let (emits, outcome) = stream(vec![
        summary_delta(0, 0, "a"),
        summary_delta(0, 1, ""),
        summary_delta(0, 2, "b"),
        done(0, &item),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("a".into()),
            Emit::Reasoning("\n\n".into()),
            Emit::Reasoning("b".into()),
            Emit::ReasoningFinal("a\n\nb".into()),
        ]
    );
    let NeutralPart::Reasoning { summary, .. } = &output(outcome).parts[0] else {
        unreachable!("a reasoning part");
    };
    assert_eq!(summary.as_deref(), Some("a\n\nb"));

    let (emits, _) = stream(vec![
        added(0, &item),
        done(0, &item),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("a".into()),
            Emit::Reasoning("\n\n".into()),
            Emit::Reasoning("b".into()),
            Emit::ReasoningFinal("a\n\nb".into()),
        ]
    );
}

#[test]
fn reasoning_text_without_a_summary_is_shown_from_its_first_source() {
    let item = json!({"id": "rs_1", "type": "reasoning", "summary": [],
                      "content": [{"type": "reasoning_text", "text": "think more"}],
                      "encrypted_content": "enc"});
    let (emits, outcome) = stream(vec![
        reasoning_delta(0, "think"),
        summary_delta(0, 0, "a summary"),
        reasoning_delta(0, " more"),
        done(0, &item),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("think".into()),
            Emit::Reasoning(" more".into()),
            Emit::ReasoningFinal("think more".into()),
        ]
    );
    let NeutralPart::Reasoning { summary, .. } = &output(outcome).parts[0] else {
        unreachable!("a reasoning part");
    };
    assert_eq!(summary.as_deref(), Some("think more"));

    let (emits, _) = stream(vec![done(0, &item), completed(&usage(1, 1))]);
    assert_eq!(emits, [Emit::ReasoningFinal("think more".into())]);
}

#[test]
fn items_are_stored_as_received_in_output_order() {
    let items = [
        reasoning("rs_a", &["plan"], Some("enc-a")),
        message("msg_b", "commentary", "Reading both."),
        call("fc_c", "call_c", "read", r#"{"path":"a"}"#),
        call("fc_d", "call_d", "shell", r#"{"command":"ls"}"#),
        json!({"id": "ws_e", "type": "web_search_call", "status": "completed"}),
    ];
    let (emits, outcome) = stream(vec![
        added(0, &reasoning("rs_a", &[], None)),
        summary_delta(0, 0, "plan"),
        done(0, &items[0]),
        added(
            1,
            &json!({"id": "msg_b", "type": "message", "role": "assistant", "content": []}),
        ),
        text_delta(1, "Reading both."),
        added(2, &call("fc_c", "call_c", "read", "")),
        added(3, &call("fc_d", "call_d", "shell", "")),
        done(3, &items[3]),
        done(2, &items[2]),
        done(1, &items[1]),
        done(4, &items[4]),
        completed(&usage(3, 2)),
    ]);
    assert_eq!(
        emits,
        [
            Emit::Reasoning("plan".into()),
            Emit::ReasoningFinal("plan".into()),
            Emit::Text("Reading both.".into()),
            Emit::TextFinal("Reading both.".into()),
        ]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::ToolUse);
    assert_eq!(output.native.json, json!(items));
    assert_eq!(
        output.parts,
        [
            NeutralPart::Reasoning {
                summary: Some("plan".into()),
            },
            NeutralPart::Text {
                text: "Reading both.".into()
            },
            call_part("call_c", "read", r#"{"path":"a"}"#),
            call_part("call_d", "shell", r#"{"command":"ls"}"#),
        ]
    );
}

#[test]
fn arguments_come_from_the_done_item_else_from_the_deltas() {
    let from_deltas = json!({"id": "fc_2", "type": "function_call", "status": "completed",
                             "call_id": "call_2", "name": "read"});
    let (_, outcome) = stream(vec![
        added(0, &call("fc_1", "call_1", "read", "")),
        done(0, &call("fc_1", "call_1", "read", r#"{"path":"x"}"#)),
        arguments_delta(1, r#"{"path":"#),
        arguments_delta(1, r#""y"}"#),
        done(1, &from_deltas),
        completed(&usage(1, 1)),
    ]);
    let output = output(outcome);
    assert_eq!(
        output.parts,
        [
            call_part("call_1", "read", r#"{"path":"x"}"#),
            call_part("call_2", "read", r#"{"path":"y"}"#),
        ]
    );
    assert_eq!(output.native.json[1]["arguments"], r#"{"path":"y"}"#);
}

#[test]
fn a_call_without_a_call_id_gets_one_from_its_position() {
    let no_id = json!({"id": "fc_1", "type": "function_call", "status": "completed",
                       "name": "read", "arguments": "{}"});
    let (_, outcome) = stream(vec![
        done(0, &message("msg_0", "commentary", "Three reads.")),
        done(1, &no_id),
        done(2, &call("fc_2", "real", "read", "{}")),
        done(3, &call("fc_3", "", "read", "{}")),
        completed(&usage(1, 1)),
    ]);
    let output = output(outcome);
    let ids: Vec<&Value> = output.native.json.as_array().expect("items")[1..]
        .iter()
        .map(|item| &item["call_id"])
        .collect();
    assert_eq!(ids, ["call_3_2_1", "real", "call_3_2_3"]);
    assert_eq!(
        output.parts[1..],
        [
            call_part("call_3_2_1", "read", "{}"),
            call_part("real", "read", "{}"),
            call_part("call_3_2_3", "read", "{}"),
        ]
    );
}

#[test]
fn a_refusal_wins_over_every_status() {
    let refused = json!({"id": "msg_1", "type": "message", "status": "completed",
        "role": "assistant", "content": [{"type": "refusal", "refusal": "I can't help."}]});
    let (emits, outcome) = stream(vec![
        added(
            0,
            &json!({"id": "msg_1", "type": "message", "role": "assistant", "content": []}),
        ),
        event(
            &json!({"type": "response.refusal.delta", "item_id": "msg_1",
                      "output_index": 0, "content_index": 0, "delta": "I can't"}),
        ),
        done(0, &refused),
        completed(&usage(1, 1)),
    ]);
    assert!(emits.is_empty(), "{emits:?}");
    assert_eq!(
        output(outcome).stop,
        StepStop::Refusal {
            message: "the model refused the request: I can't help.".into()
        }
    );

    let (_, outcome) = stream(vec![
        event(&json!({"type": "response.refusal.delta", "output_index": 0, "delta": "No"})),
        event(&json!({"type": "response.refusal.delta", "output_index": 0, "delta": " way"})),
        incomplete(Some("max_output_tokens")),
    ]);
    assert_eq!(
        output(outcome).stop,
        StepStop::Refusal {
            message: "the model refused the request: No way".into()
        }
    );

    let long = "é".repeat(2000);
    let (_, outcome) = stream(vec![
        event(&json!({"type": "response.refusal.delta", "output_index": 0, "delta": long})),
        completed(&usage(1, 1)),
    ]);
    let StepStop::Refusal { message } = output(outcome).stop else {
        unreachable!("a refusal");
    };
    assert_eq!(message.len(), 2047);
}

#[test]
fn incomplete_with_max_output_tokens_cuts_the_last_call() {
    let mut cut = call("fc_b", "call_b", "shell", r#"{"command": "ec"#);
    cut["status"] = "incomplete".into();
    let first = call("fc_a", "call_a", "read", r#"{"path""#);
    let (_, outcome) = stream(vec![
        done(0, &message("msg_1", "commentary", "working")),
        done(1, &first),
        done(2, &cut),
        incomplete(Some("max_output_tokens")),
    ]);
    let output_cut = output(outcome);
    assert_eq!(output_cut.stop, StepStop::Length { cut_call: true });
    assert_eq!(
        output_cut.parts,
        [
            NeutralPart::Text {
                text: "working".into()
            },
            call_part("call_a", "read", r#"{"path""#),
        ]
    );
    assert_eq!(
        output_cut.native.json,
        json!([message("msg_1", "commentary", "working"), first])
    );

    let unparsed = json!({"id": "fc_a", "type": "function_call", "call_id": "call_a",
                          "name": "read", "arguments": r#"{"path": "x"#});
    let (_, outcome) = stream(vec![
        done(0, &unparsed),
        incomplete(Some("max_output_tokens")),
    ]);
    let output_unparsed = output(outcome);
    assert_eq!(output_unparsed.stop, StepStop::Length { cut_call: true });
    assert!(output_unparsed.parts.is_empty());

    let whole = call("fc_a", "call_a", "read", r#"{"path": "x"}"#);
    let (_, outcome) = stream(vec![done(0, &whole), incomplete(Some("max_output_tokens"))]);
    let output_whole = output(outcome);
    assert_eq!(output_whole.stop, StepStop::Length { cut_call: false });
    assert_eq!(
        output_whole.parts,
        [call_part("call_a", "read", r#"{"path": "x"}"#)]
    );
}

#[test]
fn a_call_without_its_done_item_is_cut_at_the_output_limit() {
    let opened = json!({"id": "fc_1", "type": "function_call", "status": "in_progress",
                        "call_id": "call_1", "name": "shell", "arguments": ""});
    for opening in [
        vec![added(1, &opened), arguments_delta(1, r#"{"command": "l"#)],
        vec![arguments_delta(1, r#"{"command": "l"#)],
    ] {
        let mut frames = vec![done(0, &message("msg_0", "commentary", "listing"))];
        frames.extend(opening);
        frames.push(incomplete(Some("max_output_tokens")));
        let (_, outcome) = stream(frames);
        let output = output(outcome);
        assert_eq!(output.stop, StepStop::Length { cut_call: true });
        assert_eq!(
            output.parts,
            [NeutralPart::Text {
                text: "listing".into()
            }]
        );
        assert_eq!(
            output.native.json,
            json!([message("msg_0", "commentary", "listing")])
        );
    }
}

#[test]
fn the_reasoning_item_before_a_cut_call_is_removed_with_it() {
    let first = call("fc_1", "call_1", "read", r#"{"path":"a"}"#);
    let mut cut = call("fc_3", "call_3", "read", r#"{"pa"#);
    cut["status"] = "incomplete".into();
    for last in [vec![done(3, &cut)], vec![arguments_delta(3, r#"{"pa"#)]] {
        let mut frames = vec![
            done(0, &reasoning("rs_0", &["one"], Some("enc-0"))),
            done(1, &first),
            done(2, &reasoning("rs_2", &["two"], Some("enc-2"))),
        ];
        frames.extend(last);
        frames.push(incomplete(Some("max_output_tokens")));
        let (_, outcome) = stream(frames);
        let output = output(outcome);
        assert_eq!(output.stop, StepStop::Length { cut_call: true });
        assert_eq!(
            output.native.json,
            json!([reasoning("rs_0", &["one"], Some("enc-0")), first])
        );
        assert_eq!(
            output.parts,
            [
                NeutralPart::Reasoning {
                    summary: Some("one".into()),
                },
                call_part("call_1", "read", r#"{"path":"a"}"#),
            ]
        );
    }
}

#[test]
fn other_incomplete_reasons_are_a_refusal_or_an_error() {
    for (reason, stop) in [
        (
            Some("content_filter"),
            StepStop::Refusal {
                message: "the provider's content filter stopped the output".into(),
            },
        ),
        (
            Some("max_messages"),
            StepStop::Error {
                message: "the response ended incomplete: max_messages".into(),
            },
        ),
        (
            None,
            StepStop::Error {
                message: "the response ended incomplete".into(),
            },
        ),
    ] {
        let mut frames = reply_text("hi");
        frames.push(incomplete(reason));
        let (emits, outcome) = stream(frames);
        assert_eq!(
            emits,
            [Emit::Text("hi".into()), Emit::TextFinal("hi".into())],
            "{reason:?}"
        );
        let output = output(outcome);
        assert_eq!(output.stop, stop, "{reason:?}");
        assert_eq!(output.usage.map(|u| u.input_tokens), Some(5), "{reason:?}");
    }

    let (_, outcome) = stream(vec![event(&json!({"type": "response.incomplete",
        "response": {"status": "incomplete", "incomplete_details": {"reason": 7}}}))]);
    assert_eq!(
        output(outcome).stop,
        StepStop::Error {
            message: "the response ended incomplete".into()
        }
    );
}

#[test]
fn a_failed_response_is_classified_by_its_error() {
    let response = json!({"id": "resp_1", "status": "failed",
        "error": {"code": "server_error", "message": "The server had an error"}});
    let (emits, outcome) = stream(vec![
        added(0, &json!({"id": "msg_1", "type": "message", "content": []})),
        text_delta(0, "partial"),
        failed_event(&response),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(emits, [Emit::Text("partial".into())]);
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Server));
    assert_eq!(
        (failure.message.as_str(), failure.status),
        ("The server had an error", None)
    );
}

#[test]
fn an_error_event_with_a_top_level_code_is_classified_by_it() {
    let (_, outcome) = stream(vec![event(
        &json!({"type": "error", "code": "rate_limit_exceeded", "message": "slow down",
                "param": null, "sequence_number": 1}),
    )]);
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

    let (_, outcome) = stream(vec![event(&json!({"type": "error",
        "error": {"type": "invalid_request_error", "code": "insufficient_quota",
                  "message": "quota"}}))]);
    assert_eq!(failed(outcome).kind, FailureKind::Billing);

    let (_, outcome) = stream(vec![event(&json!({"type": "response.error",
        "error": {"code": "bio_policy", "message": "blocked"}}))]);
    let failure = failed(outcome);
    assert_eq!(
        (failure.kind, failure.message.as_str()),
        (FailureKind::Refusal, "blocked")
    );
}

#[test]
fn done_markers_are_ignored_and_nothing_after_the_terminal_event_is_read() {
    let mut frames = vec![Frame::done()];
    frames.extend(reply_text("hi"));
    frames.push(Frame::done());
    frames.push(completed(&usage(1, 1)));
    frames.push(Frame::done());
    frames.push(text_delta(0, "late"));
    frames.push(Frame::raw("data: not json\n\n"));
    let (emits, outcome) = stream(frames);
    assert_eq!(
        emits,
        [Emit::Text("hi".into()), Emit::TextFinal("hi".into())]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert_eq!(
        output.native.json,
        json!([message("msg_1", "final_answer", "hi")])
    );
}

#[test]
fn a_body_that_ends_before_the_terminal_event_fails_as_network() {
    let (emits, outcome) = stream(reply_text("hi"));
    assert_eq!(emits.last(), Some(&Emit::TextFinal("hi".into())));
    let failure = failed(outcome);
    assert_eq!(failure.kind, FailureKind::Retryable(RetryReason::Network));
    assert_eq!(
        failure.message,
        "the stream ended before the response was complete"
    );

    let mut frames = reply_text("hi");
    frames.push(completed(&usage(1, 1)));
    let (_, outcome, _fake) = run(Reply::sse(frames).cut_after(300));
    assert_eq!(
        failed(outcome).kind,
        FailureKind::Retryable(RetryReason::Network)
    );

    let (_, outcome) = stream(vec![Frame::raw("data: {\"type\"\n\n")]);
    assert_eq!(
        failed(outcome).message,
        "the stream sent an event that is not JSON"
    );
}

#[test]
fn an_item_without_its_done_event_is_not_stored() {
    let (emits, outcome) = stream(vec![
        added(0, &json!({"id": "msg_0", "type": "message", "content": []})),
        text_delta(0, "lost"),
        added(1, &call("fc_1", "call_1", "read", "")),
        done(2, &message("msg_2", "final_answer", "kept")),
        completed(&usage(1, 1)),
    ]);
    assert_eq!(
        emits,
        [Emit::Text("lost".into()), Emit::TextFinal("kept".into())]
    );
    let output = output(outcome);
    assert_eq!(output.stop, StepStop::End);
    assert_eq!(
        output.native.json,
        json!([message("msg_2", "final_answer", "kept")])
    );
}

#[test]
fn usage_that_is_null_or_absent_is_left_to_the_estimate() {
    let mut frames = reply_text("hi");
    frames.push(completed(&Value::Null));
    let (_, outcome) = stream(frames);
    assert_eq!(output(outcome).usage, None);

    let mut frames = reply_text("hi");
    frames.push(event(&json!({"type": "response.completed",
                              "response": {"id": "resp_1", "status": "completed"}})));
    let (_, outcome) = stream(frames);
    assert_eq!(output(outcome).usage, None);
}

fn responses_item(base_url: &str, output: StepOutput) -> Message {
    assistant(
        Dialect::Responses,
        base_url,
        "fake-model",
        output.native.json,
        output.parts,
    )
}

#[test]
fn the_next_request_replays_the_stored_items_verbatim() {
    let items = [
        reasoning("rs_1", &["plan"], Some("enc-opaque")),
        message("msg_1", "commentary", "Reading."),
        call("fc_1", "call_1", "read", r#"{"path":"a"}"#),
    ];
    let mut frames: Vec<Frame> = (0..)
        .zip(&items)
        .map(|(index, item)| done(index, item))
        .collect();
    frames.push(completed(&usage(1, 1)));
    let (_, outcome, fake) = run(Reply::sse(frames));
    let first = output(outcome);
    assert_eq!(first.native.json, json!(items));

    let without_content = StepOutput {
        parts: vec![call_part("call_2", "read", "{}")],
        native: Native {
            dialect: Dialect::Responses,
            json: json!([
                reasoning("rs_2", &["gone"], None),
                reasoning("rs_3", &[], Some("")),
                {"id": "rs_4", "type": "reasoning", "summary": [], "encrypted_content": null},
                call("fc_2", "call_2", "read", "{}")
            ]),
        },
        stop: StepStop::ToolUse,
        usage: None,
    };
    let base_url = fake.base_url();
    let messages = [
        user("hi"),
        responses_item(&base_url, first),
        result("call_1", true, vec![text("A")]),
        responses_item(&base_url, without_content),
        result("call_2", false, vec![text("missing")]),
    ];
    let body = sent_json(&build(
        &provider(&base_url),
        "fake-model",
        "",
        &messages,
        None,
    ));
    assert_eq!(
        body["input"],
        json!([
            {"type": "message", "role": "user", "content": "hi"},
            items[0], items[1], items[2],
            {"type": "function_call_output", "call_id": "call_1", "output": "A"},
            call("fc_2", "call_2", "read", "{}"),
            {"type": "function_call_output", "call_id": "call_2", "output": "Error: missing"},
        ])
    );
}

#[test]
fn neutral_call_ids_go_out_in_their_wire_form_and_native_ones_as_stored() {
    let base_url = "https://api.openai.com/v1";
    let model = "gpt-6-luna";
    let native = call("fc_1", NATIVE_ID, "read", "{}");
    let messages = foreign_ids(Dialect::Responses, base_url, model, json!([native]));
    let body = sent_json(&build(&provider(base_url), model, "", &messages, None));
    let neutral = |id: &str| json!({"type": "function_call", "call_id": id, "name": "read", "arguments": "{}"});
    let call_output = |id: &str, text: &str| json!({"type": "function_call_output", "call_id": id, "output": text});
    assert_eq!(
        body["input"],
        json!([
            {"type": "message", "role": "user", "content": "hi"},
            neutral(LONG_WIRE),
            neutral(DOTTED_WIRE),
            call_output(LONG_WIRE, "A"),
            call_output(DOTTED_WIRE, "B"),
            native,
            call_output(NATIVE_ID, "C"),
        ])
    );
}

#[test]
fn the_request_sends_its_keys_in_order_with_the_conversation() {
    let mut provider = provider("https://api.openai.com/v1/");
    provider.headers.insert("X-Title".into(), "ctx".into());
    let messages = vec![
        user("hi"),
        anthropic_item(vec![
            NeutralPart::Reasoning {
                summary: Some("plan".into()),
            },
            NeutralPart::Text {
                text: "reading".into(),
            },
            call_part("toolu_9", "read", r#"{"path": "b"}"#),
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
        Some(Effort::Low),
    );
    assert_eq!(sent.url, "https://api.openai.com/v1/responses");
    let headers: Vec<(&str, &str)> = sent
        .headers
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_str()))
        .collect();
    assert_eq!(
        headers,
        [
            ("content-type", "application/json"),
            ("authorization", "Bearer sk-test"),
            ("X-Title", "ctx"),
        ]
    );
    let expected = [
        r#"{"model":"gpt-6-luna","input":["#,
        r#"{"content":"be brief","role":"developer","type":"message"},"#,
        r#"{"content":"hi","role":"user","type":"message"},"#,
        r#"{"content":"reading","role":"assistant"},"#,
        r#"{"arguments":"{\"path\": \"b\"}","call_id":"toolu_9","name":"read","type":"function_call"},"#,
        r#"{"call_id":"toolu_9","output":"A\nB","type":"function_call_output"},"#,
        r#"{"call_id":"toolu_10","output":[{"text":"[image attached: /nonexistent/files/shot.png (image/png); the file cannot be read]","type":"input_text"},{"text":"Error: missing","type":"input_text"}],"type":"function_call_output"},"#,
        r#"{"content":[{"text":"one","type":"input_text"},{"text":"two","type":"input_text"}],"role":"user","type":"message"}"#,
        r#"],"tools":["#,
        r#"{"description":"Read a file.","name":"read","parameters":{"properties":{"path":{"type":"string"}},"type":"object"},"strict":false,"type":"function"},"#,
        r#"{"description":"Run a command.","name":"shell","parameters":{"type":"object"},"strict":false,"type":"function"}"#,
        r#"],"tool_choice":"auto","store":false,"stream":true,"include":["reasoning.encrypted_content"],"#,
        r#""reasoning":{"effort":"low","summary":"auto"},"max_output_tokens":32000,"prompt_cache_key":"s1"}"#,
    ]
    .concat();
    assert_eq!(String::from_utf8(sent.body).expect("UTF-8"), expected);
}

#[test]
fn a_keyless_binding_without_tools_or_effort_sends_only_what_its_rules_send() {
    let mut provider = provider("http://localhost:8080/v1");
    provider.api_key = None;
    let caps = caps(&provider, "qwen");
    let fields = request_fields(Dialect::Responses, "qwen", &caps, None, true).expect("fields");
    let sent = test_support::checked(
        request,
        &RequestInput {
            provider: &provider,
            name: NAME,
            cred: None,
            model: "qwen",
            session: "s1",
            system: "",
            messages: Messages::new(&[user("hi")]),
            tools: &[],
            tool_choice: crate::provider::ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: CacheTtl::FiveMinutes,
            dir: Path::new("/nonexistent"),
        },
    );
    assert_eq!(
        sent.headers,
        [("content-type".to_owned(), "application/json".to_owned())]
    );
    assert_eq!(
        String::from_utf8(sent.body).expect("UTF-8"),
        concat!(
            r#"{"model":"qwen","input":[{"content":"hi","role":"user","type":"message"}],"#,
            r#""store":false,"stream":true,"include":["reasoning.encrypted_content"],"#,
            r#""max_output_tokens":8192}"#
        )
    );
}

#[test]
fn the_default_reasoning_asks_for_a_summary() {
    let body = sent_json(&build(
        &provider("https://api.openai.com/v1"),
        "gpt-6-luna",
        "",
        &[user("hi")],
        None,
    ));
    assert_eq!(body["reasoning"], json!({"summary": "auto"}));
    assert!(body.get("instructions").is_none());
    assert_eq!(body["input"].as_array().expect("input").len(), 1);
}

#[test]
fn system_text_is_a_developer_message_on_openai_and_instructions_elsewhere() {
    let openai = sent_json(&build(
        &provider("https://API.OPENAI.COM/v1"),
        "gpt-6-luna",
        "be brief",
        &[user("hi")],
        None,
    ));
    assert!(openai.get("instructions").is_none());
    assert_eq!(
        openai["input"][0],
        json!({"content": "be brief", "role": "developer", "type": "message"})
    );
    assert_eq!(openai["input"][1]["role"], "user");

    let other = sent_json(&build(
        &provider("https://openrouter.ai/api/v1"),
        "gpt-6-luna",
        "be brief",
        &[user("hi")],
        None,
    ));
    assert_eq!(other["instructions"], "be brief");
    assert_eq!(other["input"].as_array().expect("input").len(), 1);
    assert_eq!(other["input"][0]["role"], "user");
}

#[test]
fn a_model_without_efforts_gets_neither_reasoning_nor_include() {
    let mut openai = provider("https://api.openai.com/v1");
    openai.models.insert(
        "gpt-4.1*".into(),
        Capabilities {
            efforts: Some(vec![]),
            ..Capabilities::default()
        },
    );
    let body = sent_json(&build(&openai, "gpt-4.1", "", &[user("hi")], None));
    assert!(body.get("reasoning").is_none(), "{body}");
    assert!(body.get("include").is_none(), "{body}");
    let caps = caps(&openai, "gpt-4.1");
    let refused = request_fields(
        Dialect::Responses,
        "gpt-4.1",
        &caps,
        Some(Effort::Low),
        true,
    );
    assert!(refused.is_err(), "{refused:?}");

    let reasoning_rows = [
        (
            openai,
            "gpt-6-luna",
            json!({"effort": "low", "summary": "auto"}),
        ),
        (
            provider("https://api.x.ai/v1"),
            "grok",
            json!({"effort": "low"}),
        ),
    ];
    for (provider, model, reasoning) in reasoning_rows {
        let body = sent_json(&build(
            &provider,
            model,
            "",
            &[user("hi")],
            Some(Effort::Low),
        ));
        assert_eq!(body["reasoning"], reasoning, "{model}");
        assert_eq!(body["include"], json!([INCLUDE]), "{model}");
    }
}

#[test]
fn attachments_go_out_as_input_parts_by_capability() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::create_dir(dir.path().join("files")).expect("files");
    std::fs::write(dir.path().join("files/2-1-image.png"), b"\x89PNG").expect("image");
    std::fs::write(dir.path().join("files/2-2-doc.pdf"), b"%PDF-\xff").expect("pdf");
    let provider = provider("https://api.openai.com/v1");
    let parts = vec![
        StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/2-1-image.png".into(),
        },
        StoredPart::File {
            name: "doc.pdf".into(),
            media_type: "application/pdf".into(),
            file: "files/2-2-doc.pdf".into(),
        },
    ];
    let result = ToolResultMessage {
        call_id: "c1".into(),
        name: "read".into(),
        ok: true,
        content: vec![text("see"), parts[0].clone()],
    };
    let messages = [
        Message::User(parts.clone()),
        Message::ToolResult(result.clone()),
    ];
    let with = caps(&provider, "gpt-6-luna");
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &with,
        Dialect::Responses,
    );
    let user_content = |parts: &[StoredPart], attachments: &Attachments<'_>| {
        body::to_value(&UserContent { parts, attachments })
    };
    assert_eq!(
        user_content(&parts, &attachments),
        json!([
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw=="},
            {"type": "input_file", "filename": "doc.pdf",
             "file_data": "data:application/pdf;base64,JVBERi3/"}
        ])
    );
    let path = |name: &str| dir.path().join("files").join(name).display().to_string();
    let without = caps(&provider, "some-local-model");
    assert_eq!(
        user_content(
            &parts,
            &Attachments::new(
                Messages::new(&messages),
                dir.path(),
                &without,
                Dialect::Responses
            )
        ),
        json!([
            {"type": "input_text", "text": format!(
                "[image attached: {} (image/png, 4 bytes); the current model cannot view images]",
                path("2-1-image.png"))},
            {"type": "input_text", "text": format!(
                "[file attached: {} (application/pdf, 6 bytes)]", path("2-2-doc.pdf"))}
        ])
    );
    let output = body::to_value(&Output {
        ok: result.ok,
        content: &result.content,
        attachments: &attachments,
    });
    assert_eq!(
        output,
        json!([
            {"type": "input_text", "text": "see"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw=="}
        ])
    );
}
