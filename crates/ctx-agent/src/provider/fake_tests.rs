//! Tests for the fake provider, driven through ureq.

use std::io::Read;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::fake::{
    Block, FakeProvider, Frame, Reply, Tokens, anthropic_error, anthropic_stream, chat_stream,
    openai_error, responses_stream,
};
use super::normalize_usage;
use crate::protocol::{Dialect, Usage};

const WAIT: Duration = Duration::from_secs(10);

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .build()
        .into()
}

fn post(fake: &FakeProvider, path: &str, body: &Value) -> ureq::http::Response<ureq::Body> {
    agent()
        .post(format!("{}{path}", fake.base_url()))
        .header("content-type", "application/json")
        .header("x-api-key", "sk-fake")
        .send(body.to_string())
        .expect("the fake answers")
}

/// The data payloads of an SSE body, `[DONE]` as a string.
fn data(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|event| {
            event
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .map(|data| serde_json::from_str(data).unwrap_or_else(|_| json!(data)))
        })
        .collect()
}

fn read_body(response: ureq::http::Response<ureq::Body>) -> String {
    response
        .into_body()
        .read_to_string()
        .expect("the body ends")
}

#[test]
fn an_anthropic_stream_is_served_and_the_request_captured() {
    let blocks = [
        Block::thinking(&["let me ", "look"], "sig-1"),
        Block::text(&["Hel", "lo"]),
        Block::call("toolu_1", "read", &[r#"{"path":"#, r#""a"}"#]),
    ];
    let tokens = Tokens {
        input: 10,
        output: 42,
        cache_read: 1000,
        cache_write: 200,
        reasoning: 0,
    };
    let fake = FakeProvider::start([Reply::sse(anthropic_stream(&blocks, "tool_use", tokens))]);
    let request = json!({"model": "claude-sonnet-5-5", "stream": true});
    let response = post(&fake, "/v1/messages", &request);
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    let events = data(&read_body(response));
    let types: Vec<&str> = events
        .iter()
        .map(|e| e["type"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(types.first(), Some(&"message_start"));
    assert_eq!(types.last(), Some(&"message_stop"));
    let joined = |kind: &str, field: &str| -> String {
        events
            .iter()
            .filter(|e| e["delta"]["type"] == kind)
            .filter_map(|e| e["delta"][field].as_str())
            .collect()
    };
    assert_eq!(joined("thinking_delta", "thinking"), "let me look");
    assert_eq!(joined("signature_delta", "signature"), "sig-1");
    assert_eq!(joined("text_delta", "text"), "Hello");
    assert_eq!(
        joined("input_json_delta", "partial_json"),
        r#"{"path":"a"}"#
    );
    let mut usage = events[0]["message"]["usage"].clone();
    let last_delta = events
        .iter()
        .rfind(|e| e["type"] == "message_delta")
        .expect("a message_delta");
    assert_eq!(last_delta["delta"]["stop_reason"], "tool_use");
    usage["output_tokens"] = last_delta["usage"]["output_tokens"].clone();
    assert_eq!(
        normalize_usage(Dialect::Anthropic, &usage),
        Usage {
            input_tokens: 1210,
            output_tokens: 42,
            cache_read_tokens: 1000,
            cache_write_tokens: 200,
            reasoning_tokens: None,
        }
    );

    let captured = fake.requests();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].method, "POST");
    assert_eq!(captured[0].path, "/v1/messages");
    assert_eq!(captured[0].header("X-Api-Key"), Some("sk-fake"));
    assert_eq!(captured[0].json(), request);
    assert_eq!(fake.pending(), 0);
}

#[test]
fn responses_and_chat_streams_are_served() {
    let blocks = [
        Block::thinking(&["plan"], "enc-1"),
        Block::text(&["Do", "ne"]),
        Block::call("call_1", "shell", &[r#"{"cmd""#, r#":"ls"}"#]),
        Block::call("call_2", "read", &[]),
    ];
    let tokens = Tokens {
        input: 1210,
        output: 55,
        cache_read: 1000,
        cache_write: 64,
        reasoning: 40,
    };
    let fake = FakeProvider::start([
        Reply::sse(responses_stream(&blocks, tokens)),
        Reply::sse(chat_stream(&blocks, "tool_calls", tokens)),
    ]);

    let events = data(&read_body(post(&fake, "/responses", &json!({}))));
    let completed = events.last().expect("events");
    assert_eq!(completed["type"], "response.completed");
    let output = completed["response"]["output"]
        .as_array()
        .expect("output items");
    assert_eq!(output.len(), 4);
    assert_eq!(output[0]["encrypted_content"], "enc-1");
    assert_eq!(output[1]["content"][0]["text"], "Done");
    assert_eq!(output[2]["arguments"], r#"{"cmd":"ls"}"#);
    assert_eq!(output[3]["arguments"], "");
    let numbers: Vec<u64> = events
        .iter()
        .filter_map(|e| e["sequence_number"].as_u64())
        .collect();
    let count = u64::try_from(events.len()).expect("a small count");
    assert_eq!(numbers, (0..count).collect::<Vec<_>>());
    let expected = Usage {
        input_tokens: 1210,
        output_tokens: 55,
        cache_read_tokens: 1000,
        cache_write_tokens: 64,
        reasoning_tokens: Some(40),
    };
    assert_eq!(
        normalize_usage(Dialect::Responses, &completed["response"]["usage"]),
        expected
    );

    let chunks = data(&read_body(post(&fake, "/chat/completions", &json!({}))));
    assert_eq!(chunks.last(), Some(&json!("[DONE]")));
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut text = String::new();
    for chunk in &chunks {
        let delta = &chunk["choices"][0]["delta"];
        text.push_str(delta["content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = usize::try_from(call["index"].as_u64().expect("index")).expect("small");
            if index == calls.len() {
                calls.push((call["id"].as_str().expect("id").to_owned(), String::new()));
            }
            calls[index]
                .1
                .push_str(call["function"]["arguments"].as_str().unwrap_or_default());
        }
    }
    assert_eq!(text, "Done");
    assert_eq!(
        calls,
        [
            ("call_1".to_owned(), r#"{"cmd":"ls"}"#.to_owned()),
            ("call_2".to_owned(), String::new())
        ]
    );
    let finish = chunks
        .iter()
        .find_map(|c| c["choices"][0]["finish_reason"].as_str());
    assert_eq!(finish, Some("tool_calls"));
    let usage_chunk = &chunks[chunks.len() - 2];
    assert_eq!(
        normalize_usage(Dialect::Chat, &usage_chunk["usage"]),
        expected
    );
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(reasoning, "plan");
}

#[test]
fn error_statuses_carry_their_headers_and_bodies() {
    let rate_limited = openai_error("rate_limit_error", Some("rate_limit_exceeded"), "slow down");
    let overloaded = anthropic_error("overloaded_error", "Overloaded");
    let fake = FakeProvider::start([
        Reply::json(429, &rate_limited).header("retry-after", "3"),
        Reply::json(529, &overloaded),
    ]);
    let response = post(&fake, "/chat/completions", &json!({}));
    assert_eq!(response.status().as_u16(), 429);
    assert_eq!(
        response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("3")
    );
    let body: Value = serde_json::from_str(&read_body(response)).expect("JSON");
    assert_eq!(body["error"]["code"], "rate_limit_exceeded");
    let response = post(&fake, "/v1/messages", &json!({}));
    assert_eq!(response.status().as_u16(), 529);
    let body: Value = serde_json::from_str(&read_body(response)).expect("JSON");
    assert_eq!(body["error"]["type"], "overloaded_error");
}

#[test]
fn a_cut_stream_fails_the_read() {
    let stream = chat_stream(&[Block::text(&["partial"])], "stop", Tokens::default());
    let fake = FakeProvider::start([
        Reply::sse(stream.clone()).cut_after(60),
        Reply::sse(stream).cut_after(0),
        Reply::json(200, &json!({"ok": true})).cut_after(5),
    ]);
    for path in ["/a", "/b", "/c"] {
        let response = post(&fake, path, &json!({}));
        assert_eq!(response.status().as_u16(), 200, "{path}");
        let mut body = Vec::new();
        let read = response.into_body().into_reader().read_to_end(&mut body);
        assert!(read.is_err(), "{path} reads {} bytes and ends", body.len());
        assert!(body.len() <= 60, "{path}");
    }
}

#[test]
fn delays_pauses_and_raw_frames() {
    let fake = FakeProvider::start([
        Reply::json(200, &json!({})).delay(Duration::from_millis(150)),
        Reply::sse([
            Frame::comment("OPENROUTER PROCESSING"),
            Frame::pause(Duration::from_millis(150)),
            Frame::raw(r#"data: {"a""#),
            Frame::raw(":1}\n\n"),
            Frame::data(&json!({"b": 2})),
            Frame::event("ping", &json!({"type": "ping"})),
            Frame::done(),
        ]),
    ]);
    let started = Instant::now();
    let response = post(&fake, "/delayed", &json!({}));
    assert!(started.elapsed() >= Duration::from_millis(150));
    assert_eq!(read_body(response), "{}");
    let started = Instant::now();
    let body = read_body(post(&fake, "/paused", &json!({})));
    assert!(started.elapsed() >= Duration::from_millis(150));
    assert_eq!(
        body,
        ": OPENROUTER PROCESSING\n\ndata: {\"a\":1}\n\ndata: {\"b\":2}\n\n\
         event: ping\ndata: {\"type\":\"ping\"}\n\ndata: [DONE]\n\n"
    );
}

#[test]
fn a_gated_frame_waits_for_its_file() {
    let dir = tempfile::tempdir().expect("temp dir");
    let open = dir.path().join("open");
    let fake = FakeProvider::start([Reply::sse([
        Frame::gate(&open),
        Frame::data(&json!({"a": 1})),
    ])]);
    let opener = thread::spawn(move || {
        thread::sleep(Duration::from_millis(150));
        std::fs::write(open, "").expect("the gate file");
    });
    let started = Instant::now();
    let body = read_body(post(&fake, "/gated", &json!({})));
    assert!(started.elapsed() >= Duration::from_millis(150));
    assert_eq!(body, "data: {\"a\":1}\n\n");
    opener.join().expect("the opener");
}

#[test]
fn unscripted_requests_get_a_400_and_replies_can_be_pushed() {
    let fake = FakeProvider::start([]);
    assert_eq!(post(&fake, "/x", &json!({})).status().as_u16(), 400);
    fake.push(Reply::json(201, &json!({"n": 1})));
    assert_eq!(fake.pending(), 1);
    let client = {
        let url = format!("{}/y", fake.base_url());
        thread::spawn(move || {
            agent()
                .post(url)
                .send("second")
                .map(|r| r.status().as_u16())
        })
    };
    let requests = fake.wait_requests(2, WAIT);
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].path, "/y");
    assert_eq!(requests[1].body, b"second");
    assert_eq!(requests[1].json(), Value::Null);
    let status = client.join().expect("client thread").expect("answered");
    assert_eq!(status, 201);
    assert_eq!(fake.wait_requests(3, Duration::from_millis(50)).len(), 2);
}

#[test]
fn the_default_reply_follows_the_scripted_ones() {
    let fake = FakeProvider::start([Reply::json(201, &json!({}))]);
    fake.set_default(Some(Reply::json(202, &json!({}))));
    assert_eq!(post(&fake, "/a", &json!({})).status().as_u16(), 201);
    assert_eq!(post(&fake, "/b", &json!({})).status().as_u16(), 202);
    assert_eq!(post(&fake, "/c", &json!({})).status().as_u16(), 202);
    fake.set_default(None);
    assert_eq!(post(&fake, "/d", &json!({})).status().as_u16(), 400);
}

#[test]
fn dropping_the_server_cuts_a_paused_stream() {
    let fake = FakeProvider::start([Reply::sse([
        Frame::data(&json!({"first": true})),
        Frame::pause(Duration::from_mins(1)),
        Frame::done(),
    ])]);
    let mut reader = post(&fake, "/slow", &json!({})).into_body().into_reader();
    let mut first = [0; 8];
    reader.read_exact(&mut first).expect("the first frame");
    assert_eq!(&first, b"data: {\"");
    let started = Instant::now();
    drop(fake);
    assert!(started.elapsed() < Duration::from_secs(5));
    let mut rest = Vec::new();
    assert!(reader.read_to_end(&mut rest).is_err());
}
