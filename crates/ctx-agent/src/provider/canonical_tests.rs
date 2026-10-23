//! The canonical form of request bodies, checked on every dialect across
//! capability variants and conversations ending in every kind of message.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::config::CacheTtl;
use crate::protocol::{
    CacheMode, Capabilities, Dialect, Effort, InlineProvider, ReasoningEcho, SystemRole,
};
use crate::provider::test_support::{
    LONG_ID, NAME, assistant, call_part, caps, checked, provider, result, text, tools, user,
};
use crate::provider::{
    Message, Messages, RequestInput, ToolChoice, anthropic, chat, request_fields, responses,
};
use crate::store::{NeutralPart, StoredPart};

const BASE: &str = "https://example.com/v1";

fn model(dialect: Dialect) -> &'static str {
    match dialect {
        Dialect::Anthropic => "claude-sonnet-5-5",
        Dialect::Responses | Dialect::Chat => "gpt-6-luna",
    }
}

fn image() -> StoredPart {
    StoredPart::Image {
        media_type: "image/png".into(),
        file: "files/1-1-a.png".into(),
    }
}

fn file(name: &str, media_type: &str) -> StoredPart {
    StoredPart::File {
        name: name.into(),
        media_type: media_type.into(),
        file: format!("files/1-2-{name}"),
    }
}

/// An assistant message from the request's own endpoint on `dialect`.
fn native(dialect: Dialect, json: Value, drop_thinking: bool) -> Message {
    let mut message = assistant(
        dialect,
        BASE,
        model(dialect),
        json,
        vec![
            NeutralPart::Text { text: "t".into() },
            call_part("n1", "read", "{}"),
        ],
    );
    if let Message::Assistant(assistant) = &mut message {
        assistant.drop_thinking = drop_thinking;
    }
    message
}

/// An assistant message from another endpoint, sent from its parts.
fn foreign(parts: Vec<NeutralPart>) -> Message {
    assistant(
        Dialect::Anthropic,
        "https://api.anthropic.com",
        "claude-opus-5-5",
        json!([]),
        parts,
    )
}

/// Native outputs of `dialect` in the shapes a replay meets.
fn natives(dialect: Dialect) -> Vec<Value> {
    match dialect {
        Dialect::Anthropic => vec![
            json!([{"type": "thinking", "thinking": "p", "signature": "s"},
                   {"type": "redacted_thinking", "data": "x"},
                   {"type": "text", "text": "ok \"q\""},
                   {"type": "tool_use", "id": "n1", "name": "read", "input": {"b": 1, "a": [2]}}]),
            json!([{"type": "thinking", "thinking": "only", "signature": "s"}]),
            json!([]),
            json!({"not": "an array"}),
        ],
        Dialect::Responses => vec![
            json!([{"type": "reasoning", "summary": [], "encrypted_content": "enc"},
                   {"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}]},
                   {"type": "reasoning", "encrypted_content": ""},
                   {"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "t"}]},
                   {"type": "function_call", "call_id": "n1", "name": "read", "arguments": "{}"}]),
            json!({"not": "an array"}),
        ],
        Dialect::Chat => vec![
            json!({"role": "assistant", "content": "plain", "reasoning": "r",
                   "reasoning_content": "rc", "reasoning_details": [{"text": "d"}],
                   "tool_calls": [{"id": "n1", "type": "function",
                                   "function": {"name": "read", "arguments": "{}"}}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "a"},
                                                    {"z": 1, "a": 2}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "a"}, null]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "a"}, "b"]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "a"}, 7]}),
            json!({"role": "assistant", "content": null, "zeta": true}),
            json!({"role": "assistant", "content": []}),
            json!(["not", "an", "object"]),
        ],
    }
}

/// Conversations ending in every kind of message, with attachments,
/// failed results and parts that need escaping.
fn conversations(dialect: Dialect) -> Vec<Vec<Message>> {
    let start = || {
        vec![
            user("context \"quoted\"\n\u{1}"),
            Message::User(vec![
                text("look"),
                image(),
                file("doc.pdf", "application/pdf"),
                file("notes.txt", "text/plain"),
                file("blob.bin", "application/octet-stream"),
                StoredPart::Image {
                    media_type: "image/png".into(),
                    file: "files/missing.png".into(),
                },
            ]),
            foreign(vec![
                NeutralPart::Reasoning {
                    dialect: Dialect::Anthropic,
                    summary: Some("r".into()),
                    data: json!({}),
                },
                NeutralPart::Text {
                    text: String::new(),
                },
                NeutralPart::Text { text: "a".into() },
                NeutralPart::Text { text: "b".into() },
                call_part(LONG_ID, "read", r#"{"z": 1, "a": "x"}"#),
                call_part("a.b", "shell", "not json"),
                call_part("c3", "read", r#""{\"p\": 1}""#),
                call_part("c4", "read", ""),
            ]),
            result(LONG_ID, true, vec![text("one"), text("two")]),
            result("a.b", false, vec![image(), text("failed"), text("again")]),
            result("c3", false, vec![image()]),
            result("c4", true, Vec::new()),
            foreign(vec![NeutralPart::Text {
                text: String::new(),
            }]),
            foreign(vec![call_part("c5", "read", "{}")]),
            result("c5", false, Vec::new()),
        ]
    };
    let mut all = vec![Vec::new(), vec![user("only")], start()];
    let mut ending = |last: Vec<Message>| {
        let mut messages = start();
        messages.extend(last);
        all.push(messages);
    };
    ending(vec![user("more")]);
    ending(vec![Message::User(vec![text("a"), image()])]);
    ending(vec![Message::User(Vec::new())]);
    ending(vec![
        foreign(vec![call_part("c6", "read", "{}")]),
        result("c6", true, vec![text("x"), image()]),
    ]);
    ending(vec![
        foreign(vec![call_part("c6", "read", "{}")]),
        result("c6", true, vec![image()]),
        result("c7", false, vec![text("y")]),
    ]);
    ending(vec![foreign(vec![NeutralPart::Text {
        text: "end".into(),
    }])]);
    ending(vec![foreign(vec![call_part("c8", "read", "{}")])]);
    ending(vec![foreign(Vec::new())]);
    for json in natives(dialect) {
        for drop_thinking in [false, true] {
            ending(vec![native(dialect, json.clone(), drop_thinking)]);
            ending(vec![
                native(dialect, json.clone(), drop_thinking),
                result("n1", true, vec![text("native")]),
            ]);
        }
    }
    all
}

/// Capability overrides that change how each dialect renders.
fn variants(dialect: Dialect) -> Vec<Capabilities> {
    let viewing = Capabilities {
        image_input: Some(true),
        pdf_input: Some(true),
        ..Capabilities::default()
    };
    match dialect {
        Dialect::Anthropic => vec![
            Capabilities {
                cache: Some(CacheMode::Anthropic),
                binding: Some(true),
                ..viewing.clone()
            },
            Capabilities {
                cache: Some(CacheMode::None),
                binding: Some(false),
                image_input: Some(false),
                ..Capabilities::default()
            },
        ],
        Dialect::Responses => vec![
            Capabilities {
                cache: Some(CacheMode::OpenaiKey),
                efforts: Some(vec![Effort::Low, Effort::High]),
                ..viewing.clone()
            },
            Capabilities {
                efforts: Some(Vec::new()),
                ..Capabilities::default()
            },
        ],
        Dialect::Chat => vec![
            Capabilities {
                cache: Some(CacheMode::ChatCacheControl),
                reasoning_echo: Some(ReasoningEcho::ReasoningContent),
                reasoning_required: Some(true),
                system_role: Some(SystemRole::Developer),
                stream_usage: Some(true),
                ..viewing.clone()
            },
            Capabilities {
                cache: Some(CacheMode::ChatCacheControl),
                reasoning_echo: Some(ReasoningEcho::ReasoningDetails),
                reasoning_required: Some(true),
                ..viewing
            },
            Capabilities {
                cache: Some(CacheMode::OpenaiKey),
                reasoning_echo: Some(ReasoningEcho::None),
                ..Capabilities::default()
            },
            Capabilities {
                reasoning_echo: Some(ReasoningEcho::Reasoning),
                reasoning_required: Some(true),
                ..Capabilities::default()
            },
        ],
    }
}

fn write_files(dir: &Path) {
    fs::create_dir(dir.join("files")).expect("files");
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13];
    png.extend(b"IHDR");
    png.extend(16u32.to_be_bytes());
    png.extend(16u32.to_be_bytes());
    png.resize(300, 7);
    fs::write(dir.join("files/1-1-a.png"), png).expect("image");
    fs::write(dir.join("files/1-2-doc.pdf"), b"%PDF-1.7 \xff").expect("pdf");
    fs::write(dir.join("files/1-2-notes.txt"), "line \"one\"\n").expect("text");
    fs::write(dir.join("files/1-2-blob.bin"), b"\xff\xfe").expect("blob");
}

#[test]
fn request_bodies_are_in_canonical_form() {
    let dir = tempfile::tempdir().expect("temp dir");
    write_files(dir.path());
    let no_tools = [];
    let all_tools = tools();
    for dialect in [Dialect::Anthropic, Dialect::Responses, Dialect::Chat] {
        let request = match dialect {
            Dialect::Anthropic => anthropic::request,
            Dialect::Responses => responses::request,
            Dialect::Chat => chat::request,
        };
        let model = model(dialect);
        for (variant, capabilities) in variants(dialect).into_iter().enumerate() {
            let provider = InlineProvider {
                capabilities: Some(capabilities),
                ..provider(dialect, BASE)
            };
            let caps = caps(&provider, model);
            let fields = request_fields(dialect, model, &caps, Some(Effort::High), true)
                .or_else(|_| request_fields(dialect, model, &caps, None, true))
                .expect("the binding runs");
            for (at, messages) in conversations(dialect).iter().enumerate() {
                let odd = (at + variant) % 2 == 1;
                let input = RequestInput {
                    provider: &provider,
                    name: NAME,
                    cred: None,
                    model,
                    session: "s1",
                    system: if odd { "" } else { "be \"brief\"" },
                    messages: Messages::new(messages),
                    tools: if at % 3 == 2 { &no_tools } else { &all_tools },
                    tool_choice: if odd {
                        ToolChoice::None
                    } else {
                        ToolChoice::Auto
                    },
                    caps: &caps,
                    fields: &fields.fields,
                    cache_ttl: if odd {
                        CacheTtl::OneHour
                    } else {
                        CacheTtl::FiveMinutes
                    },
                    dir: dir.path(),
                };
                checked(request, &input);
            }
        }
    }
}
