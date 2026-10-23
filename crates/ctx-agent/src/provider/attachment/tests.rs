//! Which attachments a request sends as native blocks, and the notes that
//! stand for the others.

use std::fs;
use std::path::Path;

use serde_json::Value;
use tempfile::TempDir;

use super::*;
use crate::protocol::Dialect;
use crate::provider::message::ToolResultMessage;
use crate::provider::test_support::{self, caps, sent_json, text};
use crate::provider::{CapabilitySet, Message, anthropic};

const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// The capabilities of a model that views images and PDFs.
fn viewing() -> CapabilitySet {
    caps(
        &test_support::provider(Dialect::Anthropic, "https://api.anthropic.com"),
        "claude-sonnet-5-5",
    )
}

/// The capabilities of a model that views neither.
fn blind() -> CapabilitySet {
    caps(
        &test_support::provider(Dialect::Anthropic, "https://api.anthropic.com"),
        "some-local-model",
    )
}

/// A session directory with `files/` in it.
fn session_dir() -> TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::create_dir(dir.path().join("files")).expect("files");
    dir
}

/// Writes `bytes` as the attachment `files/<name>` and returns its stored
/// path.
fn stored(dir: &Path, name: &str, bytes: &[u8]) -> String {
    fs::write(dir.join("files").join(name), bytes).expect("attachment");
    format!("files/{name}")
}

fn image(file: &str) -> StoredPart {
    StoredPart::Image {
        media_type: "image/png".into(),
        file: file.into(),
    }
}

fn pdf(file: &str) -> StoredPart {
    StoredPart::File {
        name: "doc.pdf".into(),
        media_type: PDF.into(),
        file: file.into(),
    }
}

fn absolute(dir: &Path, file: &str) -> String {
    dir.join(file).display().to_string()
}

#[test]
fn the_newest_twenty_images_stay_native_and_older_ones_become_notes() {
    let dir = session_dir();
    let files: Vec<String> = (1..=21)
        .map(|n| stored(dir.path(), &format!("{n}-1-image.png"), PNG))
        .collect();
    let mut messages: Vec<Message> = files[..20]
        .iter()
        .map(|file| Message::User(vec![image(file)]))
        .collect();
    messages.push(Message::ToolResult(ToolResultMessage {
        call_id: "c1".into(),
        name: "read".into(),
        ok: true,
        content: vec![text("shot"), image(&files[20])],
    }));
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    assert_eq!(
        attachments.image("image/png", &files[0]),
        Rendered::Text(format!(
            "[image attached: {} (image/png, 8 bytes); not included in this request]",
            absolute(dir.path(), &files[0])
        ))
    );
    for file in &files[1..] {
        assert_eq!(
            attachments.image("image/png", file),
            Rendered::Native(PNG.to_vec()),
            "{file}"
        );
    }

    let body = rendered(Dialect::Anthropic, dir.path(), &messages);
    let blocks: Vec<&Value> = body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .flat_map(|m| m["content"].as_array().into_iter().flatten())
        .flat_map(|block| {
            std::iter::once(block).chain(block["content"].as_array().into_iter().flatten())
        })
        .collect();
    let images = blocks.iter().filter(|b| b["type"] == "image").count();
    assert_eq!(images, 20);
    assert_eq!(body["messages"][0]["content"][0]["type"], "text");
}

#[test]
fn the_byte_bound_leaves_out_the_image_that_breaks_it_and_every_older_one() {
    // Four fit in 16 MiB, a fifth does not.
    const IMAGE_BYTES: u64 = 3_670_016;
    let dir = session_dir();
    let files: Vec<String> = (1..=6)
        .map(|n| {
            let file = stored(dir.path(), &format!("{n}-1-image.png"), PNG);
            fs::File::options()
                .write(true)
                .open(dir.path().join(&file))
                .and_then(|f| f.set_len(IMAGE_BYTES))
                .expect("a 3.5 MiB image");
            file
        })
        .collect();
    let messages = [Message::User(files.iter().map(|f| image(f)).collect())];
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    let native: HashSet<&str> = files[2..].iter().map(String::as_str).collect();
    assert_eq!(attachments.native, native);
    assert_eq!(
        attachments.left_out,
        HashMap::from([
            (files[0].as_str(), IMAGE_BYTES),
            (files[1].as_str(), IMAGE_BYTES)
        ])
    );
    assert_eq!(
        attachments.image("image/png", &files[1]),
        Rendered::Text(format!(
            "[image attached: {} (image/png, 3670016 bytes); not included in this request]",
            absolute(dir.path(), &files[1])
        ))
    );
}

#[test]
fn a_pdf_is_native_only_when_its_bytes_start_like_one() {
    let dir = session_dir();
    let real = stored(dir.path(), "2-1-doc.pdf", b"%PDF-1.7\n");
    let fake = stored(dir.path(), "2-2-doc.pdf", b"%PDF\xff");
    let messages = [Message::User(vec![pdf(&real), pdf(&fake)])];
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    assert_eq!(
        attachments.file("doc.pdf", PDF, &real),
        Rendered::Native(b"%PDF-1.7\n".to_vec())
    );
    assert_eq!(
        attachments.file("doc.pdf", PDF, &fake),
        Rendered::Text(format!(
            "[file attached: {} (application/pdf, 5 bytes)]",
            absolute(dir.path(), &fake)
        ))
    );
    let chat = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Chat,
    );
    assert_eq!(
        chat.file("doc.pdf", PDF, &real),
        Rendered::Text(format!(
            "[file attached: {} (application/pdf, 9 bytes)]",
            absolute(dir.path(), &real)
        ))
    );
}

#[test]
fn a_pdf_past_the_bounds_gets_the_file_note() {
    let dir = session_dir();
    let old = stored(dir.path(), "2-1-doc.pdf", b"%PDF-1.7\n");
    let mut messages = vec![Message::User(vec![pdf(&old)])];
    for n in 3..=22 {
        let file = stored(dir.path(), &format!("{n}-1-image.png"), PNG);
        messages.push(Message::User(vec![image(&file)]));
    }
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    assert_eq!(
        attachments.file("doc.pdf", PDF, &old),
        Rendered::Text(format!(
            "[file attached: {} (application/pdf, 9 bytes)]",
            absolute(dir.path(), &old)
        ))
    );
}

#[test]
fn notes_name_the_absolute_path_and_why_the_model_does_not_see_the_file() {
    let dir = session_dir();
    let shot = stored(dir.path(), "2-1-image.png", PNG);
    let gone = "files/2-2-image.png";
    let messages = [Message::User(vec![image(&shot), image(gone)])];
    let without = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &blind(),
        Dialect::Anthropic,
    );
    assert_eq!(
        without.image("image/png", &shot),
        Rendered::Text(format!(
            "[image attached: {} (image/png, 8 bytes); the current model cannot view images]",
            absolute(dir.path(), &shot)
        ))
    );
    let unreadable_image = Rendered::Text(format!(
        "[image attached: {} (image/png); the file cannot be read]",
        absolute(dir.path(), gone)
    ));
    assert_eq!(without.image("image/png", gone), unreadable_image);
    let with = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    assert_eq!(with.image("image/png", gone), unreadable_image);
    assert_eq!(
        with.file("notes.txt", "text/plain", "files/2-3-notes.txt"),
        Rendered::Text(format!(
            "[file attached: {} (text/plain); the file cannot be read]",
            absolute(dir.path(), "files/2-3-notes.txt")
        ))
    );
    let notes = stored(dir.path(), "2-4-notes.txt", b"line one");
    assert_eq!(
        with.file("notes.txt", "text/plain", &notes),
        Rendered::Text(format!(
            "<file name=\"notes.txt\" path=\"{}\">\nline one\n</file>",
            absolute(dir.path(), &notes)
        ))
    );
}

/// A PNG of `width` by `height` pixels whose file is `bytes` long.
fn png(width: u32, height: u32, bytes: usize) -> Vec<u8> {
    let mut png = PNG.to_vec();
    png.extend([0, 0, 0, 13]);
    png.extend(b"IHDR");
    png.extend(width.to_be_bytes());
    png.extend(height.to_be_bytes());
    png.resize(bytes.max(png.len()), 0);
    png
}

/// The request `dialect` makes for `messages` on a model that views
/// images, as JSON.
fn rendered(dialect: Dialect, dir: &Path, messages: &[Message]) -> Value {
    let (model, request): (&str, test_support::Request) = match dialect {
        Dialect::Anthropic => ("claude-sonnet-5-5", anthropic::request),
        Dialect::Responses => ("gpt-6-luna", crate::provider::responses::request),
        Dialect::Chat => ("gpt-6-luna", crate::provider::chat::request),
    };
    let provider = test_support::provider(dialect, "https://example.com/v1");
    let caps = caps(&provider, model);
    assert!(caps.image_input, "{dialect:?}");
    let fields = crate::provider::request_fields(dialect, model, &caps, None, true)
        .expect("the binding runs");
    sent_json(&test_support::checked(
        request,
        &crate::provider::RequestInput {
            provider: &provider,
            name: test_support::NAME,
            cred: None,
            model,
            session: "s1",
            system: "",
            messages: crate::provider::Messages::new(messages),
            tools: &[],
            tool_choice: crate::provider::ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: crate::config::CacheTtl::FiveMinutes,
            dir,
        },
    ))
}

/// The native image blocks and the text values of `body`.
fn walk<'a>(body: &'a Value, images: &mut usize, texts: &mut Vec<&'a str>) {
    match body {
        Value::Object(map) => {
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("image" | "image_url" | "input_image")
            ) {
                *images += 1;
            }
            map.values().for_each(|v| walk(v, images, texts));
        }
        Value::Array(values) => values.iter().for_each(|v| walk(v, images, texts)),
        Value::String(text) => texts.push(text),
        _ => {}
    }
}

#[test]
fn an_image_too_large_for_one_block_is_a_note_on_every_dialect_and_outside_the_budget() {
    let dir = session_dir();
    let mut messages: Vec<Message> = (1..=20)
        .map(|n| {
            let file = stored(dir.path(), &format!("{n}-1-image.png"), &png(10, 10, 64));
            Message::User(vec![image(&file)])
        })
        .collect();
    let wide = stored(dir.path(), "21-1-image.png", &png(9000, 200, 5793));
    let heavy = stored(dir.path(), "22-1-image.png", &png(100, 100, 3_932_161));
    messages.push(Message::User(vec![image(&wide)]));
    messages.push(Message::ToolResult(ToolResultMessage {
        call_id: "c1".into(),
        name: "read".into(),
        ok: true,
        content: vec![text("shot"), image(&heavy)],
    }));
    let wide_note = format!(
        "[image attached: {} (image/png, 5793 bytes, 9000x200 px); too large to send: the limit \
         is 8000 px per side and 3932160 bytes]",
        absolute(dir.path(), &wide)
    );
    let heavy_note = format!(
        "[image attached: {} (image/png, 3932161 bytes, 100x100 px); too large to send: the \
         limit is 8000 px per side and 3932160 bytes]",
        absolute(dir.path(), &heavy)
    );
    for dialect in [Dialect::Anthropic, Dialect::Responses, Dialect::Chat] {
        let attachments =
            Attachments::new(Messages::new(&messages), dir.path(), &viewing(), dialect);
        assert_eq!(attachments.native.len(), 20, "{dialect:?}");
        assert!(attachments.left_out.is_empty(), "{dialect:?}");
        let body = rendered(dialect, dir.path(), &messages);
        let (mut images, mut texts) = (0, Vec::new());
        walk(&body, &mut images, &mut texts);
        assert_eq!(images, 20, "{dialect:?}");
        assert!(
            texts.contains(&wide_note.as_str()),
            "{dialect:?}: {texts:?}"
        );
        assert!(
            texts.contains(&heavy_note.as_str()),
            "{dialect:?}: {texts:?}"
        );
    }
}

#[test]
fn an_image_at_the_limits_or_without_readable_dimensions_stays_native() {
    let dir = session_dir();
    let limit = stored(dir.path(), "2-1-image.png", &png(8000, 8000, 3_932_160));
    let mut cut = png(9000, 9000, 0);
    cut.truncate(20);
    let cut = stored(dir.path(), "2-2-image.png", &cut);
    let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8];
    jpeg.extend(100_u16.to_be_bytes());
    jpeg.extend(8001_u16.to_be_bytes());
    let jpeg = stored(dir.path(), "2-3-image.jpeg", &jpeg);
    let messages = [Message::User(vec![
        image(&limit),
        image(&cut),
        image(&jpeg),
    ])];
    let attachments = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &viewing(),
        Dialect::Anthropic,
    );
    let native: HashSet<&str> = [limit.as_str(), cut.as_str()].into();
    assert_eq!(attachments.native, native);
    assert_eq!(
        attachments.image("image/jpeg", &jpeg),
        Rendered::Text(format!(
            "[image attached: {} (image/jpeg, 11 bytes, 8001x100 px); too large to send: the \
             limit is 8000 px per side and 3932160 bytes]",
            absolute(dir.path(), &jpeg)
        ))
    );
    let without = Attachments::new(
        Messages::new(&messages),
        dir.path(),
        &blind(),
        Dialect::Anthropic,
    );
    assert_eq!(
        without.image("image/jpeg", &jpeg),
        Rendered::Text(format!(
            "[image attached: {} (image/jpeg, 11 bytes); the current model cannot view images]",
            absolute(dir.path(), &jpeg)
        ))
    );
}
