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
use crate::provider::{CapabilitySet, anthropic};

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
    let attachments = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Anthropic);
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

    let provider = test_support::provider(Dialect::Anthropic, "https://api.anthropic.com");
    let caps = viewing();
    let fields =
        crate::provider::request_fields(Dialect::Anthropic, "claude-sonnet-5-5", &caps, None, true)
            .expect("the binding runs");
    let sent = anthropic::request(&crate::provider::RequestInput {
        provider: &provider,
        name: test_support::NAME,
        cred: None,
        model: "claude-sonnet-5-5",
        session: "s1",
        system: "",
        messages: &messages,
        tools: &[],
        tool_choice: crate::provider::ToolChoice::Auto,
        caps: &caps,
        fields: &fields.fields,
        cache_ttl: crate::config::CacheTtl::FiveMinutes,
        dir: dir.path(),
    });
    let body = sent_json(&sent);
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
    let dir = session_dir();
    let files: Vec<String> = (1..=6)
        .map(|n| {
            let file = stored(dir.path(), &format!("{n}-1-image.png"), PNG);
            fs::File::options()
                .write(true)
                .open(dir.path().join(&file))
                .and_then(|f| f.set_len(4 << 20))
                .expect("a 4 MiB image");
            file
        })
        .collect();
    let messages = [Message::User(files.iter().map(|f| image(f)).collect())];
    let attachments = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Anthropic);
    let native: HashSet<&str> = files[2..].iter().map(String::as_str).collect();
    assert_eq!(attachments.native, native);
    assert_eq!(
        attachments.left_out,
        HashMap::from([(files[0].as_str(), 4 << 20), (files[1].as_str(), 4 << 20)])
    );
    assert_eq!(
        attachments.image("image/png", &files[1]),
        Rendered::Text(format!(
            "[image attached: {} (image/png, 4194304 bytes); not included in this request]",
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
    let attachments = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Anthropic);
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
    let chat = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Chat);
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
    let attachments = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Anthropic);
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
    let without = Attachments::new(&messages, dir.path(), &blind(), Dialect::Anthropic);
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
    let with = Attachments::new(&messages, dir.path(), &viewing(), Dialect::Anthropic);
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
