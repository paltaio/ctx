//! Token accounting: how large the session's context is projected to be
//! before the next step, and the usage a provider reports, normalized.
//!
//! The provider's count for the last step is the base, and everything
//! appended since is estimated: a token per `BYTES_PER_TOKEN` bytes of
//! rendered JSON, `IMAGE_TOKENS` per image, and `PDF_TOKENS` per started
//! `PDF_CHUNK_BYTES` of a PDF. A server that drops old messages without an
//! error reports the count of what it kept, so on such a server the base
//! is the larger of that count and the estimate of the history held. With
//! no step counted yet, or after a compaction, the whole request is
//! estimated.

use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use super::attachment::{PDF, PdfMode, inline_text_bytes, native_pdf_bytes, omitted};
use super::capability::CapabilitySet;
use super::effort::sent_max_tokens;
use super::message::{CLEARED_RESULT, ToolDef, compaction_text};
use super::{anthropic, chat, responses};
use crate::protocol::{ContextUsage, Dialect, Effort, Usage};
use crate::store::{Item, Record, StoredPart};

const BYTES_PER_TOKEN: u64 = 4;
const IMAGE_TOKENS: u64 = 1600;
const PDF_TOKENS: u64 = 3000;
const PDF_CHUNK_BYTES: u64 = 100 << 10;
/// Tokens the compaction ceiling keeps free besides the output cap.
const CEILING_RESERVE: u64 = 4096;

/// A token estimate of rendered request content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Estimate {
    bytes: u64,
    /// Tokens counted per attachment rather than per byte.
    fixed: u64,
}

impl Estimate {
    /// Adds the length of `value` serialized as JSON.
    pub fn json(&mut self, value: &impl Serialize) {
        self.bytes(serde_json::to_vec(value).map_or(0, |json| json.len() as u64));
    }

    /// Adds rendered bytes counted at the per-byte rate.
    pub fn bytes(&mut self, bytes: u64) {
        self.bytes = self.bytes.saturating_add(bytes);
    }

    pub fn image(&mut self) {
        self.fixed = self.fixed.saturating_add(IMAGE_TOKENS);
    }

    /// Adds a PDF of `bytes` decoded bytes.
    pub fn pdf(&mut self, bytes: u64) {
        let chunks = bytes.div_ceil(PDF_CHUNK_BYTES);
        self.fixed = self.fixed.saturating_add(chunks.saturating_mul(PDF_TOKENS));
    }

    pub fn add(&mut self, other: Estimate) {
        self.bytes(other.bytes);
        self.fixed = self.fixed.saturating_add(other.fixed);
    }

    pub(crate) fn byte_budget(tokens: u64) -> usize {
        usize::try_from(tokens.saturating_mul(BYTES_PER_TOKEN)).unwrap_or(usize::MAX)
    }

    pub fn tokens(&self) -> u64 {
        self.bytes
            .div_ceil(BYTES_PER_TOKEN)
            .saturating_add(self.fixed)
    }
}

/// The estimate of an item with native PDF input. It counts the JSON of its stored
/// record, or the provider's native output of an assistant item, with
/// attachments named by their stored path, plus a fixed count per image,
/// the PDF rate per PDF file whose bytes start like one, and the size of
/// any other file sent as inline text. A result in `cleared` counts the
/// clear placeholder in place of its content, and a compaction item its
/// rendered text. `dir` is the session directory the stored paths are
/// relative to.
pub fn item_estimate(dir: &Path, item: &Item, cleared: bool) -> Estimate {
    let mut estimate = Estimate::record(item, cleared);
    let content = match item {
        Item::User(r) => &r.content,
        Item::ToolResult(r) if !cleared => &r.content,
        _ => return estimate,
    };
    estimate.attachments(dir, content, PdfMode::Native, false);
    estimate
}

impl Estimate {
    /// The part of the estimate independent of attachment rendering.
    pub(crate) fn record(item: &Item, cleared: bool) -> Self {
        let mut estimate = Self::default();
        match item {
            Item::Compaction(r) => {
                estimate.bytes(
                    compaction_text(r.replaces, &r.summary, &r.retained_client_messages).len()
                        as u64,
                );
            }
            Item::ToolResult(r) if cleared => {
                let mut r = r.clone();
                r.content = vec![StoredPart::Text {
                    text: CLEARED_RESULT.to_owned(),
                }];
                estimate.json(&Record::ToolResult(r));
            }
            Item::Assistant(r) => estimate.json(&r.native.json),
            Item::User(_) | Item::ToolResult(_) => estimate.json(&Record::from(item.clone())),
        }
        estimate
    }

    pub(super) fn attachments(
        &mut self,
        dir: &Path,
        content: &[StoredPart],
        pdf: PdfMode,
        stripped: bool,
    ) {
        for part in content {
            match part {
                StoredPart::Text { .. } => {}
                StoredPart::Image { media_type, .. } if stripped => {
                    self.json(&omitted("", media_type));
                }
                StoredPart::Image { .. } => self.image(),
                StoredPart::File {
                    name,
                    media_type,
                    file,
                } => {
                    let path = dir.join(file);
                    if media_type == PDF && pdf == PdfMode::Note {
                        continue;
                    }
                    if media_type == PDF
                        && let Some(bytes) = native_pdf_bytes(&path, pdf)
                    {
                        if stripped {
                            self.json(&omitted(name, media_type));
                        } else {
                            self.pdf(bytes);
                        }
                    } else if let Some(bytes) = inline_text_bytes(&path) {
                        self.bytes(bytes);
                    }
                }
            }
        }
    }
}

/// The estimate of what every request of a binding on `dialect` sends
/// besides its items: the system text and the tools array.
pub fn request_overhead(dialect: Dialect, system: &str, tools: &[ToolDef]) -> Estimate {
    let mut estimate = Estimate::default();
    estimate.json(&Value::from(system));
    if !tools.is_empty() {
        let tools = match dialect {
            Dialect::Anthropic => anthropic::tools(tools),
            Dialect::Responses => responses::tools(tools),
            Dialect::Chat => chat::tools(tools),
        };
        estimate.json(&Value::Array(tools));
    }
    estimate
}

/// The projected context size of a session between steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Accounting {
    /// Input plus output tokens of the last step.
    base: Option<Projection>,
    /// Items appended since the last step.
    appended: Estimate,
}

/// A projected context size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Projection {
    pub tokens: u64,
    /// No provider usage contributed.
    pub estimated: bool,
}

impl Accounting {
    /// Counts a finished step; `estimated` when its usage came from the
    /// estimate because the stream reported none. `held`, on a server that
    /// drops old messages silently, is the estimate of the history the step
    /// sent plus its output; the base is then the larger of the two counts.
    pub fn step(&mut self, usage: &Usage, estimated: bool, held: Option<u64>) {
        let reported = usage.input_tokens.saturating_add(usage.output_tokens);
        self.base = Some(match held {
            Some(held) if held > reported => Projection {
                tokens: held,
                estimated: true,
            },
            _ => Projection {
                tokens: reported,
                estimated,
            },
        });
        self.appended = Estimate::default();
    }

    /// Counts an item appended after the last step.
    pub fn append(&mut self, item: Estimate) {
        self.appended.add(item);
    }

    /// Forgets the counts: the next projection estimates the whole
    /// request.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Makes `tokens` the projection until the next step is counted.
    pub fn set(&mut self, tokens: u64) {
        let estimated = self.base.is_none_or(|base| base.estimated);
        self.base = Some(Projection { tokens, estimated });
        self.appended = Estimate::default();
    }

    /// The projected size of the next request. `whole_request` estimates
    /// all of it, and is called only when no step has been counted since
    /// the last reset.
    pub fn projected(&self, whole_request: impl FnOnce() -> Estimate) -> Projection {
        match self.base {
            Some(base) => Projection {
                tokens: base.tokens.saturating_add(self.appended.tokens()),
                estimated: base.estimated,
            },
            None => Projection {
                tokens: whole_request().tokens(),
                estimated: true,
            },
        }
    }
}

impl Projection {
    /// The context usage to report for `effort` on a model with `caps`.
    /// `compaction` is the trigger percent, `None` when compaction is off.
    pub fn context_usage(
        self,
        dialect: Dialect,
        caps: &CapabilitySet,
        effort: Option<Effort>,
        compaction: Option<u32>,
    ) -> ContextUsage {
        ContextUsage {
            tokens: self.tokens,
            window: caps.window,
            ceiling: compaction.map_or(caps.window, |percent| {
                ceiling(dialect, caps, effort, percent)
            }),
            estimated: self.estimated,
        }
    }
}

/// The projected size above which a session compacts: the lower of
/// `percent` of the window and `caps.compact_at` (when set), and at most
/// the window less the output cap the request sends for `effort` and
/// `CEILING_RESERVE`. No output cap counts as 0. An incompatible thinking
/// budget leaves no room for a request.
pub fn ceiling(
    dialect: Dialect,
    caps: &CapabilitySet,
    effort: Option<Effort>,
    percent: u32,
) -> u64 {
    let Ok(max_tokens) = sent_max_tokens(dialect, caps, effort) else {
        return 0;
    };
    let share = caps.window.saturating_mul(u64::from(percent)) / 100;
    let room = caps
        .window
        .saturating_sub(max_tokens.unwrap_or(0))
        .saturating_sub(CEILING_RESERVE);
    let limit = match caps.compact_at {
        Some(at) if at > 0 => share.min(at),
        _ => share,
    };
    limit.min(room)
}

/// A provider's usage object as one step's usage. Missing counts are 0,
/// and reasoning tokens are absent when the provider does not report
/// them. For Anthropic, `usage` is the `message_start` usage with the last
/// `message_delta` usage's fields over it.
pub fn normalize_usage(dialect: Dialect, usage: &Value) -> Usage {
    let count = |path: &[&str]| -> Option<u64> {
        path.iter()
            .try_fold(usage, |value, key| value.get(key))
            .and_then(Value::as_u64)
    };
    let zero = |path: &[&str]| count(path).unwrap_or(0);
    match dialect {
        Dialect::Anthropic => {
            let cache_read = zero(&["cache_read_input_tokens"]);
            let cache_write = zero(&["cache_creation_input_tokens"]);
            Usage {
                input_tokens: zero(&["input_tokens"])
                    .saturating_add(cache_read)
                    .saturating_add(cache_write),
                output_tokens: zero(&["output_tokens"]),
                cache_read_tokens: cache_read,
                cache_write_tokens: cache_write,
                reasoning_tokens: None,
            }
        }
        Dialect::Responses => Usage {
            input_tokens: zero(&["input_tokens"]),
            output_tokens: zero(&["output_tokens"]),
            cache_read_tokens: zero(&["input_tokens_details", "cached_tokens"]),
            cache_write_tokens: zero(&["input_tokens_details", "cache_write_tokens"]),
            reasoning_tokens: count(&["output_tokens_details", "reasoning_tokens"]),
        },
        Dialect::Chat => Usage {
            input_tokens: zero(&["prompt_tokens"]),
            output_tokens: zero(&["completion_tokens"]),
            cache_read_tokens: count(&["prompt_tokens_details", "cached_tokens"])
                .or_else(|| count(&["prompt_cache_hit_tokens"]))
                .unwrap_or(0),
            cache_write_tokens: zero(&["prompt_tokens_details", "cache_write_tokens"]),
            reasoning_tokens: count(&["completion_tokens_details", "reasoning_tokens"]),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::*;
    use crate::protocol::Thinking;

    #[test]
    fn compaction_counts_rendered_client_messages() {
        let record = serde_json::from_value(json!({
            "id": 8, "turn": 3, "at": "", "replaces": {"from": 2, "to": 7},
            "summary": "finished", "trigger": "auto", "provider": "p", "model": "m",
            "tokens_before": 123, "tokens_after": 45,
            "retained_client_messages": [{"id": 2, "text": "keep \"this\"\nline"}]
        }))
        .expect("compaction");
        let item = Item::Compaction(record);
        let expected = "[Summary of earlier work in this session; items 2-7 were compacted.]\n\nfinished\n\n[Client message 2]\nkeep \"this\"\nline";
        let mut estimate = Estimate::default();
        estimate.bytes(expected.len() as u64);
        assert_eq!(item_estimate(Path::new(""), &item, false), estimate);
    }

    #[test]
    fn estimates_count_a_token_per_four_bytes_and_attachments_by_kind() {
        let mut estimate = Estimate::default();
        assert_eq!(estimate.tokens(), 0);
        estimate.bytes(1);
        assert_eq!(estimate.tokens(), 1);
        estimate.bytes(7);
        assert_eq!(estimate.tokens(), 2);
        estimate.json(&json!({"type": "text", "text": "hello"}));
        // {"text":"hello","type":"text"} is 30 bytes.
        assert_eq!(estimate.tokens(), (8_u64 + 30).div_ceil(4));
        let mut attachments = Estimate::default();
        attachments.image();
        attachments.image();
        attachments.pdf(1);
        attachments.pdf(100 << 10);
        attachments.pdf((100 << 10) + 1);
        attachments.pdf(0);
        assert_eq!(attachments.tokens(), 2 * 1600 + 3000 + 3000 + 2 * 3000);
        estimate.add(attachments);
        assert_eq!(estimate.tokens(), 10 + 2 * 1600 + 4 * 3000);
    }

    fn user_item(content: Vec<StoredPart>) -> Item {
        Item::User(crate::store::UserRecord {
            told: crate::store::Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id: 2,
            turn: 1,
            origin: crate::protocol::Origin::Client,
            content,
            q: Vec::new(),
            child: None,
            child_turn: None,
        })
    }

    fn file(name: &str, media_type: &str) -> StoredPart {
        StoredPart::File {
            name: name.into(),
            media_type: media_type.into(),
            file: format!("files/{name}"),
        }
    }

    /// The estimate of `item`'s record alone.
    fn base(item: &Item) -> u64 {
        let mut json = Estimate::default();
        json.json(&serde_json::to_value(Record::from(item.clone())).expect("record"));
        json.tokens()
    }

    #[test]
    fn an_attachment_counts_its_path_and_a_fixed_rate_never_its_bytes() {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::create_dir(dir.path().join("files")).expect("files dir");
        fs::write(dir.path().join("files/2-1-image.png"), vec![0; 4 << 20]).expect("image");
        let mut pdf = b"%PDF-".to_vec();
        pdf.resize(250 << 10, b'%');
        fs::write(dir.path().join("files/2-2-big.pdf"), pdf).expect("pdf");
        fs::write(dir.path().join("files/2-3-notes.txt"), "a".repeat(4000)).expect("text");
        fs::write(dir.path().join("files/2-4-blob.bin"), vec![0xff; 4000]).expect("binary");
        let image = StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/2-1-image.png".into(),
        };
        let item = user_item(vec![image.clone()]);
        assert_eq!(
            item_estimate(dir.path(), &item, false).tokens(),
            base(&item) + 1600
        );
        let pdf = user_item(vec![file("2-2-big.pdf", PDF)]);
        let text = user_item(vec![file("2-3-notes.txt", "text/plain")]);
        let binary = user_item(vec![file("2-4-blob.bin", "application/octet-stream")]);
        assert_eq!(
            item_estimate(dir.path(), &pdf, false).tokens(),
            base(&pdf) + 3 * 3000
        );
        assert_eq!(
            item_estimate(dir.path(), &text, false).tokens(),
            base(&text) + 1000
        );
        assert_eq!(
            item_estimate(dir.path(), &binary, false).tokens(),
            base(&binary)
        );
    }

    #[test]
    fn a_pdf_part_that_does_not_start_like_one_counts_as_any_other_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::create_dir(dir.path().join("files")).expect("files dir");
        fs::write(dir.path().join("files/2-1-notes.pdf"), "a".repeat(4000)).expect("text");
        fs::write(dir.path().join("files/2-2-blob.pdf"), vec![0xff; 4000]).expect("binary");
        let text = user_item(vec![file("2-1-notes.pdf", PDF)]);
        let binary = user_item(vec![file("2-2-blob.pdf", PDF)]);
        let missing = user_item(vec![file("2-3-gone.pdf", PDF)]);
        assert_eq!(
            item_estimate(dir.path(), &text, false).tokens(),
            base(&text) + 1000
        );
        assert_eq!(
            item_estimate(dir.path(), &binary, false).tokens(),
            base(&binary)
        );
        assert_eq!(
            item_estimate(dir.path(), &missing, false).tokens(),
            base(&missing)
        );
    }

    #[test]
    fn an_assistant_item_counts_the_native_output_alone() {
        let assistant = Item::Assistant(crate::store::AssistantRecord {
            cut_call: false,
            boot_id: None,
            at: String::new(),
            id: 3,
            turn: 1,
            step: 1,
            provider: "p".into(),
            dialect: Dialect::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: "m".into(),
            parts: vec![crate::store::NeutralPart::Text {
                text: "x".repeat(4000),
            }],
            native: crate::store::Native {
                dialect: Dialect::Anthropic,
                json: json!([{"type": "text", "text": "short"}]),
            },
            stop: crate::protocol::Stop::End,
            usage: Usage::default(),
            cred: None,
        });
        // [{"text":"short","type":"text"}] is 32 bytes.
        assert_eq!(
            item_estimate(Path::new("/nonexistent"), &assistant, false).tokens(),
            8
        );
    }

    fn not_called() -> Estimate {
        unreachable!("a counted step needs no whole estimate")
    }

    #[test]
    fn projections_add_appended_items_to_the_last_step() {
        let mut accounting = Accounting::default();
        let whole = || {
            let mut estimate = Estimate::default();
            estimate.bytes(4000);
            estimate
        };
        assert_eq!(
            accounting.projected(whole),
            Projection {
                tokens: 1000,
                estimated: true
            }
        );
        let usage = Usage {
            input_tokens: 5000,
            output_tokens: 300,
            ..Usage::default()
        };
        accounting.step(&usage, false, None);
        let mut result = Estimate::default();
        result.bytes(400);
        accounting.append(result);
        accounting.append(result);
        assert_eq!(
            accounting.projected(not_called),
            Projection {
                tokens: 5300 + 200,
                estimated: false
            }
        );
        accounting.step(&usage, true, None);
        assert_eq!(
            accounting.projected(not_called),
            Projection {
                tokens: 5300,
                estimated: true
            }
        );
        accounting.set(4000);
        accounting.append(result);
        assert_eq!(
            accounting.projected(not_called),
            Projection {
                tokens: 4100,
                estimated: true
            }
        );
        accounting.reset();
        assert_eq!(accounting.projected(whole).tokens, 1000);
    }

    #[test]
    fn a_server_that_truncates_silently_is_counted_by_the_history_held() {
        let mut accounting = Accounting::default();
        let truncated = Usage {
            input_tokens: 1026,
            output_tokens: 40,
            ..Usage::default()
        };
        accounting.step(&truncated, false, Some(3040));
        assert_eq!(
            accounting.projected(not_called),
            Projection {
                tokens: 3040,
                estimated: true
            }
        );
        accounting.step(&truncated, false, Some(500));
        assert_eq!(
            accounting.projected(not_called),
            Projection {
                tokens: 1066,
                estimated: false
            }
        );
    }

    #[test]
    fn ceilings() {
        let anthropic = |caps: &CapabilitySet, effort, percent| {
            ceiling(Dialect::Anthropic, caps, effort, percent)
        };
        let mut caps = CapabilitySet::defaults(Dialect::Anthropic);
        caps.window = 1_000_000;
        caps.max_tokens = Some(32_000);
        assert_eq!(anthropic(&caps, None, 85), 850_000);
        assert_eq!(anthropic(&caps, None, 100), 1_000_000 - 32_000 - 4096);
        caps.compact_at = Some(370_000);
        assert_eq!(anthropic(&caps, None, 85), 370_000);
        assert_eq!(anthropic(&caps, None, 20), 200_000);
        caps.compact_at = Some(0);
        assert_eq!(anthropic(&caps, None, 85), 850_000);
        caps.window = 32_768;
        caps.max_tokens = Some(8192);
        caps.compact_at = Some(370_000);
        assert_eq!(anthropic(&caps, None, 85), 32_768 - 8192 - 4096);
        caps.compact_at = None;
        assert_eq!(anthropic(&caps, None, 85), 32_768 - 8192 - 4096);
        let mut budget = caps.clone();
        budget.thinking = Thinking::Budget;
        budget.window = 40_000;
        assert_eq!(
            anthropic(&budget, Some(Effort::Max), 100),
            40_000 - 35_840 - 4096
        );
        assert_eq!(
            anthropic(&budget, Some(Effort::Low), 100),
            40_000 - 8192 - 4096
        );
        budget.max_output = Some(6144);
        assert_eq!(
            anthropic(&budget, Some(Effort::Low), 100),
            40_000 - 6144 - 4096
        );
        assert_eq!(anthropic(&budget, Some(Effort::High), 100), 0);
        let mut chat = CapabilitySet::defaults(Dialect::Chat);
        chat.window = 32_768;
        assert_eq!(ceiling(Dialect::Chat, &chat, None, 100), 32_768 - 4096);
        let projection = Projection {
            tokens: 10,
            estimated: true,
        };
        assert_eq!(
            projection.context_usage(Dialect::Chat, &chat, None, None),
            ContextUsage {
                tokens: 10,
                window: 32_768,
                ceiling: 32_768,
                estimated: true
            }
        );
        assert_eq!(
            projection
                .context_usage(Dialect::Chat, &chat, None, Some(50))
                .ceiling,
            16_384
        );
    }

    #[test]
    fn usage_is_normalized_per_dialect() {
        let anthropic = normalize_usage(
            Dialect::Anthropic,
            &json!({"input_tokens": 10, "cache_read_input_tokens": 1000,
                    "cache_creation_input_tokens": 200, "output_tokens": 55}),
        );
        assert_eq!(
            anthropic,
            Usage {
                input_tokens: 1210,
                output_tokens: 55,
                cache_read_tokens: 1000,
                cache_write_tokens: 200,
                reasoning_tokens: None,
            }
        );
        let responses = normalize_usage(
            Dialect::Responses,
            &json!({"input_tokens": 1210, "input_tokens_details": {"cached_tokens": 1000},
                    "output_tokens": 55, "output_tokens_details": {"reasoning_tokens": 40},
                    "total_tokens": 1265}),
        );
        assert_eq!(
            responses,
            Usage {
                input_tokens: 1210,
                output_tokens: 55,
                cache_read_tokens: 1000,
                cache_write_tokens: 0,
                reasoning_tokens: Some(40),
            }
        );
        let chat = normalize_usage(
            Dialect::Chat,
            &json!({"prompt_tokens": 900, "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 512, "cache_write_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 0}}),
        );
        assert_eq!(
            chat,
            Usage {
                input_tokens: 900,
                output_tokens: 20,
                cache_read_tokens: 512,
                cache_write_tokens: 64,
                reasoning_tokens: Some(0),
            }
        );
        let deepseek = normalize_usage(
            Dialect::Chat,
            &json!({"prompt_tokens": 900, "completion_tokens": 20, "prompt_cache_hit_tokens": 800}),
        );
        assert_eq!(deepseek.cache_read_tokens, 800);
        assert_eq!(deepseek.reasoning_tokens, None);
        assert_eq!(
            normalize_usage(Dialect::Chat, &json!(null)),
            Usage::default()
        );
    }
}
