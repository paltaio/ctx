//! Transcript items as clients see them: in `item.added` with attachment
//! sizes only, and in `session.history` pages with attachment data.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::base64;
use crate::log;
use crate::protocol::{
    AssistantItem, AssistantPart, CompactionItem, HistoryItem, ItemPart, PROTO_VERSION,
    ToolResultItem, UserItem,
};
use crate::store::{self, HistoryInfo, Item, NeutralPart, StateDir, StoreError, StoredPart};
use crate::transport::Encoded;

/// Bytes kept free in a frame around an item or a page of items.
const FRAME_SLACK: u64 = 65_536;
/// The most of `limit_bytes` a page's buffer is allocated for up front;
/// larger pages grow it as items are added.
const PAGE_CAPACITY: u64 = 256 << 10;
/// What `"data":"",` adds to an image or file part, besides the base64.
const DATA_FIELD: u64 = 10;

/// How image and file parts carry their content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attachments {
    /// The decoded size only.
    Sizes,
    /// The decoded size and the base64 data.
    Data,
}

/// The largest item, and the largest `limit_bytes`, a frame of
/// `max_frame_bytes` leaves room for.
pub(crate) fn item_limit(max_frame_bytes: u64) -> u64 {
    max_frame_bytes.saturating_sub(FRAME_SLACK)
}

/// A transcript item as clients see it, fitted to a frame, with its JSON
/// length. Attachment data, when asked for, is read by [`Fitted::load`].
pub(crate) struct Fitted {
    item: HistoryItem,
    len: u64,
    reads: Vec<Read>,
}

/// Attachment data still to read into content part `index`.
struct Read {
    index: usize,
    path: PathBuf,
    bytes: u64,
}

/// Converts a transcript record. Opaque provider data stays out. When the
/// item does not fit in [`item_limit`], its largest parts are replaced by
/// `omitted` parts until it does; the lengths of attachment data count
/// before the data is read.
pub(crate) fn fit(
    dir: &Path,
    record: Item,
    attachments: Attachments,
    max_frame_bytes: u64,
) -> Fitted {
    let limit = item_limit(max_frame_bytes);
    match record {
        Item::User(r) => {
            let (content, reads) = content(dir, r.content, attachments);
            shrink(content, reads, limit, |content| {
                HistoryItem::User(UserItem {
                    id: r.id,
                    turn: r.turn,
                    at: r.at.clone(),
                    origin: r.origin,
                    content,
                    child: r.child.clone(),
                    child_turn: r.child_turn,
                })
            })
        }
        Item::Assistant(r) => {
            let parts = r.parts.into_iter().map(assistant_part).collect();
            shrink(parts, Vec::new(), limit, |parts| {
                HistoryItem::Assistant(AssistantItem {
                    id: r.id,
                    turn: r.turn,
                    at: r.at.clone(),
                    provider: r.provider.clone(),
                    model: r.model.clone(),
                    parts,
                    stop: r.stop,
                })
            })
        }
        Item::ToolResult(r) => {
            let (content, reads) = content(dir, r.content, attachments);
            shrink(content, reads, limit, |content| {
                HistoryItem::ToolResult(ToolResultItem {
                    id: r.id,
                    turn: r.turn,
                    at: r.at.clone(),
                    call_id: r.call_id.clone(),
                    name: r.name.clone(),
                    ok: r.ok,
                    content,
                    spill: r.spill.clone(),
                })
            })
        }
        Item::Compaction(r) => {
            let item = HistoryItem::Compaction(CompactionItem {
                id: r.id,
                turn: r.turn,
                at: r.at,
                replaces: r.replaces,
                summary: r.summary,
                retained_client_messages: r.retained_client_messages,
                trigger: r.trigger,
                tokens_before: r.tokens_before,
                tokens_after: r.tokens_after,
            });
            fit_compaction(item, limit)
        }
    }
}

const SUMMARY_TRUNCATED: &str = "\n[summary truncated to fit frame limit]";

fn fit_compaction(mut item: HistoryItem, limit: u64) -> Fitted {
    let mut len = counted(&item);
    if len > limit
        && let HistoryItem::Compaction(c) = &mut item
    {
        // Removing a trailing entry also removes its preceding comma.
        while len > limit && c.retained_client_messages.len() > 1 {
            if let Some(message) = c.retained_client_messages.pop() {
                len -= counted(&message) + 1;
            }
        }
        if len > limit && !c.retained_client_messages.is_empty() {
            c.retained_client_messages.clear();
            len = counted(&item);
        }
    }
    if len > limit
        && let HistoryItem::Compaction(c) = &mut item
    {
        // The fixed fields and the marker fit even in the smallest frame.
        let fixed = len - counted(&c.summary) + counted(&SUMMARY_TRUNCATED);
        let mut available = limit.saturating_sub(fixed);
        let mut low = 0;
        let mut high = c.summary.len();
        // Count only the untested slice, excluding its two JSON quotes.
        while low < high {
            let mid = c.summary.ceil_char_boundary(low + (high - low).div_ceil(2));
            let chunk = &c.summary[low..mid];
            let bytes = counted(&chunk) - 2;
            if bytes <= available {
                low = mid;
                available -= bytes;
            } else {
                high = c.summary.floor_char_boundary(mid - 1);
            }
        }
        c.summary.truncate(low);
        c.summary.push_str(SUMMARY_TRUNCATED);
        len = counted(&item);
    }
    Fitted {
        item,
        len,
        reads: Vec::new(),
    }
}

impl Fitted {
    /// The item's JSON length, attachment data included.
    pub(crate) fn json_len(&self) -> u64 {
        self.len
    }

    /// Reads the attachment data and returns the item with its JSON
    /// length. An attachment that cannot be read has no data and size 0.
    pub(crate) fn load(self) -> (HistoryItem, u64) {
        let Self {
            mut item,
            mut len,
            reads,
        } = self;
        let mut changed = false;
        if let HistoryItem::User(UserItem { content, .. })
        | HistoryItem::ToolResult(ToolResultItem { content, .. }) = &mut item
        {
            for read in reads {
                let (data, size) = match fs::read(&read.path) {
                    Ok(bytes) => (Some(base64::encode(&bytes)), bytes.len() as u64),
                    Err(e) => {
                        log::warn(format_args!("{}: {e}", read.path.display()));
                        (None, 0)
                    }
                };
                changed |= data.is_none() || size != read.bytes;
                if let Some(
                    ItemPart::Image {
                        data: slot, bytes, ..
                    }
                    | ItemPart::File {
                        data: slot, bytes, ..
                    },
                ) = content.get_mut(read.index)
                {
                    *slot = data;
                    *bytes = size;
                }
            }
        }
        if changed {
            len = counted(&item);
        }
        (item, len)
    }
}

/// A part that can stand in for a part left out of an item.
trait Part: Serialize {
    fn omitted(bytes: u64) -> Self;
}

impl Part for ItemPart {
    fn omitted(bytes: u64) -> Self {
        Self::Omitted { bytes }
    }
}

impl Part for AssistantPart {
    fn omitted(bytes: u64) -> Self {
        Self::Omitted { bytes }
    }
}

/// Builds the item from `parts` with `make`, replacing its largest parts
/// with `omitted` parts until its JSON is at most `limit` bytes. Each part
/// counts with the data `reads` will add; an omitted part's read is
/// dropped.
fn shrink<P: Part>(
    mut parts: Vec<P>,
    mut reads: Vec<Read>,
    limit: u64,
    make: impl Fn(Vec<P>) -> HistoryItem,
) -> Fitted {
    let mut lens: Vec<u64> = parts.iter().map(counted).collect();
    for read in &reads {
        if let Some(len) = lens.get_mut(read.index) {
            *len += DATA_FIELD + read.bytes.div_ceil(3) * 4;
        }
    }
    let separators = (parts.len() as u64).saturating_sub(1);
    let mut len = counted(&make(Vec::new())) + lens.iter().sum::<u64>() + separators;
    let mut kept = vec![true; parts.len()];
    while len > limit {
        let largest = lens
            .iter()
            .zip(&kept)
            .enumerate()
            .filter(|(_, (_, kept))| **kept)
            .max_by_key(|(_, (bytes, _))| **bytes)
            .map(|(index, (bytes, _))| (index, *bytes));
        let Some((index, bytes)) = largest else {
            break;
        };
        let omitted = P::omitted(bytes);
        len = len.saturating_sub(bytes) + counted(&omitted);
        if let Some(part) = parts.get_mut(index) {
            *part = omitted;
        }
        if let Some(kept) = kept.get_mut(index) {
            *kept = false;
        }
        reads.retain(|read| read.index != index);
    }
    Fitted {
        item: make(parts),
        len,
        reads,
    }
}

/// Content parts with attachment sizes, and the attachment data to read
/// when it is asked for.
fn content(
    dir: &Path,
    parts: Vec<StoredPart>,
    attachments: Attachments,
) -> (Vec<ItemPart>, Vec<Read>) {
    let mut reads = Vec::new();
    let mut size = |index: usize, file: &str| {
        let path = attachment_path(dir, file)?;
        let bytes = fs::metadata(&path)
            .map_err(|e| log::warn(format_args!("{}: {e}", path.display())))
            .ok()?
            .len();
        if attachments == Attachments::Data {
            reads.push(Read { index, path, bytes });
        }
        Some(bytes)
    };
    let content = parts
        .into_iter()
        .enumerate()
        .map(|(index, part)| match part {
            StoredPart::Text { text } => ItemPart::Text { text },
            StoredPart::Image { media_type, file } => ItemPart::Image {
                media_type,
                data: None,
                bytes: size(index, &file).unwrap_or(0),
            },
            StoredPart::File {
                name,
                media_type,
                file,
            } => ItemPart::File {
                name,
                media_type,
                data: None,
                bytes: size(index, &file).unwrap_or(0),
            },
        })
        .collect();
    (content, reads)
}

fn assistant_part(part: NeutralPart) -> AssistantPart {
    match part {
        NeutralPart::Text { text } => AssistantPart::Text { text },
        NeutralPart::Reasoning { summary, .. } => AssistantPart::Reasoning {
            summary: summary.unwrap_or_default(),
        },
        NeutralPart::ToolCall {
            call_id,
            name,
            args,
            ..
        } => AssistantPart::ToolCall {
            call_id,
            name,
            args: call_args(&args),
        },
    }
}

/// A tool call's arguments as clients see them: the JSON object the
/// stored text parses to, else the text itself.
pub(crate) fn call_args(args: &str) -> Value {
    match serde_json::from_slice::<Value>(args.as_bytes()) {
        Ok(object @ Value::Object(_)) => object,
        _ => Value::String(args.to_owned()),
    }
}

/// Attachments live directly under `files/`; a stored path that leads
/// anywhere else names nothing.
fn attachment_path(dir: &Path, file: &str) -> Option<PathBuf> {
    let name = file.strip_prefix("files/");
    let plain = name.filter(|n| !n.is_empty() && *n != "." && *n != ".." && !n.contains('/'));
    if plain.is_none() {
        log::warn(format_args!(
            "{}: the attachment {file:?} is not under files/",
            dir.display()
        ));
    }
    plain.map(|name| dir.join("files").join(name))
}

/// Counts the bytes written to it.
struct Counter(u64);

impl io::Write for Counter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The length of a value's JSON.
fn counted(value: &impl Serialize) -> u64 {
    let mut counter = Counter(0);
    match serde_json::to_writer(&mut counter as &mut dyn io::Write, value) {
        Ok(()) => counter.0,
        Err(_) => 0,
    }
}

/// A `session.history` response frame as its items are fitted: the
/// envelope, then each item, separated by commas.
struct Frame {
    buf: Vec<u8>,
    items: usize,
    /// The JSON length of the items, one byte per separator included.
    bytes: u64,
    limit: u64,
    failed: Option<serde_json::Error>,
}

impl Frame {
    fn new(id: &str, limit_bytes: u32) -> Self {
        let limit = u64::from(limit_bytes);
        let mut frame = Self {
            buf: Vec::with_capacity(
                usize::try_from(limit.min(PAGE_CAPACITY) + FRAME_SLACK).unwrap_or(0),
            ),
            items: 0,
            bytes: 0,
            limit,
            failed: None,
        };
        frame.buf.extend_from_slice(
            format!("{{\"kind\":\"res\",\"v\":{PROTO_VERSION},\"id\":").as_bytes(),
        );
        frame.write(&id);
        frame
            .buf
            .extend_from_slice(b",\"ok\":true,\"data\":{\"items\":[");
        frame
    }

    fn write(&mut self, value: &impl Serialize) {
        if let Err(e) = serde_json::to_writer(&mut self.buf as &mut dyn io::Write, value) {
            self.failed.get_or_insert(e);
        }
    }

    /// Adds the item when it joins the page: always into an empty page,
    /// otherwise when the page stays within its limit.
    fn take(&mut self, fitted: Fitted) -> bool {
        if self.items > 0 && self.bytes + 1 + fitted.json_len() > self.limit {
            return false;
        }
        let (item, len) = fitted.load();
        if self.items > 0 {
            self.buf.push(b',');
            self.bytes += 1;
        }
        self.write(&item);
        self.bytes += len;
        self.items += 1;
        self.failed.is_none()
    }

    fn finish(mut self, info: &HistoryInfo) -> Result<Encoded, PageError> {
        if let Some(e) = self.failed {
            return Err(PageError::Encode(e));
        }
        self.buf.extend_from_slice(
            format!(
                "],\"more\":{},\"first_item\":{},\"last_item\":{}}}}}",
                info.more, info.first_item, info.last_item
            )
            .as_bytes(),
        );
        let text = String::from_utf8(self.buf)
            .map_err(|e| PageError::Encode(serde::ser::Error::custom(e)))?;
        Ok(Encoded::from_string(text))
    }
}

/// Why a page has no frame.
#[derive(Debug)]
pub(crate) enum PageError {
    Store(StoreError),
    Encode(serde_json::Error),
}

impl From<StoreError> for PageError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

/// The `session.history` request a page answers.
#[derive(Debug)]
pub(crate) struct PageRequest<'a> {
    pub(crate) sid: &'a str,
    pub(crate) request_id: &'a str,
    pub(crate) after: u64,
    pub(crate) limit_bytes: u32,
}

/// One `session.history` page, as the response frame to the request: the
/// items with an id above `after`, from every segment still on disk, until
/// the next item would take the page over `limit_bytes`. Each item is
/// written into the frame as it is read, and attachment data is read only
/// for the items the page takes. Also returns the read's [`HistoryInfo`].
pub(crate) fn page(
    state: &StateDir,
    request: &PageRequest<'_>,
    max_frame_bytes: u64,
) -> Result<(Encoded, HistoryInfo), PageError> {
    let dir = state.session(request.sid)?;
    let (frame, info) = store::read_history(
        state,
        request.sid,
        request.after,
        || Frame::new(request.request_id, request.limit_bytes),
        |frame, record| frame.take(fit(&dir, record, Attachments::Data, max_frame_bytes)),
    )?;
    Ok((frame.finish(&info)?, info))
}

#[cfg(test)]
mod tests {
    use std::sync::{PoisonError, RwLockReadGuard};

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;
    use crate::protocol::{Dialect, OkFrame, Origin, SessionHistoryOk, Stop, Usage};
    use crate::store::{
        AssistantRecord, Attachment, InputPart, Native, NewProvider, NewSession, StoredSystem,
        StoredSystemMode, SupervisorLock, SupervisorMode, UserRecord, WorkerSession,
    };

    const MAX_FRAME: u64 = 8 << 20;

    /// A session open for writing. While it lives, no test forks.
    struct Fixture {
        _tmp: TempDir,
        sup: SupervisorLock,
        sid: String,
        worker: WorkerSession,
        _forks: RwLockReadGuard<'static, ()>,
    }

    impl Fixture {
        fn new() -> Self {
            let forks = crate::FORKS.read().unwrap_or_else(PoisonError::into_inner);
            let tmp = tempfile::tempdir().expect("temp dir");
            let state = StateDir::new(tmp.path().join("state"));
            let sup = SupervisorLock::acquire(state, SupervisorMode::Serve).expect("lock");
            let created = sup
                .create_session(NewSession {
                    initial_told: crate::store::Told::default(),
                    initial_listener: crate::store::ListenerState::default(),
                    parent: None,
                    root: None,
                    depth: 0,
                    cwd: PathBuf::from("/root"),
                    provider: NewProvider::Profile("anthropic".into()),
                    model: "claude-sonnet-5-5".into(),
                    effort: None,
                    system: StoredSystem {
                        mode: StoredSystemMode::Default,
                        text: None,
                    },
                    compaction: true,
                    subagents: true,
                    tools: Vec::new(),
                    title: None,
                    context: "<environment>\n</environment>".into(),
                    input: None,
                })
                .expect("session is created");
            let sid = created.summary.session().to_owned();
            let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker opens");
            Self {
                _tmp: tmp,
                sup,
                sid,
                worker,
                _forks: forks,
            }
        }

        fn append(&mut self, parts: Vec<InputPart>) -> Item {
            self.worker
                .append_input(1, Origin::Client, parts, None)
                .expect("user item")
        }

        fn page(&self, after: u64, limit_bytes: u32) -> SessionHistoryOk {
            let request = PageRequest {
                sid: &self.sid,
                request_id: "h1",
                after,
                limit_bytes,
            };
            let (frame, info) = page(self.sup.state(), &request, MAX_FRAME).expect("history");
            assert!(info.skipped.is_empty());
            let mut frame: Value = serde_json::from_str(frame.as_str()).expect("the frame is JSON");
            serde_json::from_value(frame["data"].take()).expect("a history page")
        }
    }

    fn text(text: &str) -> Vec<InputPart> {
        vec![InputPart::Text(text.into())]
    }

    fn image(data: &[u8]) -> InputPart {
        InputPart::Image {
            media_type: "image/png".into(),
            file: Attachment {
                n: 2,
                name: "a.png".into(),
                data: data.to_vec(),
            },
        }
    }

    fn ids(page: &SessionHistoryOk) -> Vec<u64> {
        page.items
            .iter()
            .map(|item| match item {
                HistoryItem::User(u) => u.id,
                HistoryItem::Assistant(a) => a.id,
                HistoryItem::ToolResult(t) => t.id,
                HistoryItem::Compaction(c) => c.id,
                HistoryItem::Unknown => 0,
            })
            .collect()
    }

    #[test]
    fn compaction_fits_the_serialized_item_before_cutting_the_summary() {
        use crate::protocol::{CompactionTrigger, ItemRange, RetainedClientMessage};

        let record = CompactionItem {
            id: 9,
            turn: 3,
            at: "2026-10-20T14:00:00.000Z".into(),
            replaces: ItemRange { from: 2, to: 8 },
            summary: "a\"\n\u{754c}\u{1}".repeat(50),
            retained_client_messages: (2..5)
                .map(|id| RetainedClientMessage {
                    id,
                    text: format!("message \"{id}\""),
                })
                .collect(),
            trigger: CompactionTrigger::Auto,
            tokens_before: 1234,
            tokens_after: 500,
        };
        let item = HistoryItem::Compaction(record.clone());
        for keep in 0..=3 {
            let mut expected = record.clone();
            expected.retained_client_messages.truncate(keep);
            let expected = HistoryItem::Compaction(expected);
            let limit = counted(&expected);
            let (wire, bytes) = fit_compaction(item.clone(), limit).load();
            assert_eq!(wire, expected);
            assert_eq!(bytes, limit);
        }
        let mut bare = record.clone();
        bare.retained_client_messages.clear();
        let limit = counted(&HistoryItem::Compaction(bare)) - 1;
        assert!(counted(&record.summary) < limit);
        let (wire, bytes) = fit_compaction(item, limit).load();
        assert_eq!(bytes, counted(&wire));
        assert!(bytes <= limit);
        let HistoryItem::Compaction(wire) = wire else {
            unreachable!()
        };
        assert!(wire.retained_client_messages.is_empty());
        let prefix = wire
            .summary
            .strip_suffix(SUMMARY_TRUNCATED)
            .expect("marker");
        assert!(record.summary.starts_with(prefix));
    }

    #[test]
    fn item_added_carries_sizes_and_history_carries_data() {
        let mut fx = Fixture::new();
        let added = fx.append(vec![InputPart::Text("see".into()), image(b"12345")]);
        let dir = fx.worker.dir().to_owned();
        let (sized, _) = fit(&dir, added, Attachments::Sizes, MAX_FRAME).load();
        let HistoryItem::User(sized) = sized else {
            unreachable!("a user record gives a user item");
        };
        assert_eq!(
            sized.content,
            [
                ItemPart::Text { text: "see".into() },
                ItemPart::Image {
                    media_type: "image/png".into(),
                    data: None,
                    bytes: 5,
                },
            ]
        );
        let page = fx.page(1, 262_144);
        let [HistoryItem::User(full)] = page.items.as_slice() else {
            unreachable!("one user item: {page:?}");
        };
        assert_eq!(
            full.content[1],
            ItemPart::Image {
                media_type: "image/png".into(),
                data: Some("MTIzNDU=".into()),
                bytes: 5,
            }
        );
    }

    #[test]
    fn the_length_with_data_is_known_before_the_data_is_read() {
        let mut fx = Fixture::new();
        let mut parts = text("see");
        parts.extend([image(b"1"), image(b"12"), image(b"123456789")]);
        let added = fx.append(parts);
        let dir = fx.worker.dir().to_owned();
        let fitted = fit(&dir, added, Attachments::Data, MAX_FRAME);
        let predicted = fitted.json_len();
        let (item, len) = fitted.load();
        assert_eq!((predicted, len), (counted(&item), counted(&item)));
    }

    #[test]
    fn the_largest_parts_are_omitted_until_the_item_fits() {
        let big = "a".repeat(40_000);
        let small = "b".repeat(30_000);
        let record = UserRecord {
            told: crate::store::Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: "2026-10-20T14:00:00.000Z".into(),
            id: 3,
            turn: 1,
            origin: Origin::Client,
            content: vec![
                StoredPart::Text {
                    text: small.clone(),
                },
                StoredPart::Text { text: big.clone() },
            ],
            q: vec![1],
            child: None,
            child_turn: None,
        };
        let fitted = fit(
            Path::new("/nonexistent"),
            Item::User(record),
            Attachments::Sizes,
            FRAME_SLACK + 50_000,
        );
        let (item, len) = fitted.load();
        assert_eq!(len, counted(&item));
        let HistoryItem::User(user) = item else {
            unreachable!("a user record gives a user item");
        };
        let big_len = counted(&ItemPart::Text { text: big });
        assert_eq!(
            user.content,
            [
                ItemPart::Text { text: small },
                ItemPart::Omitted { bytes: big_len },
            ]
        );
    }

    #[test]
    fn assistant_items_send_readable_parts_and_object_args_only() {
        let call = |id: &str, args: &str| NeutralPart::ToolCall {
            call_id: id.into(),
            name: "shell".into(),
            args: args.into(),
        };
        let record = AssistantRecord {
            cut_call: false,
            boot_id: None,
            at: "2026-10-20T14:00:00.000Z".into(),
            id: 4,
            turn: 1,
            step: 1,
            provider: "anthropic".into(),
            dialect: Dialect::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: "claude-sonnet-5-5".into(),
            parts: vec![
                NeutralPart::Reasoning { summary: None },
                NeutralPart::Text {
                    text: "Running make.".into(),
                },
                call("a", r#"{"command":"make"}"#),
                call("b", r#"{"command": mak"#),
                call("c", "[1, 2]"),
                call("d", r#""{\"command\":\"make\"}""#),
            ],
            native: Native {
                dialect: Dialect::Anthropic,
                json: json!([{"type": "text", "text": "native copy"}]),
            },
            stop: Stop::ToolUse,
            usage: Usage::default(),
            cred: None,
        };
        let (seen, _) = fit(
            Path::new("/nonexistent"),
            Item::Assistant(record),
            Attachments::Data,
            MAX_FRAME,
        )
        .load();
        assert_eq!(
            serde_json::to_value(&seen).expect("encodes"),
            json!({
                "kind": "assistant", "id": 4, "turn": 1, "at": "2026-10-20T14:00:00.000Z",
                "provider": "anthropic", "model": "claude-sonnet-5-5",
                "parts": [
                    {"type": "reasoning", "summary": ""},
                    {"type": "text", "text": "Running make."},
                    {"type": "tool_call", "call_id": "a", "name": "shell",
                     "args": {"command": "make"}},
                    {"type": "tool_call", "call_id": "b", "name": "shell",
                     "args": "{\"command\": mak"},
                    {"type": "tool_call", "call_id": "c", "name": "shell", "args": "[1, 2]"},
                    {"type": "tool_call", "call_id": "d", "name": "shell",
                     "args": "\"{\\\"command\\\":\\\"make\\\"}\""},
                ],
                "stop": "tool_use",
            })
        );
    }

    #[test]
    fn the_frame_is_the_ok_frame_encoding_of_its_page() {
        let mut fx = Fixture::new();
        fx.append(text("a"));
        fx.append(vec![InputPart::Text("see".into()), image(b"12345")]);
        fx.append(text("c \"quoted\" \u{e9}"));
        let id = "h\"1\\\u{e9}";
        for (after, limit) in [(0, 262_144), (1, 1), (0, 120), (1, 400), (4, 262_144)] {
            let request = PageRequest {
                sid: &fx.sid,
                request_id: id,
                after,
                limit_bytes: limit,
            };
            let (frame, _) = page(fx.sup.state(), &request, MAX_FRAME).expect("page");
            let mut value: Value = serde_json::from_str(frame.as_str()).expect("the frame is JSON");
            let parsed: SessionHistoryOk =
                serde_json::from_value(value["data"].take()).expect("a history page");
            let expected = Encoded::new(&OkFrame::new(id, &parsed)).expect("encodes");
            assert_eq!(
                frame.as_str(),
                expected.as_str(),
                "after {after}, limit {limit}"
            );
        }
    }

    #[test]
    fn pages_hold_whole_items_up_to_limit_bytes() {
        let mut fx = Fixture::new();
        for word in ["a", "b", "c", "d"] {
            fx.append(text(word));
        }
        let all = fx.page(0, 262_144);
        assert_eq!(ids(&all), [1, 2, 3, 4, 5]);
        assert!(!all.more);
        assert_eq!((all.first_item, all.last_item), (1, 5));

        let one = counted(&all.items[1]);
        let two = u32::try_from(2 * one + 1).expect("small");
        let first = fx.page(1, two);
        assert_eq!(ids(&first), [2, 3]);
        assert!(first.more);
        assert_eq!(ids(&fx.page(1, two - 1)), [2]);
        let second = fx.page(3, two);
        assert_eq!(ids(&second), [4, 5]);
        assert!(!second.more);

        let alone = fx.page(0, 1);
        assert_eq!(ids(&alone), [1]);
        assert!(alone.more);
        assert!(fx.page(5, two).items.is_empty());
    }

    #[test]
    fn attachment_data_counts_toward_the_page_before_it_is_read() {
        let mut fx = Fixture::new();
        fx.append(text("a"));
        fx.append(vec![image(&[7; 3000])]);
        let page = fx.page(1, 262_144);
        assert_eq!(ids(&page), [2, 3]);
        let first = counted(&page.items[0]);
        let without_data = counted(&page.items[1]) - 4000 - DATA_FIELD;
        let limit = u32::try_from(first + 1 + without_data).expect("small");
        let one = fx.page(1, limit);
        assert_eq!(ids(&one), [2]);
        assert!(one.more);
    }

    #[test]
    fn an_attachment_removed_before_the_read_is_sent_without_data() {
        let mut fx = Fixture::new();
        fx.append(vec![InputPart::Text("see".into()), image(b"12345")]);
        let files = fx.worker.dir().join("files");
        for entry in fs::read_dir(&files).expect("files") {
            fs::remove_file(entry.expect("entry").path()).expect("removed");
        }
        let page = fx.page(1, 262_144);
        let [HistoryItem::User(user)] = page.items.as_slice() else {
            unreachable!("one user item: {page:?}");
        };
        assert_eq!(
            user.content[1],
            ItemPart::Image {
                media_type: "image/png".into(),
                data: None,
                bytes: 0,
            }
        );
    }

    #[test]
    fn a_stored_path_outside_files_names_nothing() {
        let dir = Path::new("/s");
        assert_eq!(
            attachment_path(dir, "files/q1-1-a.png"),
            Some(PathBuf::from("/s/files/q1-1-a.png"))
        );
        for bad in [
            "files/",
            "files/..",
            "files/.",
            "files/../x",
            "../x",
            "/etc/x",
            "x",
        ] {
            assert_eq!(attachment_path(dir, bad), None, "{bad}");
        }
    }
}
