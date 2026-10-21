//! What a worker tells its supervisor and clients about the session: the
//! `internal.state` report, the attach snapshot and `item.added` items.

use std::fs;
use std::path::Path;

use crate::internal::State;
use crate::protocol::{HistoryItem, ItemPart, Snapshot, UserItem};
use crate::store::{StoredPart, Summary, UserRecord};

/// Bytes kept free in a frame around an item.
const FRAME_SLACK: u64 = 65_536;

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The full report of the session as its transcript stands.
pub(super) fn state(summary: &Summary, grants: u64) -> State {
    State {
        state: summary.state(),
        reason: summary.reason(),
        turn: summary.turn(),
        queued: count(summary.pending().len()),
        pending_callbacks: 0,
        title: summary.title().map(str::to_owned),
        preview: summary.preview().map(str::to_owned),
        model: summary.model().to_owned(),
        provider: summary.provider().name().to_owned(),
        totals: summary.totals(),
        last_item: summary.last_item(),
        context: None,
        grants,
    }
}

/// The attach snapshot; the supervisor sets `seq` when it subscribes the
/// connection.
pub(super) fn snapshot(summary: &Summary) -> Snapshot {
    Snapshot {
        session: summary.session().to_owned(),
        seq: 0,
        state: summary.state(),
        turn: summary.turn(),
        parent: summary.header().parent.clone(),
        provider: summary.provider().name().to_owned(),
        model: summary.model().to_owned(),
        effort: summary.effort(),
        compaction: summary.compaction(),
        last_item: summary.last_item(),
        queued: count(summary.pending().len()),
        usage: summary.totals().usage,
        context: None,
        pending: Vec::new(),
        inflight: None,
    }
}

/// A user item as `item.added` carries it: attachments as their sizes,
/// without data, and the largest parts replaced by `omitted` until the item
/// fits in a frame of `max_frame_bytes`.
pub(super) fn user_item(dir: &Path, record: &UserRecord, max_frame_bytes: u64) -> HistoryItem {
    let size = |file: &str| fs::metadata(dir.join(file)).map_or(0, |m| m.len());
    let mut content: Vec<ItemPart> = record
        .content
        .iter()
        .map(|part| match part {
            StoredPart::Text { text } => ItemPart::Text { text: text.clone() },
            StoredPart::Image { media_type, file } => ItemPart::Image {
                media_type: media_type.clone(),
                data: None,
                bytes: size(file),
            },
            StoredPart::File {
                name,
                media_type,
                file,
            } => ItemPart::File {
                name: name.clone(),
                media_type: media_type.clone(),
                data: None,
                bytes: size(file),
            },
        })
        .collect();
    let limit = max_frame_bytes.saturating_sub(FRAME_SLACK);
    let item = |content: Vec<ItemPart>| {
        HistoryItem::User(UserItem {
            id: record.id,
            turn: record.turn,
            at: record.at.clone(),
            origin: record.origin,
            content,
            child: record.child.clone(),
            child_turn: record.child_turn,
        })
    };
    while encoded_len(&item(content.clone())) > limit {
        let largest = content
            .iter()
            .enumerate()
            .filter(|(_, part)| !matches!(part, ItemPart::Omitted { .. }))
            .map(|(i, part)| (i, encoded_len(part)))
            .max_by_key(|&(_, len)| len);
        let Some((index, bytes)) = largest else {
            break;
        };
        content[index] = ItemPart::Omitted { bytes };
    }
    item(content)
}

fn encoded_len(value: &impl serde::Serialize) -> u64 {
    serde_json::to_vec(value).map_or(0, |bytes| bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Origin;

    fn record(content: Vec<StoredPart>) -> UserRecord {
        UserRecord {
            at: "2026-10-20T14:00:00.000Z".into(),
            id: 3,
            turn: 1,
            origin: Origin::Client,
            content,
            q: vec![1],
            child: None,
            child_turn: None,
        }
    }

    #[test]
    fn attachments_become_sizes() {
        let tmp = tempfile::tempdir().expect("temp dir");
        fs::create_dir(tmp.path().join("files")).expect("files dir");
        fs::write(tmp.path().join("files/q1-2-a.png"), b"12345").expect("write");
        let item = user_item(
            tmp.path(),
            &record(vec![
                StoredPart::Text { text: "see".into() },
                StoredPart::Image {
                    media_type: "image/png".into(),
                    file: "files/q1-2-a.png".into(),
                },
            ]),
            1 << 20,
        );
        let HistoryItem::User(user) = item else {
            unreachable!("a user record gives a user item");
        };
        assert_eq!(
            user.content,
            vec![
                ItemPart::Text { text: "see".into() },
                ItemPart::Image {
                    media_type: "image/png".into(),
                    data: None,
                    bytes: 5,
                },
            ]
        );
    }

    #[test]
    fn the_largest_parts_are_omitted_until_the_item_fits() {
        let big = "a".repeat(40_000);
        let small = "b".repeat(30_000);
        let item = user_item(
            Path::new("/nonexistent"),
            &record(vec![
                StoredPart::Text {
                    text: small.clone(),
                },
                StoredPart::Text { text: big.clone() },
            ]),
            FRAME_SLACK + 50_000,
        );
        let HistoryItem::User(user) = item else {
            unreachable!("a user record gives a user item");
        };
        let big_len = encoded_len(&ItemPart::Text { text: big });
        assert_eq!(
            user.content,
            vec![
                ItemPart::Text { text: small },
                ItemPart::Omitted { bytes: big_len },
            ]
        );
    }
}
