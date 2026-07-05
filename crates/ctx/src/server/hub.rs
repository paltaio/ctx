//! In-process fan-out of live session events to attached connections.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

use crate::wire::EventFrame;

/// Frames a subscriber may leave unread before it is dropped for lag. A
/// dropped subscriber loses nothing durable: every published frame is
/// already persisted, so reattaching with a backfill is lossless.
pub(super) const HUB_QUEUE: usize = 256;

/// Fans live events out to the subscribers of each session.
///
/// Publish invariant: a frame reaches [`EventHub::publish`] only after its
/// store append has returned. Attaching subscribers interleave live frames
/// with a store backfill and deduplicate by seq, which is only sound when
/// everything published is already readable from the log.
///
/// Each subscriber buffers at most [`HUB_QUEUE`] frames; one that falls
/// further behind is unsubscribed and sees its stream end.
#[derive(Debug, Default)]
pub struct EventHub {
    next_id: AtomicU64,
    subs: Mutex<HashMap<String, Vec<Entry>>>,
}

#[derive(Debug)]
struct Entry {
    id: u64,
    tx: mpsc::Sender<EventFrame>,
}

impl EventHub {
    /// Registers a subscriber for one session's live events.
    pub fn subscribe(self: &Arc<Self>, sid: &str) -> Subscription {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel(HUB_QUEUE);
        self.subs()
            .entry(sid.to_owned())
            .or_default()
            .push(Entry { id, tx });
        Subscription {
            hub: Arc::clone(self),
            sid: sid.to_owned(),
            id,
            rx,
        }
    }

    /// Delivers a frame to every subscriber of its session, dropping
    /// subscribers that are gone or lagging. See the type docs for the
    /// publish invariant and the lag policy.
    pub fn publish(&self, frame: &EventFrame) {
        let mut subs = self.subs();
        if let Some(entries) = subs.get_mut(&frame.sid) {
            entries.retain(|entry| match entry.tx.try_send(frame.clone()) {
                Ok(()) => true,
                Err(TrySendError::Full(_) | TrySendError::Closed(_)) => false,
            });
            if entries.is_empty() {
                subs.remove(&frame.sid);
            }
        }
    }

    fn unsubscribe(&self, sid: &str, id: u64) {
        let mut subs = self.subs();
        if let Some(entries) = subs.get_mut(sid) {
            entries.retain(|entry| entry.id != id);
            if entries.is_empty() {
                subs.remove(sid);
            }
        }
    }

    fn subs(&self) -> MutexGuard<'_, HashMap<String, Vec<Entry>>> {
        self.subs.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One subscriber's live feed for one session; unsubscribes on drop.
#[derive(Debug)]
pub struct Subscription {
    hub: Arc<EventHub>,
    sid: String,
    id: u64,
    rx: mpsc::Receiver<EventFrame>,
}

impl Subscription {
    /// Receives the next live frame; `None` once unsubscribed (including
    /// dropped for lag) and drained.
    pub async fn recv(&mut self) -> Option<EventFrame> {
        self.rx.recv().await
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        self.hub.unsubscribe(&self.sid, self.id);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use serde_json::json;

    use super::*;

    fn frame(sid: &str, seq: u64) -> EventFrame {
        EventFrame {
            v: 1,
            sid: sid.to_owned(),
            seq,
            r#type: "log".to_owned(),
            data: json!({"level": "info", "message": "m"}),
        }
    }

    #[tokio::test]
    async fn publish_reaches_only_that_sessions_subscribers() {
        let hub = Arc::new(EventHub::default());
        let mut a = hub.subscribe("s1");
        let mut b = hub.subscribe("s1");
        let mut other = hub.subscribe("s2");

        hub.publish(&frame("s1", 1));
        assert_eq!(a.recv().await.unwrap().seq, 1);
        assert_eq!(b.recv().await.unwrap().seq, 1);
        assert!(other.rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn lagging_subscriber_is_unsubscribed() {
        let hub = Arc::new(EventHub::default());
        let mut sub = hub.subscribe("s1");
        let queued = HUB_QUEUE as u64;
        for seq in 1..=queued + 1 {
            hub.publish(&frame("s1", seq));
        }
        assert!(hub.subs().is_empty());
        for seq in 1..=queued {
            assert_eq!(sub.recv().await.unwrap().seq, seq);
        }
        assert!(sub.recv().await.is_none());
    }

    #[tokio::test]
    async fn dropped_subscription_is_removed() {
        let hub = Arc::new(EventHub::default());
        let a = hub.subscribe("s1");
        let mut b = hub.subscribe("s1");
        drop(a);

        hub.publish(&frame("s1", 1));
        assert_eq!(b.recv().await.unwrap().seq, 1);
        drop(b);
        assert!(hub.subs().is_empty());
    }
}
