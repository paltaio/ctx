//! Client connections as the hub sees them, the handler each transport
//! thread runs, and the delivery of events to subscribers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::Sender;

use serde_json::Value;

use super::rows::Sessions;
use super::{ConnId, Msg, at_capacity, internal_error};
use crate::log;
use crate::protocol::{Event, EventFrame, Frame, ResFrame};
use crate::transport::{Encoded, Inbound, Outbound, QueueError};

/// The handler a connection's reader thread runs. It counts the requests
/// in flight and answers `denied` itself once `max_outstanding` are.
pub(super) fn handler(
    conn: ConnId,
    tx: Sender<Msg>,
    max_outstanding: u32,
    open: Option<Arc<AtomicU32>>,
) -> impl FnMut(Inbound) {
    let mut ready: Option<(Outbound, Arc<AtomicU32>)> = None;
    move |inbound| match inbound {
        Inbound::Ready { hello, outbound } => {
            let outstanding = Arc::new(AtomicU32::new(0));
            ready = Some((outbound.clone(), Arc::clone(&outstanding)));
            let _ = tx.send(Msg::Ready {
                conn,
                deltas: hello.deltas,
                outbound,
                outstanding,
            });
        }
        Inbound::Request(req) => {
            let Some((outbound, outstanding)) = &ready else {
                return;
            };
            if outstanding.load(Ordering::SeqCst) >= max_outstanding {
                let error =
                    at_capacity(format!("{max_outstanding} requests are already in flight"));
                let _ = outbound.send(&Frame::Res(ResFrame::err(req.id, error)));
                return;
            }
            outstanding.fetch_add(1, Ordering::SeqCst);
            let _ = tx.send(Msg::Request { conn, req });
        }
        Inbound::Closed => {
            if let Some(open) = &open {
                let _ = open.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
            }
            let _ = tx.send(Msg::Closed { conn });
        }
    }
}

#[derive(Debug)]
pub(super) struct Conn {
    outbound: Outbound,
    deltas: bool,
    outstanding: Arc<AtomicU32>,
    /// It stopped taking frames: its peer did not read fast enough.
    slow: bool,
}

impl Conn {
    pub(super) fn new(outbound: Outbound, deltas: bool, outstanding: Arc<AtomicU32>) -> Self {
        Self {
            outbound,
            deltas,
            outstanding,
            slow: false,
        }
    }

    /// Closes the connection after the frames already queued.
    pub(super) fn close(&self) {
        self.outbound.close();
    }
}

enum Delivery {
    Sent,
    TooLarge(usize),
    Lost,
}

#[derive(Debug, Default)]
pub(super) struct Conns {
    map: BTreeMap<ConnId, Conn>,
    /// Connections that became slow consumers since the hub last looked.
    slow: Vec<ConnId>,
    /// The stdin of each worker, for the answers to the requests it sends.
    /// Workers take no events.
    workers: BTreeMap<ConnId, Sender<String>>,
}

impl Conns {
    pub(super) fn add(&mut self, id: ConnId, conn: Conn) {
        self.map.insert(id, conn);
    }

    pub(super) fn remove(&mut self, id: ConnId) -> Option<Conn> {
        self.map.remove(&id)
    }

    /// Answers to requests from `id` go to a worker's stdin.
    pub(super) fn add_worker(&mut self, id: ConnId, stdin: Sender<String>) {
        self.workers.insert(id, stdin);
    }

    pub(super) fn remove_worker(&mut self, id: ConnId) {
        self.workers.remove(&id);
    }

    pub(super) fn take_slow(&mut self) -> Vec<ConnId> {
        std::mem::take(&mut self.slow)
    }

    /// Whether the connection is open and still takes frames.
    pub(super) fn is_live(&self, id: ConnId) -> bool {
        self.map.get(&id).is_some_and(|conn| !conn.slow)
    }

    fn deliver_encoded(&mut self, id: ConnId, frame: &Encoded) -> Delivery {
        let Some(conn) = self.map.get_mut(&id) else {
            return match self.workers.get(&id) {
                Some(stdin) if stdin.send(frame.as_str().to_owned()).is_ok() => Delivery::Sent,
                _ => Delivery::Lost,
            };
        };
        if conn.slow {
            return Delivery::Lost;
        }
        match conn.outbound.send_encoded(frame) {
            Ok(()) => Delivery::Sent,
            Err(QueueError::SlowConsumer) => {
                conn.slow = true;
                self.slow.push(id);
                Delivery::Lost
            }
            Err(QueueError::TooLarge { bytes }) => Delivery::TooLarge(bytes),
            Err(QueueError::Closed) => Delivery::Lost,
        }
    }

    /// Answers request `request` with `frame` and counts it out of the
    /// connection's requests in flight. A response that did not encode or
    /// is over the frame limit is replaced by an error.
    pub(super) fn answer(
        &mut self,
        id: ConnId,
        request: String,
        frame: Result<Encoded, serde_json::Error>,
    ) {
        let failed = match frame.map(|frame| self.deliver_encoded(id, &frame)) {
            Ok(Delivery::TooLarge(bytes)) => Some(format!(
                "the response of {bytes} bytes is over max_frame_bytes"
            )),
            Err(e) => Some(format!("cannot encode the response: {e}")),
            Ok(Delivery::Sent | Delivery::Lost) => None,
        };
        if let Some(message) = failed {
            let error = Frame::Res(ResFrame::err(request, internal_error(message)));
            if let Ok(error) = Encoded::new(&error) {
                self.deliver_encoded(id, &error);
            }
        }
        if let Some(conn) = self.map.get(&id) {
            let _ = conn
                .outstanding
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
        }
    }

    /// Answers a request with `res`, as [`Conns::answer`] does.
    pub(super) fn respond(&mut self, id: ConnId, res: ResFrame) {
        let request = res.id.clone();
        self.answer(id, request, Encoded::new(&Frame::Res(res)));
    }

    /// Sends an event that belongs to no session to every connection.
    pub(super) fn broadcast(&mut self, event: &Event) {
        let encoded =
            EventFrame::new("", 0, event).and_then(|frame| Encoded::new(&Frame::Event(frame)));
        let frame = match encoded {
            Ok(frame) => frame,
            Err(e) => {
                log::error(format_args!("cannot encode an event: {e}"));
                return;
            }
        };
        let ids: Vec<ConnId> = self.map.keys().copied().collect();
        for id in ids {
            self.deliver_encoded(id, &frame);
        }
    }

    fn wants_deltas(&self, id: ConnId) -> bool {
        self.map.get(&id).is_some_and(|conn| conn.deltas)
    }
}

/// Stamps the session's next `seq` on an event and sends it to the
/// session's subscribers, serialized once for all of them. Text and
/// reasoning deltas go only to connections that asked for them.
pub(super) fn publish(
    sessions: &mut Sessions,
    conns: &mut Conns,
    sid: &str,
    mut frame: EventFrame,
) {
    let Some(row) = sessions.rows.get_mut(sid) else {
        return;
    };
    row.seq += 1;
    frame.seq = row.seq;
    sid.clone_into(&mut frame.sid);
    let delta = matches!(frame.r#type.as_str(), "agent.text" | "agent.reasoning")
        && frame.data.get("final") != Some(&Value::Bool(true));
    let frame = match Encoded::new(&Frame::Event(frame)) {
        Ok(frame) => frame,
        Err(e) => {
            log::error(format_args!("session {sid}: cannot encode an event: {e}"));
            return;
        }
    };
    for &conn in &row.subscribers {
        if delta && !conns.wants_deltas(conn) {
            continue;
        }
        if let Delivery::TooLarge(bytes) = conns.deliver_encoded(conn, &frame) {
            log::warn(format_args!(
                "session {sid}: dropped an event of {bytes} bytes, over max_frame_bytes"
            ));
            return;
        }
    }
}

/// Builds the frame of a supervisor event, then publishes it.
pub(super) fn publish_event(sessions: &mut Sessions, conns: &mut Conns, sid: &str, event: &Event) {
    match EventFrame::new(sid, 0, event) {
        Ok(frame) => publish(sessions, conns, sid, frame),
        Err(e) => log::error(format_args!("session {sid}: cannot encode an event: {e}")),
    }
}
