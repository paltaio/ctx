//! The client bridge: `ctx client` helper calls round-tripped over the
//! attached bridge-capable wire connection.
//!
//! The helper side speaks a streaming JSONL sub-protocol on its harness
//! connection: after the request line, the host writes `{"ready":true}`
//! (write, once allowed), `{"stream","data"}` output chunks, and exactly
//! one terminal line - `{"exit":n}`, `{"ok":true}`, or `{"error":"..."}`.
//! A write call's payload flows back as `{"data","eof"}` lines. The wire
//! side rides `bridge.*` frames with `sid` = the call id and per-call
//! `seq` from 1, delivered only to the target connection and never
//! persisted.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader, Lines};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::sync::mpsc;
use tokio::time::Instant;

use ctx_wire::base64;
use ctx_wire::wire::{
    BRIDGE_CHUNK_MAX, BridgeCancel, BridgeChunk, BridgeExec, BridgeOp, BridgeRead, BridgeRequest,
    BridgeWrite, Event, EventFrame,
};

use crate::HarnessServer;

/// The contract stderr line for a call with no capable client attached.
const NO_CLIENT: &str = "bridge unavailable: no client with bridge capability attached";

/// The contract stderr line for a target dropping mid-call.
const DISCONNECTED: &str = "bridge unavailable: client disconnected";

/// How many frames or updates may queue per direction before
/// backpressure engages.
const QUEUE: usize = 32;

/// One movement of a live bridge call, client to helper.
#[derive(Debug)]
pub(crate) enum BridgeUpdate {
    Answer {
        allow: bool,
        reason: Option<String>,
    },
    Data {
        stream: String,
        data: String,
        decoded: usize,
    },
    Result {
        exit: Option<i32>,
        error: Option<String>,
    },
    TargetGone,
}

/// One live bridge call, as the wire handlers see it.
pub(crate) struct BridgeCall {
    sid: String,
    target: String,
    op: BridgeOp,
    to_helper: mpsc::Sender<BridgeUpdate>,
}

/// Why a `bridge.answer`, `bridge.data`, or `bridge.result` request was
/// refused.
#[derive(Debug, thiserror::Error)]
pub enum BridgeRefusal {
    #[error("no bridge call {bridge}")]
    NotFound { bridge: String },
    #[error("not the call's target connection")]
    Denied,
    #[error("bridge call {bridge} already settled")]
    Stale { bridge: String },
    #[error("{detail}")]
    Invalid { detail: String },
}

/// One `ctx client` request's parsed args.
#[derive(Debug, Deserialize)]
struct ClientArgs {
    op: String,
    #[serde(default)]
    argv: Vec<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_s: Option<u64>,
    #[serde(default)]
    path: Option<String>,
}

/// How one call ended, for the audit trail and the helper's terminal
/// line.
enum Outcome {
    /// The remote exit code (exec) or a clean completion (read, write).
    Ok { exit: Option<i32> },
    /// A bridge-layer or client-side failure; the text is the helper's
    /// one stderr line.
    Failed { line: String },
    /// The helper connection is gone; nothing can be delivered.
    HelperLost,
}

impl HarnessServer {
    /// Opens a bridge outbox for one wire connection: `bridge.*` frames
    /// for calls targeting it arrive on the returned receiver, in order.
    pub fn register_bridge_outbox(&self, owner: &str) -> mpsc::Receiver<EventFrame> {
        let (tx, rx) = mpsc::channel(QUEUE);
        self.bridge_outboxes().insert(owner.to_owned(), tx);
        rx
    }

    /// Drops a connection's bridge outbox and settles every live call
    /// targeting it: the target dropped mid-call, so each helper fails
    /// fast with the disconnect error.
    pub fn drop_bridge_outbox(&self, owner: &str) {
        self.bridge_outboxes().remove(owner);
        let gone: Vec<(String, mpsc::Sender<BridgeUpdate>)> = {
            let mut calls = self.calls_lock();
            let ids: Vec<String> = calls
                .iter()
                .filter(|(_, call)| call.target == owner)
                .map(|(id, _)| id.clone())
                .collect();
            let mut settled = self.settled_lock();
            ids.into_iter()
                .filter_map(|id| {
                    calls.remove(&id).map(|call| {
                        settled.insert(id.clone(), call.sid);
                        (id, call.to_helper)
                    })
                })
                .collect()
        };
        for (_, to_helper) in gone {
            let _ = to_helper.try_send(BridgeUpdate::TargetGone);
        }
    }

    /// Routes a client's policy verdict into its bridge call. A denial
    /// settles the call.
    ///
    /// # Errors
    ///
    /// Refuses an unknown call, a settled one, or a sender that is not
    /// the call's target connection.
    pub async fn bridge_answer(
        &self,
        owner: &str,
        bridge: &str,
        allow: bool,
        reason: Option<String>,
    ) -> Result<(), BridgeRefusal> {
        let to_helper = {
            let calls = self.calls_lock();
            let call = self.route(&calls, owner, bridge)?;
            call.to_helper.clone()
        };
        if !allow {
            self.settle(bridge);
        }
        let _ = to_helper.send(BridgeUpdate::Answer { allow, reason }).await;
        Ok(())
    }

    /// Routes one output chunk into its bridge call: `stdout` or
    /// `stderr` for exec, `data` for read; base64, capped at 256 KiB
    /// decoded.
    ///
    /// # Errors
    ///
    /// Refuses an unknown call, a settled one, a non-target sender, a
    /// stream the call's operation does not produce, undecodable data,
    /// and an oversize chunk.
    pub async fn bridge_data(
        &self,
        owner: &str,
        bridge: &str,
        stream: &str,
        data: &str,
        _eof: bool,
    ) -> Result<(), BridgeRefusal> {
        let (to_helper, op) = {
            let calls = self.calls_lock();
            let call = self.route(&calls, owner, bridge)?;
            (call.to_helper.clone(), call.op)
        };
        let allowed = match op {
            BridgeOp::Exec => matches!(stream, "stdout" | "stderr"),
            BridgeOp::Read => stream == "data",
            BridgeOp::Write => false,
        };
        if !allowed {
            return Err(BridgeRefusal::Invalid {
                detail: format!("stream {stream} is not valid for this call"),
            });
        }
        let decoded = base64::decode(data).map_err(|_| BridgeRefusal::Invalid {
            detail: "data is not valid base64".to_owned(),
        })?;
        if decoded.len() > BRIDGE_CHUNK_MAX {
            return Err(BridgeRefusal::Invalid {
                detail: format!("chunk exceeds {BRIDGE_CHUNK_MAX} decoded bytes"),
            });
        }
        let _ = to_helper
            .send(BridgeUpdate::Data {
                stream: stream.to_owned(),
                data: data.to_owned(),
                decoded: decoded.len(),
            })
            .await;
        Ok(())
    }

    /// Routes a client's result into its bridge call and settles it.
    ///
    /// # Errors
    ///
    /// Refuses an unknown call, a settled one, or a non-target sender.
    pub async fn bridge_result(
        &self,
        owner: &str,
        bridge: &str,
        exit: Option<i32>,
        error: Option<String>,
    ) -> Result<(), BridgeRefusal> {
        let to_helper = {
            let calls = self.calls_lock();
            let call = self.route(&calls, owner, bridge)?;
            call.to_helper.clone()
        };
        self.settle(bridge);
        let _ = to_helper.send(BridgeUpdate::Result { exit, error }).await;
        Ok(())
    }

    /// Settles and cancels every live bridge call of a session and
    /// drops the session's settled tombstones, as teardown purges its
    /// other registries.
    pub(crate) fn purge_session_bridge(&self, sid: &str) {
        let gone: Vec<(String, String)> = self
            .calls_lock()
            .iter()
            .filter(|(_, call)| call.sid == sid)
            .map(|(id, call)| (id.clone(), call.target.clone()))
            .collect();
        for (id, target) in gone {
            if self.settle(&id) {
                self.try_cancel(&id, &target);
            }
        }
        self.settled_lock().retain(|_, owner| owner != sid);
    }

    /// Resolves a live call for one inbound wire frame under the
    /// routing rules: unknown ids are `not_found` unless settled
    /// (`stale`), and only the target connection may speak.
    fn route<'a>(
        &self,
        calls: &'a HashMap<String, BridgeCall>,
        owner: &str,
        bridge: &str,
    ) -> Result<&'a BridgeCall, BridgeRefusal> {
        let Some(call) = calls.get(bridge) else {
            if self.settled_lock().contains_key(bridge) {
                return Err(BridgeRefusal::Stale {
                    bridge: bridge.to_owned(),
                });
            }
            return Err(BridgeRefusal::NotFound {
                bridge: bridge.to_owned(),
            });
        };
        if call.target != owner {
            return Err(BridgeRefusal::Denied);
        }
        Ok(call)
    }

    /// Settles a call: removes it from the live map and tombstones its
    /// id so later frames read `stale`. Returns whether this settle won.
    fn settle(&self, bridge: &str) -> bool {
        let removed = self.calls_lock().remove(bridge);
        let Some(call) = removed else { return false };
        self.settled_lock().insert(bridge.to_owned(), call.sid);
        true
    }

    /// Best-effort `bridge.cancel` to a settled call's target, used by
    /// session purge, where the driver owning the call's seq counter is
    /// being torn down with it. Cancel is terminal to the client
    /// whatever its seq, so the purge stamps the highest value.
    fn try_cancel(&self, bridge: &str, target: &str) {
        let outbox = self.bridge_outboxes().get(target).cloned();
        if let Some(outbox) = outbox
            && let Ok(frame) =
                EventFrame::new(bridge, u64::MAX, &Event::BridgeCancel(BridgeCancel {}))
        {
            let _ = outbox.try_send(frame);
        }
    }

    fn calls_lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, BridgeCall>> {
        self.bridge_calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn settled_lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.bridge_settled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn bridge_outboxes(
        &self,
    ) -> std::sync::MutexGuard<'_, HashMap<String, mpsc::Sender<EventFrame>>> {
        self.bridge_outboxes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Serves one `ctx client` helper invocation over its harness
    /// connection, end to end: audits the call, routes it to the target
    /// client, relays streams, and writes the helper's terminal line.
    pub(crate) async fn client_op(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        args: Value,
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        writer: &mut OwnedWriteHalf,
    ) {
        let args: ClientArgs = match serde_json::from_value(args) {
            Ok(args) => args,
            Err(e) => {
                let _ = write_line(writer, &json!({ "error": format!("invalid args: {e}") })).await;
                return;
            }
        };
        let (op, tool, started_args) = match validate_client(&args) {
            Ok(shaped) => shaped,
            Err(message) => {
                let _ = write_line(writer, &json!({ "error": message })).await;
                return;
            }
        };
        let block_s = match self.manager.session_policies(sid).await {
            Ok(policies) => policies.bridge.unwrap_or_default().block_s,
            Err(e) => {
                let _ = write_line(writer, &json!({ "error": e.to_string() })).await;
                return;
            }
        };
        // The policy window is a ceiling: exec's --timeout may shorten
        // it, never extend it.
        let effective_s = args.timeout_s.map_or(block_s, |t| t.min(block_s));
        let mut started = started_args;
        if op == BridgeOp::Exec {
            started["timeout_s"] = json!(effective_s);
        }
        let call_id = format!("c{}", self.next_call.fetch_add(1, Ordering::Relaxed));
        if let Err(e) = self
            .manager
            .helper_tool_started(sid, agent, &call_id, tool, started)
            .await
        {
            let _ = write_line(writer, &json!({ "error": e.to_string() })).await;
            return;
        }
        let drive = CallDrive {
            server: Arc::clone(self),
            sid: sid.to_owned(),
            agent: agent.to_owned(),
            op,
            args,
            effective_s,
        };
        let (outcome, counts) = drive.run(lines, writer).await;
        let (ok, result, error) = match outcome {
            Outcome::Ok { exit } => (true, Some(counts.result(op, exit)), None),
            Outcome::Failed { line } => (false, None, Some(line)),
            Outcome::HelperLost => (
                false,
                None,
                Some("helper connection lost before the result".to_owned()),
            ),
        };
        let _ = self
            .manager
            .helper_tool_finished(sid, &call_id, ok, result, error)
            .await;
    }
}

/// Byte totals per stream, for the audit trail; payload bytes never
/// leave the live relay.
#[derive(Default)]
struct Counts {
    stdout: u64,
    stderr: u64,
    data: u64,
}

impl Counts {
    fn add(&mut self, stream: &str, bytes: usize) {
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        match stream {
            "stdout" => self.stdout += bytes,
            "stderr" => self.stderr += bytes,
            _ => self.data += bytes,
        }
    }

    fn result(&self, op: BridgeOp, exit: Option<i32>) -> Value {
        match op {
            BridgeOp::Exec => json!({
                "exit": exit,
                "stdout_bytes": self.stdout,
                "stderr_bytes": self.stderr,
            }),
            BridgeOp::Read | BridgeOp::Write => json!({ "bytes": self.data }),
        }
    }
}

/// Checks one client op's argument shape and builds its audit view.
fn validate_client(args: &ClientArgs) -> Result<(BridgeOp, &'static str, Value), String> {
    match args.op.as_str() {
        "exec" => {
            if args.argv.is_empty() {
                return Err("exec needs a non-empty argv".to_owned());
            }
            Ok((
                BridgeOp::Exec,
                "client_exec",
                json!({ "argv": args.argv, "cwd": args.cwd }),
            ))
        }
        "read" | "write" => {
            let path = args.path.as_deref().unwrap_or_default();
            if path.is_empty() {
                return Err(format!("{} needs a path", args.op));
            }
            let (op, tool) = if args.op == "read" {
                (BridgeOp::Read, "client_read")
            } else {
                (BridgeOp::Write, "client_write")
            };
            Ok((op, tool, json!({ "path": path })))
        }
        other => Err(format!("unknown client op {other}")),
    }
}

/// One bridge call's live relay, from routing to the terminal line.
struct CallDrive {
    server: Arc<HarnessServer>,
    sid: String,
    agent: String,
    op: BridgeOp,
    args: ClientArgs,
    effective_s: u64,
}

impl CallDrive {
    async fn run(
        self,
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        writer: &mut OwnedWriteHalf,
    ) -> (Outcome, Counts) {
        let mut counts = Counts::default();
        let outcome = self.drive(lines, writer, &mut counts).await;
        let line = match &outcome {
            Outcome::Ok { exit } => match self.op {
                BridgeOp::Exec => json!({ "exit": exit }),
                BridgeOp::Read | BridgeOp::Write => json!({ "ok": true }),
            },
            Outcome::Failed { line } => json!({ "error": line }),
            Outcome::HelperLost => return (outcome, counts),
        };
        if write_line(writer, &line).await.is_err() {
            return (Outcome::HelperLost, counts);
        }
        (outcome, counts)
    }

    async fn drive(
        &self,
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        writer: &mut OwnedWriteHalf,
        counts: &mut Counts,
    ) -> Outcome {
        // Routing happens at call time: the single most recently
        // attached capable connection, or an immediate failure.
        let Some(target) = self.server.manager.bridge_clients().target(&self.sid) else {
            return Outcome::Failed {
                line: NO_CLIENT.to_owned(),
            };
        };
        let Some(outbox) = self.server.bridge_outboxes().get(&target).cloned() else {
            return Outcome::Failed {
                line: NO_CLIENT.to_owned(),
            };
        };
        let bridge = format!(
            "b{:x}",
            self.server.next_bridge.fetch_add(1, Ordering::Relaxed)
        );
        let (to_helper, mut updates) = mpsc::channel(QUEUE);
        self.server.calls_lock().insert(
            bridge.clone(),
            BridgeCall {
                sid: self.sid.clone(),
                target,
                op: self.op,
                to_helper,
            },
        );
        let mut seq = 0u64;
        let request = self.request_event();
        if send_event(&outbox, &bridge, &mut seq, &request)
            .await
            .is_err()
        {
            self.server.settle(&bridge);
            return Outcome::Failed {
                line: DISCONNECTED.to_owned(),
            };
        }
        let mut deadline = Some(Instant::now() + self.server.window(self.effective_s));
        let mut allowed = false;
        loop {
            let wait = deadline.unwrap_or_else(Instant::now);
            tokio::select! {
                biased;
                () = self.server.cancel.cancelled() => {
                    return self.abandon(&bridge, &outbox, &mut seq).await;
                }
                update = updates.recv() => match update {
                    Some(BridgeUpdate::Answer { allow: false, reason }) => {
                        let reason = reason.unwrap_or_else(|| "denied by the client".to_owned());
                        return Outcome::Failed { line: format!("bridge denied: {reason}") };
                    }
                    Some(BridgeUpdate::Answer { allow: true, .. }) => {
                        if self.op == BridgeOp::Write && !allowed {
                            match self.pump_write(&bridge, &outbox, &mut seq, lines, writer,
                                                  &mut updates, deadline, counts).await {
                                Some(outcome) => return outcome,
                                None => return self.abandon(&bridge, &outbox, &mut seq).await,
                            }
                        }
                        allowed = true;
                    }
                    Some(BridgeUpdate::Data { stream, data, decoded }) => {
                        counts.add(&stream, decoded);
                        let line = json!({ "stream": stream, "data": data });
                        match under(deadline, write_line(writer, &line)).await {
                            Some(Ok(())) => {}
                            Some(Err(_)) => {
                                let _ = self.abandon(&bridge, &outbox, &mut seq).await;
                                return Outcome::HelperLost;
                            }
                            None => match self.lapse(&outbox, &bridge, &mut seq) {
                                Some(outcome) => return outcome,
                                None => deadline = None,
                            },
                        }
                    }
                    Some(BridgeUpdate::Result { exit, error }) => {
                        return finish(self.op, exit, error);
                    }
                    Some(BridgeUpdate::TargetGone) | None => {
                        return Outcome::Failed { line: DISCONNECTED.to_owned() };
                    }
                },
                // The helper sends nothing after an exec or read request,
                // so any read completion here means it is gone.
                line = lines.next_line() => {
                    let _ = line;
                    let _ = self.abandon(&bridge, &outbox, &mut seq).await;
                    return Outcome::HelperLost;
                }
                () = tokio::time::sleep_until(wait), if deadline.is_some() => {
                    match self.lapse(&outbox, &bridge, &mut seq) {
                        Some(outcome) => return outcome,
                        None => deadline = None,
                    }
                }
            }
        }
    }

    /// Relays a write call's payload once allowed: tells the helper to
    /// stream, forwards each chunk as a `bridge.data` event, and waits
    /// for the client's result. `None` asks the caller to abandon.
    #[expect(
        clippy::too_many_arguments,
        reason = "the write pump is one leg of a single call's relay"
    )]
    async fn pump_write(
        &self,
        bridge: &str,
        outbox: &mpsc::Sender<EventFrame>,
        seq: &mut u64,
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        writer: &mut OwnedWriteHalf,
        updates: &mut mpsc::Receiver<BridgeUpdate>,
        mut deadline: Option<Instant>,
        counts: &mut Counts,
    ) -> Option<Outcome> {
        match under(deadline, write_line(writer, &json!({ "ready": true }))).await {
            Some(Ok(())) => {}
            Some(Err(_)) => {
                let _ = self.abandon(bridge, outbox, seq).await;
                return Some(Outcome::HelperLost);
            }
            None => match self.lapse(outbox, bridge, seq) {
                Some(outcome) => return Some(outcome),
                None => deadline = None,
            },
        }
        let mut streaming = true;
        loop {
            let wait = deadline.unwrap_or_else(Instant::now);
            tokio::select! {
                biased;
                () = self.server.cancel.cancelled() => return None,
                update = updates.recv() => match update {
                    Some(BridgeUpdate::Result { exit, error }) => {
                        return Some(finish(self.op, exit, error));
                    }
                    Some(BridgeUpdate::TargetGone) | None => {
                        return Some(Outcome::Failed { line: DISCONNECTED.to_owned() });
                    }
                    Some(_) => {}
                },
                line = lines.next_line() => {
                    // The helper sends nothing after its payload eof, so
                    // any read completion past it means it is gone.
                    if !streaming {
                        let _ = line;
                        let _ = self.abandon(bridge, outbox, seq).await;
                        return Some(Outcome::HelperLost);
                    }
                    let Ok(Some(line)) = line else {
                        let _ = self.abandon(bridge, outbox, seq).await;
                        return Some(Outcome::HelperLost);
                    };
                    let Some((data, decoded, eof)) = parse_chunk(&line) else {
                        let _ = self.abandon(bridge, outbox, seq).await;
                        return Some(Outcome::HelperLost);
                    };
                    counts.add("data", decoded);
                    let event = Event::BridgeChunk(BridgeChunk { data, eof });
                    match under(deadline, send_event(outbox, bridge, seq, &event)).await {
                        Some(Ok(())) => {
                            if eof {
                                streaming = false;
                            }
                        }
                        Some(Err(())) => {
                            self.server.settle(bridge);
                            return Some(Outcome::Failed { line: DISCONNECTED.to_owned() });
                        }
                        None => match self.lapse(outbox, bridge, seq) {
                            Some(outcome) => return Some(outcome),
                            None => deadline = None,
                        },
                    }
                }
                () = tokio::time::sleep_until(wait), if deadline.is_some() => {
                    match self.lapse(outbox, bridge, seq) {
                        Some(outcome) => return Some(outcome),
                        None => deadline = None,
                    }
                }
            }
        }
    }

    /// Fails a lapsed window: settles the call and cancels the client,
    /// best-effort so a stalled outbox cannot block the failure. `None`
    /// means another settle won and the call's final update is already
    /// queued.
    fn lapse(
        &self,
        outbox: &mpsc::Sender<EventFrame>,
        bridge: &str,
        seq: &mut u64,
    ) -> Option<Outcome> {
        if !self.server.settle(bridge) {
            return None;
        }
        *seq += 1;
        if let Ok(frame) = EventFrame::new(bridge, *seq, &Event::BridgeCancel(BridgeCancel {})) {
            let _ = outbox.try_send(frame);
        }
        Some(Outcome::Failed {
            line: format!("bridge timeout: no result within {}s", self.effective_s),
        })
    }

    /// Settles an abandoned call and cancels the client's work,
    /// best-effort.
    async fn abandon(
        &self,
        bridge: &str,
        outbox: &mpsc::Sender<EventFrame>,
        seq: &mut u64,
    ) -> Outcome {
        if self.server.settle(bridge) {
            let _ = send_event(outbox, bridge, seq, &Event::BridgeCancel(BridgeCancel {})).await;
        }
        Outcome::HelperLost
    }

    fn request_event(&self) -> Event {
        let (exec, read, write) = match self.op {
            BridgeOp::Exec => (
                Some(BridgeExec {
                    argv: self.args.argv.clone(),
                    cwd: self.args.cwd.clone(),
                    timeout_s: self.effective_s,
                }),
                None,
                None,
            ),
            BridgeOp::Read => (
                None,
                Some(BridgeRead {
                    path: self.args.path.clone().unwrap_or_default(),
                }),
                None,
            ),
            BridgeOp::Write => (
                None,
                None,
                Some(BridgeWrite {
                    path: self.args.path.clone().unwrap_or_default(),
                }),
            ),
        };
        Event::BridgeRequest(BridgeRequest {
            session: self.sid.clone(),
            agent_id: self.agent.clone(),
            op: self.op,
            exec,
            read,
            write,
        })
    }
}

/// Maps a client's `bridge.result` onto the call outcome.
fn finish(op: BridgeOp, exit: Option<i32>, error: Option<String>) -> Outcome {
    if let Some(error) = error {
        return Outcome::Failed {
            line: format!("bridge failed: {error}"),
        };
    }
    match op {
        BridgeOp::Exec => Outcome::Ok {
            exit: Some(exit.unwrap_or(0)),
        },
        BridgeOp::Read | BridgeOp::Write => Outcome::Ok { exit: None },
    }
}

/// Parses one helper payload line, bounding the decoded chunk.
fn parse_chunk(line: &str) -> Option<(String, usize, bool)> {
    let value: Value = serde_json::from_str(line).ok()?;
    let data = value.get("data")?.as_str()?.to_owned();
    let eof = value.get("eof").and_then(Value::as_bool).unwrap_or(false);
    let decoded = base64::decode(&data).ok()?;
    if decoded.len() > BRIDGE_CHUNK_MAX {
        return None;
    }
    Some((data, decoded.len(), eof))
}

/// Bounds one relay step by the call's remaining window; `None` is a
/// lapse.
async fn under<T>(deadline: Option<Instant>, step: impl Future<Output = T>) -> Option<T> {
    match deadline {
        Some(at) => tokio::time::timeout_at(at, step).await.ok(),
        None => Some(step.await),
    }
}

/// Sends one per-call event through the target's outbox, counting the
/// call's seq from 1.
async fn send_event(
    outbox: &mpsc::Sender<EventFrame>,
    bridge: &str,
    seq: &mut u64,
    event: &Event,
) -> Result<(), ()> {
    *seq += 1;
    let frame = EventFrame::new(bridge, *seq, event).map_err(|_| ())?;
    outbox.send(frame).await.map_err(|_| ())
}

/// Writes one JSONL line to the helper.
async fn write_line(writer: &mut OwnedWriteHalf, value: &Value) -> Result<(), std::io::Error> {
    let mut line = value.to_string();
    line.push('\n');
    writer.write_all(line.as_bytes()).await
}
