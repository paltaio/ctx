//! Client requests: decoded, checked, then served from the index, written
//! by the supervisor for a session without a worker, or forwarded to the
//! session's worker.

use std::path::PathBuf;

use serde::Serialize;
use serde_json::json;

use super::accept::{self, NewSend};
use super::conn::publish_event;
use super::hub::Hub;
use super::rows::{HeldCompact, Parked, Row};
use super::workers::{ForwardKind, Start};
use super::{
    ConnId, WorkerId, at_capacity, cap, conflict, ended, internal_error, invalid, not_found,
    store_error, wire,
};
use crate::history;
use crate::log;
use crate::prompt;
use crate::protocol::{
    AgentModel, DecodeError, ErrorCode, ErrorReason, Event, OkFrame, ReqFrame, Request, ResFrame,
    SessionCompact, SessionCreate, SessionCreateOk, SessionHistory, SessionList, SessionListOk,
    SessionRow, SessionSend, SessionSendOk, SessionState, SessionTarget, SessionUpdate, ToolResult,
    WireError,
};
use crate::provider::CapabilitySource;
use crate::store::{self, ClientInput, IndexEntry, NewProvider, NewSession, ProviderRef};
use crate::transport::Encoded;

/// A session's worker as a request sees it.
enum WorkerOf {
    /// The index holds no such session.
    Unknown,
    None,
    /// The worker was told to stop; requests wait for its exit.
    Stopping,
    Running(WorkerId),
}

/// What a new child session inherits from its parent.
struct ParentInfo {
    sid: String,
    root: String,
    depth: u32,
}

impl Hub {
    pub(super) fn route(&mut self, conn: ConnId, req: ReqFrame) {
        let ReqFrame {
            id, r#type, data, ..
        } = req;
        match Request::decode(&r#type, data) {
            Ok(request) => self.dispatch(conn, id, request),
            Err(DecodeError::UnknownType(other)) => {
                let message = format!("unknown request type {other:?}");
                self.fail(conn, id, wire(ErrorCode::Unsupported, None, message));
            }
            Err(e) => self.fail(conn, id, invalid(e.to_string())),
        }
    }

    pub(super) fn dispatch(&mut self, conn: ConnId, id: String, request: Request) {
        if self.shutdown.is_some() {
            self.fail(conn, id, internal_error("the supervisor is stopping"));
            return;
        }
        match request {
            Request::Hello(_) => self.fail(conn, id, invalid("hello was already accepted")),
            Request::SessionCreate(create) => self.create(conn, id, *create),
            Request::SessionList(list) => self.list(conn, id, &list),
            Request::SessionAttach(target) => self.attach(conn, id, target, true),
            Request::SessionDetach(target) => self.detach(conn, id, &target),
            Request::SessionHistory(history) => self.history(conn, id, &history),
            Request::SessionSend(send) => self.send(conn, id, send),
            Request::SessionInterrupt(target) => self.interrupt(conn, id, target),
            Request::SessionCompact(compact) => self.compact(conn, id, compact),
            Request::SessionUpdate(update) => self.update(conn, id, update),
            Request::ToolResult(result) => self.tool_result(conn, id, &result),
            Request::SessionEnd(target) => self.end(conn, id, target),
            Request::SessionDelete(target) => self.delete(conn, id, target),
        }
    }

    pub(super) fn fail(&mut self, conn: ConnId, id: String, error: WireError) {
        self.conns.respond(conn, ResFrame::err(id, error));
    }

    /// Answers a request with its result, serialized straight into the
    /// response frame.
    fn reply(&mut self, conn: ConnId, id: String, data: &impl Serialize) {
        let frame = Encoded::new(&OkFrame::new(&id, data));
        self.conns.answer(conn, id, frame);
    }

    fn worker_of(&self, sid: &str) -> WorkerOf {
        let Some(row) = self.sessions.rows.get(sid) else {
            return WorkerOf::Unknown;
        };
        match row.worker {
            None => WorkerOf::None,
            Some(wid) if self.workers.get(&wid).is_none_or(|w| w.stopping) => WorkerOf::Stopping,
            Some(wid) => WorkerOf::Running(wid),
        }
    }

    fn check_parent(&self, parent: &str) -> Result<ParentInfo, WireError> {
        let Some(row) = self.sessions.rows.get(parent) else {
            return Err(not_found(parent));
        };
        if row.state() == SessionState::Killed {
            return Err(ended(parent));
        }
        let limits = &self.limits;
        let caps = [
            ("max_depth", cap(row.depth()), limits.max_depth),
            (
                "max_live_children",
                self.sessions.live_children(parent),
                limits.max_live_children,
            ),
            (
                "max_tree_spawns",
                self.sessions.tree_size(row.root()),
                limits.max_tree_spawns,
            ),
        ];
        for (name, used, limit) in caps {
            if used >= cap(limit) {
                return Err(at_capacity(format!(
                    "subagent limit reached: {name} = {limit}"
                )));
            }
        }
        Ok(ParentInfo {
            sid: parent.to_owned(),
            root: row.root().to_owned(),
            depth: row.depth() + 1,
        })
    }

    fn create(&mut self, conn: ConnId, id: String, create: SessionCreate) {
        self.reload_config();
        let parent = match create.parent.as_deref().map(|p| self.check_parent(p)) {
            None => None,
            Some(Ok(parent)) => Some(parent),
            Some(Err(e)) => return self.fail(conn, id, e),
        };
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let accepted = match accept::create(create, &self.live, home) {
            Ok(accepted) => accepted,
            Err(e) => return self.fail(conn, id, e),
        };
        let attach = accepted.attach;
        let has_input = accepted.input.is_some();
        let now = store::now();
        let context = prompt::context_item(
            &accepted.cwd,
            self.config_dir(),
            now.get(..10).unwrap_or_default(),
        );
        let new = NewSession {
            parent: parent.as_ref().map(|p| p.sid.clone()),
            root: parent.as_ref().map(|p| p.root.clone()),
            depth: parent.as_ref().map_or(0, |p| p.depth),
            cwd: accepted.cwd,
            provider: accepted.bound.into_parts().0,
            model: accepted.model,
            effort: accepted.effort,
            system: accepted.system,
            compaction: accepted.compaction,
            subagents: accepted.subagents,
            tools: accepted.tools,
            title: accepted.title,
            context,
            input: accepted.input,
        };
        let created = match self.lock.create_session(new) {
            Ok(created) => created,
            Err(e) => return self.fail(conn, id, store_error(&e)),
        };
        let sid = created.summary.session().to_owned();
        let state = created.summary.state();
        let size = self.lock.state().session_size(&sid).unwrap_or(0);
        let mut row = Row::new(IndexEntry {
            summary: created.summary,
            size,
        });
        if attach {
            row.subscribe(&self.conns, conn);
        }
        self.sessions.rows.insert(sid.clone(), row);
        self.reply(
            conn,
            id,
            &SessionCreateOk {
                session: sid.clone(),
                state,
            },
        );
        if has_input {
            self.schedule(&sid);
            self.pump();
        }
    }

    fn list(&mut self, conn: ConnId, id: String, list: &SessionList) {
        let children = self.sessions.children();
        let mut rows: Vec<SessionRow> = self
            .sessions
            .rows
            .iter()
            .filter(|(_, row)| match list {
                SessionList::All => true,
                SessionList::Roots => row.parent().is_none(),
                SessionList::Children(parent) => row.parent() == Some(parent.as_str()),
            })
            .map(|(sid, row)| {
                let owned_elsewhere =
                    row.worker.is_none() && self.lock.state().is_locked(sid).unwrap_or(false);
                let count = children.get(sid.as_str()).copied().unwrap_or(0);
                row.list_row(count, owned_elsewhere)
            })
            .collect();
        rows.sort_by(|a, b| b.updated.cmp(&a.updated));
        self.reply(conn, id, &SessionListOk { sessions: rows });
    }

    /// Handles a request that waited for its session's worker to exit.
    pub(super) fn redispatch(&mut self, parked: Parked) {
        let Parked {
            conn,
            id,
            request,
            subscribe,
        } = parked;
        match request {
            Request::SessionAttach(target) if self.shutdown.is_none() => {
                self.attach(conn, id, target, subscribe);
            }
            request => self.dispatch(conn, id, request),
        }
    }

    /// Answers with the session's snapshot. With `subscribe`, the
    /// connection gets the session's events from that snapshot on. A
    /// session without a worker whose turn is in progress is queued for a
    /// start.
    fn attach(&mut self, conn: ConnId, id: String, target: SessionTarget, subscribe: bool) {
        let sid = target.session;
        match self.worker_of(&sid) {
            WorkerOf::Unknown => self.fail(conn, id, not_found(&sid)),
            WorkerOf::Stopping => {
                let request = Request::SessionAttach(SessionTarget {
                    session: sid.clone(),
                });
                let parked = Parked {
                    conn,
                    id,
                    request,
                    subscribe,
                };
                self.park_request(&sid, parked);
            }
            WorkerOf::Running(wid) => {
                let target = SessionTarget { session: sid };
                self.forward(
                    wid,
                    ForwardKind::Attach { subscribe },
                    Some((conn, id)),
                    "session.attach",
                    &target,
                );
            }
            WorkerOf::None => match self.sessions.rows.get_mut(&sid) {
                Some(row) => {
                    if subscribe {
                        row.subscribe(&self.conns, conn);
                    }
                    let snapshot = row.snapshot();
                    self.reply(conn, id, &snapshot);
                    self.start_on_attach(&sid);
                }
                None => self.fail(conn, id, not_found(&sid)),
            },
        }
    }

    /// Ends the connection's subscription to the session, and that of
    /// every attach from the connection to the session still waiting for
    /// its answer; those are still answered with their snapshot.
    fn detach(&mut self, conn: ConnId, id: String, target: &SessionTarget) {
        let Some(row) = self.sessions.rows.get_mut(&target.session) else {
            return self.fail(conn, id, not_found(&target.session));
        };
        row.subscribers.remove(&conn);
        for parked in &mut row.parked {
            if parked.conn == conn && matches!(parked.request, Request::SessionAttach(_)) {
                parked.subscribe = false;
            }
        }
        if let Some(worker) = row.worker.and_then(|wid| self.workers.get_mut(&wid)) {
            for forward in worker.forwards.values_mut() {
                if let ForwardKind::Attach { subscribe } = &mut forward.kind
                    && forward.client.as_ref().is_some_and(|(c, _)| *c == conn)
                {
                    *subscribe = false;
                }
            }
        }
        self.conns.respond(conn, ResFrame::ok(id, None));
    }

    /// Serves a page of history from the session's files, whether or not
    /// it has a worker.
    fn history(&mut self, conn: ConnId, id: String, request: &SessionHistory) {
        let max_frame_bytes = self.limits.max_frame_bytes;
        let most = history::item_limit(max_frame_bytes);
        if u64::from(request.limit_bytes) > most {
            let message = format!("limit_bytes is over {most}");
            return self.fail(conn, id, invalid(message));
        }
        let sid = &request.session;
        if !self.sessions.rows.contains_key(sid) {
            return self.fail(conn, id, not_found(sid));
        }
        let read = history::page(
            self.lock.state(),
            sid,
            request.after,
            request.limit_bytes,
            max_frame_bytes,
        );
        match read {
            Ok((page, skipped)) => {
                for line in &skipped {
                    log::warn(line);
                }
                self.reply(conn, id, &page);
            }
            Err(e) => self.fail(conn, id, store_error(&e)),
        }
    }

    fn send(&mut self, conn: ConnId, id: String, send: SessionSend) {
        let sid = send.session.clone();
        if self
            .sessions
            .rows
            .get(&sid)
            .is_some_and(|row| row.state() == SessionState::Killed)
        {
            return self.fail(conn, id, ended(&sid));
        }
        let worker = match self.worker_of(&sid) {
            WorkerOf::Unknown => return self.fail(conn, id, not_found(&sid)),
            WorkerOf::Stopping => return self.park(&sid, conn, id, Request::SessionSend(send)),
            WorkerOf::None => None,
            WorkerOf::Running(wid) => Some(wid),
        };
        if send.provider.is_some() {
            self.reload_config();
        }
        let next = self
            .sessions
            .rows
            .get(&sid)
            .map(|row| row.summary().next_binding());
        let credentials = match next.map(|binding| binding.provider) {
            Some(ProviderRef::Inline(_)) if send.provider.is_none() && send.changes_binding() => {
                match self.lock.state().credentials(&sid) {
                    Ok(entries) => entries,
                    Err(e) => {
                        log::warn(format_args!(
                            "session {sid}: cannot read the inline provider to check a send: {e}"
                        ));
                        None
                    }
                }
            }
            _ => None,
        };
        let current = next.map(|binding| accept::Current {
            provider: match binding.provider {
                ProviderRef::Profile(name) => {
                    self.live.providers.get(name).map(CapabilitySource::from)
                }
                ProviderRef::Inline(inline) => credentials
                    .as_ref()
                    .and_then(|entries| entries.get(&inline.cred))
                    .map(CapabilitySource::from),
            },
            model: binding.model,
            effort: binding.effort,
        });
        let accepted = match accept::send(send, &self.live, current) {
            Ok(accepted) => accepted,
            Err(e) => return self.fail(conn, id, e),
        };
        match worker {
            Some(wid) => self.forward_input(
                (conn, id),
                wid,
                "session.send",
                accepted.send,
                accepted.resolved.as_ref(),
                Request::SessionSend,
            ),
            None => self.send_without_worker(conn, id, &sid, accepted),
        }
    }

    /// Records the input as `queued`, then starts the worker at once or
    /// puts the session in the run queue. A send that starts the worker is
    /// answered once the worker took its session; when the worker cannot
    /// start, the session waits in the queue for the next try. A session
    /// whose crashed worker waits for its restart keeps waiting.
    fn send_without_worker(&mut self, conn: ConnId, id: String, sid: &str, accepted: NewSend) {
        let Some(row) = self.sessions.rows.get(sid) else {
            return self.fail(conn, id, not_found(sid));
        };
        let limit = self.limits.max_queued_inputs;
        if row.client_pending() >= cap(limit) {
            let message = format!("{limit} client inputs are already queued");
            return self.fail(conn, id, at_capacity(message));
        }
        let NewSend { send, provider, .. } = accepted;
        let parts = match accept::decode_input(send.input.clone()) {
            Ok(parts) => parts,
            Err(e) => return self.fail(conn, id, e),
        };
        let switch = send.changes_binding().then(|| {
            let next = row.summary().next_binding();
            AgentModel {
                agent_id: sid.to_owned(),
                model: send.model.as_deref().unwrap_or(next.model).to_owned(),
                effort: send.effort.or(next.effort),
                provider: match &provider {
                    Some(NewProvider::Profile(name)) => name.clone(),
                    Some(NewProvider::Inline(_)) => "inline".to_owned(),
                    None => next.provider.name().to_owned(),
                },
            }
        });
        if let Err(e) = self.settle_owed(sid) {
            return self.fail(conn, id, store_error(&e));
        }
        let queued = self.lock.open_session(sid).and_then(|mut session| {
            let at = session.queue_input(ClientInput {
                parts,
                provider,
                model: send.model,
                effort: send.effort,
            })?;
            Ok((at, session.summary().clone()))
        });
        let (at, summary) = match queued {
            Ok(queued) => queued,
            Err(e) => return self.fail(conn, id, store_error(&e)),
        };
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.replace_summary(summary);
        }
        let tried = self.can_start_now()
            && self
                .sessions
                .rows
                .get(sid)
                .is_some_and(|row| !row.in_backoff());
        let started = tried && {
            let reply = json!({ "queued": false });
            self.start_worker(sid, Some((conn, id.clone(), reply))) == Start::Started
        };
        if !started {
            self.schedule(sid);
            self.reply(
                conn,
                id,
                &SessionSendOk {
                    queued: true,
                    position: Some(at.position),
                },
            );
            if tried {
                self.retry_start();
            } else {
                self.pump();
            }
        }
        if let Some(switch) = switch {
            publish_event(
                &mut self.sessions,
                &mut self.conns,
                sid,
                &Event::AgentModel(switch),
            );
        }
    }

    fn interrupt(&mut self, conn: ConnId, id: String, target: SessionTarget) {
        let sid = target.session;
        match self.worker_of(&sid) {
            WorkerOf::Unknown => self.fail(conn, id, not_found(&sid)),
            WorkerOf::Stopping => self.conns.respond(conn, ResFrame::ok(id, None)),
            WorkerOf::None => match self.interrupt_without_worker(&sid) {
                Ok(()) => self.conns.respond(conn, ResFrame::ok(id, None)),
                Err(e) => self.fail(conn, id, store_error(&e)),
            },
            WorkerOf::Running(wid) => {
                let target = SessionTarget { session: sid };
                self.forward(
                    wid,
                    ForwardKind::Interrupt,
                    Some((conn, id)),
                    "session.interrupt",
                    &target,
                );
            }
        }
    }

    fn compact(&mut self, conn: ConnId, id: String, compact: SessionCompact) {
        if let Err(e) = accept::check_instructions(compact.instructions.as_deref()) {
            return self.fail(conn, id, e);
        }
        let sid = compact.session.clone();
        let Some(row) = self.sessions.rows.get(&sid) else {
            return self.fail(conn, id, not_found(&sid));
        };
        match row.state() {
            SessionState::Killed => return self.fail(conn, id, ended(&sid)),
            state if state.in_turn() => {
                let error = conflict(ErrorReason::Busy, format!("session {sid} is in a turn"));
                return self.fail(conn, id, error);
            }
            _ => {}
        }
        // A held compact waits for its worker to take the session, so a
        // worker may already be running or stopping while it is held.
        if row.held_compact.is_some() {
            let error = conflict(
                ErrorReason::Busy,
                format!("session {sid} has a compact waiting"),
            );
            return self.fail(conn, id, error);
        }
        match self.worker_of(&sid) {
            WorkerOf::Stopping => {
                self.park(&sid, conn, id, Request::SessionCompact(compact));
            }
            WorkerOf::Running(wid) => self.forward_input(
                (conn, id),
                wid,
                "session.compact",
                compact,
                None,
                Request::SessionCompact,
            ),
            WorkerOf::None => self.compact_without_worker(conn, id, compact),
            WorkerOf::Unknown => self.fail(conn, id, not_found(&sid)),
        }
    }

    /// Holds a `session.compact` for a session without a worker and starts
    /// one, at once or from the run queue; the worker gets the request once
    /// it has taken its session. With inputs pending, the session is busy.
    fn compact_without_worker(&mut self, conn: ConnId, id: String, compact: SessionCompact) {
        let sid = compact.session.clone();
        let Some(row) = self.sessions.rows.get(&sid) else {
            return self.fail(conn, id, not_found(&sid));
        };
        if !row.summary().pending().is_empty() {
            let error = conflict(
                ErrorReason::Busy,
                format!("session {sid} has inputs waiting"),
            );
            return self.fail(conn, id, error);
        }
        if let Err(e) = self.settle_owed(&sid) {
            return self.fail(conn, id, store_error(&e));
        }
        if let Some(row) = self.sessions.rows.get_mut(&sid) {
            row.held_compact = Some(HeldCompact { conn, id, compact });
        }
        let tried = self.can_start_now();
        let started = tried && self.start_worker(&sid, None) == Start::Started;
        if !started {
            self.schedule(&sid);
            if tried {
                self.retry_start();
            } else {
                self.pump();
            }
        }
    }

    fn update(&mut self, conn: ConnId, id: String, update: SessionUpdate) {
        if let Err(e) = accept::check_title(update.title.as_deref()) {
            return self.fail(conn, id, e);
        }
        let sid = update.session.clone();
        let Some(row) = self.sessions.rows.get(&sid) else {
            return self.fail(conn, id, not_found(&sid));
        };
        if row.state() == SessionState::Killed {
            return self.fail(conn, id, ended(&sid));
        }
        match self.worker_of(&sid) {
            WorkerOf::Stopping => {
                self.park(&sid, conn, id, Request::SessionUpdate(update));
            }
            WorkerOf::Running(wid) => {
                self.forward(
                    wid,
                    ForwardKind::Other,
                    Some((conn, id)),
                    "session.update",
                    &update,
                );
            }
            _ => {
                if let Err(e) = self.settle_owed(&sid) {
                    return self.fail(conn, id, store_error(&e));
                }
                let updated = self.lock.open_session(&sid).and_then(|mut session| {
                    session.update(update.title, update.compaction)?;
                    Ok(session.summary().clone())
                });
                match updated {
                    Ok(summary) => {
                        if let Some(row) = self.sessions.rows.get_mut(&sid) {
                            row.replace_summary(summary);
                        }
                        self.conns.respond(conn, ResFrame::ok(id, None));
                    }
                    Err(e) => self.fail(conn, id, store_error(&e)),
                }
            }
        }
    }

    fn tool_result(&mut self, conn: ConnId, id: String, result: &ToolResult) {
        let sid = result.session.clone();
        match self.worker_of(&sid) {
            WorkerOf::Unknown => self.fail(conn, id, not_found(&sid)),
            WorkerOf::Running(wid) => {
                self.forward(
                    wid,
                    ForwardKind::Other,
                    Some((conn, id)),
                    "tool.result",
                    result,
                );
            }
            WorkerOf::None | WorkerOf::Stopping => {
                let message = format!("no callback call {} is pending", result.call_id);
                log::debug(format_args!("session {sid}: {message}"));
                self.fail(conn, id, wire(ErrorCode::NotFound, None, message));
            }
        }
    }
}
