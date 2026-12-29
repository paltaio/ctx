//! Conversation-boundary resolution for session forks: the anchor rule
//! over the root agent's stamped fork anchors, a best-effort usage scan
//! for logs predating anchors and for settled root turns visible past
//! the newest anchor, the override reduction that decides a fork's
//! starting binding and mechanism, the host-side staging helpers fork
//! provisioning runs (the render-prefix snapshot and the workspace
//! clone), and the snapshot reader carry delivery replays from.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::Path;

use ctx_sandbox::grant_to_sandbox_user;
use ctx_sandbox::hostread::open_beneath;
use ctx_wire::consume::{self, Consumer};
use ctx_wire::wire::{AgentSource, Event, EventFrame, ForkMechanism};

use crate::store::{ForkAnchor, SessionMeta};

/// The render-prefix snapshot's file name under a fork's session
/// directory: the inherited history the carry renderer replays for the
/// fork root, staged at fork time so the parent's later deletion cannot
/// break the fork. Internal state, never on the wire.
pub const FORK_PREFIX_FILE: &str = "fork-prefix.jsonl";

/// The most bytes a native transcript may hold to be anchored or forked
/// from. The sandbox writes the file, and it can have any length at no cost
/// in disk space.
const TRANSCRIPT_CAP: u64 = 128 << 20;

/// A fork-resolution failure. Every variant is a create-style `invalid`,
/// and all but [`ForkError::NoFinishedTurn`] name the offending request
/// field.
#[derive(Debug, thiserror::Error)]
pub enum ForkError {
    #[error("invalid seq: {detail}")]
    InvalidSeq { detail: String },
    #[error("the session has no finished turn to fork from; create a new session")]
    NoFinishedTurn,
    #[error("invalid engine: no registered adapter {engine}")]
    UnknownEngine { engine: String },
    #[error("invalid profiles: no profile for engine {engine}")]
    NoProfile { engine: String },
}

/// Resolves a fork request against the parent's meta and event log: the
/// conversation boundary with the greatest seq at or before the
/// requested one, an absent request seq selecting the newest boundary.
/// A requested seq naming a root `agent.input` resolves to the boundary
/// immediately preceding the turn that consumed the input, so an
/// edit-and-rerun fork never inherits the consuming turn's exchange and
/// never loses the exchange of a turn that was still running when the
/// input was accepted.
///
/// Boundaries come from the root agent's stamped anchors; root `usage`
/// events past the newest anchor (the whole log when no anchor exists)
/// mark settled turn ends best-effort and resolve carry-only, except those
/// the meta lists as unanchored.
///
/// # Errors
///
/// Returns [`ForkError::InvalidSeq`] for a seq of 0, one past the log
/// tail, or one with no conversation boundary at or before it, and
/// [`ForkError::NoFinishedTurn`] when no seq is requested and the log
/// holds no boundary.
pub fn resolve(
    meta: &SessionMeta,
    frames: &[EventFrame],
    requested: Option<u64>,
) -> Result<ForkAnchor, ForkError> {
    let tail = frames.last().map_or(0, |frame| frame.seq);
    if let Some(seq) = requested {
        if seq == 0 {
            return Err(ForkError::InvalidSeq {
                detail: "0 is not an event seq".to_owned(),
            });
        }
        if seq > tail {
            return Err(ForkError::InvalidSeq {
                detail: format!("{seq} is past the log tail {tail}"),
            });
        }
    }
    let events: Vec<(u64, Event)> = frames
        .iter()
        .filter_map(|frame| {
            Event::decode(&frame.r#type, &frame.data)
                .ok()
                .map(|event| (frame.seq, event))
        })
        .collect();
    let root = root_agent(&events);
    let target = match requested {
        None => tail,
        Some(seq) => boundary_target(&events, root, seq, tail),
    };
    let row = root.and_then(|id| meta.agents.get(id));
    let anchors = row.map_or(&[][..], |agent| &agent.anchors);
    let unanchored = row.map_or(&[][..], |agent| &agent.unanchored);
    let newest = anchors.last().map_or(0, |anchor| anchor.seq);
    let mut scanned = usage_boundaries(&events, root, newest);
    scanned.retain(|boundary| !unanchored.contains(&boundary.seq));
    anchors
        .iter()
        .chain(scanned.iter())
        .filter(|anchor| anchor.seq <= target)
        .max_by_key(|anchor| anchor.seq)
        .cloned()
        .ok_or_else(|| match requested {
            Some(seq) => ForkError::InvalidSeq {
                detail: format!("no conversation boundary at or before {seq}"),
            },
            None => ForkError::NoFinishedTurn,
        })
}

/// The SHA-256 digest of `data`, lowercase hex.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;

    let digest = ring::digest::digest(&ring::digest::SHA256, data);
    let mut hex = String::with_capacity(64);
    for b in digest.as_ref() {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Opens the native transcript `rel` in the engine-state dir `state_dir`.
/// The dir is sandbox-writable, so only a regular file reached without a
/// symlink and no longer than `cap` is opened.
fn open_transcript(state_dir: &Path, rel: &Path, cap: u64) -> Result<File, String> {
    let file = open_beneath(state_dir, rel).map_err(|e| format!("could not be read: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("could not be read: {e}"))?;
    if meta.len() > cap {
        return Err(over(cap));
    }
    Ok(file)
}

fn over(cap: u64) -> String {
    format!("is over the limit of {cap} bytes")
}

/// Reads a native transcript whole.
///
/// # Errors
///
/// Returns why it was not read - an unreadable file, or one over
/// [`TRANSCRIPT_CAP`] - phrased to follow the file's name.
pub(crate) fn read_transcript(state_dir: &Path, rel: &Path) -> Result<Vec<u8>, String> {
    read_capped(state_dir, rel, TRANSCRIPT_CAP)
}

/// [`read_transcript`] with the limit given. The file can grow after its
/// length was looked up, so the read has the limit as well.
fn read_capped(state_dir: &Path, rel: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let file = open_transcript(state_dir, rel, cap)?;
    let mut data = Vec::new();
    let read = file
        .take(cap + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("could not be read: {e}"))?;
    if u64::try_from(read).unwrap_or(u64::MAX) > cap {
        return Err(over(cap));
    }
    Ok(data)
}

/// Reads the anchored prefix of a native transcript: exactly `bytes`
/// bytes of the file `rel` in the engine-state dir `state_dir`, verified
/// against the anchored `sha256`.
/// The file may have grown past the prefix - appends are the transcript
/// lifecycle - but the read never observes them. One that grew over
/// [`TRANSCRIPT_CAP`] is refused.
///
/// # Errors
///
/// Returns the divergence - an unreadable or oversized file, a file
/// shorter than the anchored prefix, or a digest mismatch - phrased for
/// the fork's warn log.
pub(crate) fn verified_prefix(
    state_dir: &Path,
    rel: &Path,
    bytes: u64,
    sha256: &str,
) -> Result<Vec<u8>, String> {
    let file = open_transcript(state_dir, rel, TRANSCRIPT_CAP)?;
    // An anchor stored by a release without the limit can be longer.
    if bytes > TRANSCRIPT_CAP {
        return Err(over(TRANSCRIPT_CAP));
    }
    let mut data = Vec::new();
    file.take(bytes)
        .read_to_end(&mut data)
        .map_err(|e| format!("could not be read: {e}"))?;
    let read = u64::try_from(data.len()).unwrap_or(u64::MAX);
    if read < bytes {
        return Err(format!("holds {read} bytes, short of the anchored {bytes}"));
    }
    if sha256_hex(&data) != sha256 {
        return Err("does not match the anchored digest".to_owned());
    }
    Ok(data)
}

/// A fork request's effective engine and model overrides against its
/// resolved boundary: an absent field inherits the boundary's binding,
/// and a supplied value equal to it reduces to no override. The
/// parent's current meta binding plays no role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkOverrides {
    pub engine: Option<String>,
    pub model: Option<String>,
}

/// Reduces a fork request's engine and model fields against the
/// resolved boundary's binding.
pub fn reduce_overrides(
    anchor: &ForkAnchor,
    engine: Option<&str>,
    model: Option<&str>,
) -> ForkOverrides {
    ForkOverrides {
        engine: engine
            .filter(|engine| *engine != anchor.engine)
            .map(str::to_owned),
        model: model
            .filter(|model| *model != anchor.model)
            .map(str::to_owned),
    }
}

/// The mechanism a fork at this boundary takes: the native
/// truncate-copy needs the boundary's native extension and no effective
/// override; everything else rides the carry renderer.
pub fn mechanism(anchor: &ForkAnchor, overrides: &ForkOverrides) -> ForkMechanism {
    if anchor.native_session.is_some() && overrides.engine.is_none() && overrides.model.is_none() {
        ForkMechanism::Native
    } else {
        ForkMechanism::Carry
    }
}

/// Filters a parent log through the resolved boundary to the frames
/// the carry renderer consumes for the root agent: its inputs, its
/// final texts, its tool starts with their output and finishes, and its
/// turn starts. Inputs not consumed at the boundary - by the consume rule
/// in [`ctx_wire::consume`], read over the whole log - are resolved out
/// here, where the `agent.steered` records and later turns' input lists
/// are in view: the parent's model never saw a queued-unconsumed input,
/// while an injected steer is consumed conversation the replay must
/// render. An injected input keeps its `agent.steered` record too, so
/// the replay still reads it as joining the turn it was injected into.
pub fn prefix_frames(frames: &[EventFrame], boundary: u64) -> Vec<EventFrame> {
    let events: Vec<(u64, Event)> = frames
        .iter()
        .filter_map(|frame| {
            Event::decode(&frame.r#type, &frame.data)
                .ok()
                .map(|event| (frame.seq, event))
        })
        .collect();
    let Some(root) = root_agent(&events) else {
        return Vec::new();
    };
    let consumers = consume::consumers(&events, root);
    let mut calls: BTreeSet<&str> = BTreeSet::new();
    let mut keep: BTreeSet<u64> = BTreeSet::new();
    // The root's latest `agent.steered` since its last input: the accept
    // record an input pairs with.
    let mut steer: Option<u64> = None;
    for (index, (seq, event)) in events.iter().enumerate() {
        if *seq > boundary {
            break;
        }
        let kept = match event {
            Event::AgentSteered(e) if e.agent_id == root => {
                steer = Some(*seq);
                false
            }
            Event::AgentInput(e) if e.agent_id == root => {
                let paired = steer.take();
                match consumers[index] {
                    Some(Consumer::Turn(turn)) => events[turn].0 <= boundary,
                    Some(Consumer::Injected) => {
                        keep.extend(paired);
                        true
                    }
                    Some(Consumer::Queued) | None => false,
                }
            }
            Event::TurnStarted(e) => e.agent_id == root,
            Event::AgentText(e) => e.agent_id == root && e.r#final != Some(false),
            Event::ToolStarted(e) => {
                if e.agent_id == root {
                    calls.insert(&e.call_id);
                } else {
                    calls.remove(e.call_id.as_str());
                }
                e.agent_id == root
            }
            Event::ToolOutput(e) => calls.contains(e.call_id.as_str()),
            Event::ToolFinished(e) => calls.contains(e.call_id.as_str()),
            _ => false,
        };
        if kept {
            keep.insert(*seq);
        }
    }
    frames
        .iter()
        .filter(|frame| keep.contains(&frame.seq))
        .cloned()
        .collect()
}

/// Writes a fork's render-prefix snapshot: the parent's own log
/// filtered through the boundary, preceded by the parent's snapshot
/// when the parent is itself a fork, so a fork-of-fork chain flattens
/// into one file at creation. A parent snapshot that cannot be read is
/// skipped - a parent-side loss never fails the fork - and reported
/// through the returned flag: `true` means the inherited history was
/// truncated to the fork's own slice. A failure writing the fork's own
/// file errors.
///
/// # Errors
///
/// Returns an error when the snapshot cannot be written at `dst`.
pub fn write_prefix_snapshot(
    parent_snapshot: Option<&Path>,
    parent_frames: &[EventFrame],
    boundary: u64,
    dst: &Path,
) -> io::Result<bool> {
    let mut truncated = false;
    let mut data = Vec::new();
    if let Some(path) = parent_snapshot {
        match fs::read(path) {
            Ok(bytes) => data.extend_from_slice(&bytes),
            Err(e) => {
                truncated = true;
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "parent fork-prefix snapshot unreadable; the fork inherits its own slice only"
                );
            }
        }
    }
    for frame in prefix_frames(parent_frames, boundary) {
        let line = serde_json::to_vec(&frame).map_err(io::Error::other)?;
        data.extend_from_slice(&line);
        data.push(b'\n');
    }
    fs::write(dst, data)?;
    Ok(truncated)
}

/// Reads a fork's render-prefix snapshot back as frames in file order.
/// A flattened fork-of-fork snapshot spans several source sessions and
/// its seqs restart at every hop, so file order is the only order the
/// frames carry; consumers must not sort them or key on seq or sid.
///
/// # Errors
///
/// Returns an error when the file cannot be read or a line does not
/// parse as an event frame.
pub fn read_prefix_snapshot(path: &Path) -> io::Result<Vec<EventFrame>> {
    let data = fs::read_to_string(path)?;
    data.lines()
        .map(|line| serde_json::from_str(line).map_err(io::Error::other))
        .collect()
}

/// Clones a workspace tree host-side for a `copy` fork: regular files
/// and directories with their modes, symlinks as symlinks, every
/// created entry handed to the sandbox user best-effort. Fifos,
/// sockets, and device nodes carry no workspace content and are
/// skipped. One non-atomic walk: a live parent may write during it, so
/// source entries that vanish or refuse to read are skipped with a
/// warning, while a failure writing the clone itself errors. A source
/// root that cannot be read leaves the clone empty and is reported
/// through the returned flag: `true` means the copy degraded to a
/// fresh workspace.
///
/// # Errors
///
/// Returns an error when an entry cannot be written under `dst`.
pub fn clone_workspace(src: &Path, dst: &Path) -> io::Result<bool> {
    match fs::read_dir(src) {
        Ok(entries) => {
            clone_entries(entries, dst)?;
            Ok(false)
        }
        Err(e) => {
            tracing::warn!(path = %src.display(), error = %e, "workspace source unreadable; skipped");
            Ok(true)
        }
    }
}

/// One directory level of the workspace clone.
fn clone_entries(entries: fs::ReadDir, dst: &Path) -> io::Result<()> {
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let Ok(meta) = fs::symlink_metadata(&from) else {
            continue;
        };
        let file_type = meta.file_type();
        if file_type.is_dir() {
            // Created default-writable so a read-only source mode
            // cannot fail the children; the source mode lands after
            // the recursion.
            fs::create_dir(&to)?;
            match fs::read_dir(&from) {
                Ok(children) => clone_entries(children, &to)?,
                Err(e) => {
                    tracing::warn!(path = %from.display(), error = %e, "workspace entry vanished mid-clone; skipped");
                }
            }
            fs::set_permissions(&to, meta.permissions())?;
            grant_to_sandbox_user(&to);
        } else if file_type.is_symlink() {
            let Ok(target) = fs::read_link(&from) else {
                continue;
            };
            std::os::unix::fs::symlink(target, &to)?;
        } else if file_type.is_file() {
            // fs::copy preserves the source permission bits.
            match fs::copy(&from, &to) {
                Ok(_) => grant_to_sandbox_user(&to),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    tracing::warn!(path = %from.display(), "workspace entry vanished mid-clone; skipped");
                }
                Err(e) => return Err(e),
            }
        } else {
            tracing::warn!(path = %from.display(), "workspace entry is not a regular file; skipped");
        }
    }
    Ok(())
}

/// The root agent: the first ctx-sourced parentless `agent.started`.
fn root_agent(events: &[(u64, Event)]) -> Option<&str> {
    events.iter().find_map(|(_, event)| match event {
        Event::AgentStarted(started)
            if started.parent_id.is_none() && started.source == AgentSource::Ctx =>
        {
            Some(started.agent_id.as_str())
        }
        _ => None,
    })
}

/// The seq resolution aims at. A seq naming a root `agent.input` moves
/// to just before the turn that consumed the input: the turn running at
/// accept for an injected steer no later turn lists, else the input's
/// consuming turn - the log tail when none has started yet, since the
/// eventual consumer sits past every boundary known now. Any other seq
/// is its own target.
fn boundary_target(events: &[(u64, Event)], root: Option<&str>, seq: u64, tail: u64) -> u64 {
    let Some(root) = root else {
        return seq;
    };
    let Some(index) = events.iter().position(|(s, _)| *s == seq) else {
        return seq;
    };
    match consume::consumers(events, root)[index] {
        Some(Consumer::Turn(turn)) => events[turn].0 - 1,
        Some(Consumer::Queued) => tail,
        Some(Consumer::Injected) | None => seq,
    }
}

/// Best-effort boundaries scanned from the log: each root `usage` event
/// past `after` marks a settled turn end, carrying the binding the turn
/// ran under - tracked from the root's start and rebind events and
/// snapshot at turn start, so a rebind accepted mid-turn stays off the
/// turn that was already running. Scanned boundaries are carry-only:
/// none carries the native extension.
fn usage_boundaries(events: &[(u64, Event)], root: Option<&str>, after: u64) -> Vec<ForkAnchor> {
    let Some(root) = root else {
        return Vec::new();
    };
    let mut engine = String::new();
    let mut model = String::new();
    let mut turn = (String::new(), String::new());
    let mut boundaries = Vec::new();
    for (seq, event) in events {
        match event {
            Event::AgentStarted(started) if started.agent_id == root => {
                engine.clone_from(&started.engine);
                model = started.model.clone().unwrap_or_default();
                turn = (engine.clone(), model.clone());
            }
            Event::AgentEngine(rebind) if rebind.agent_id == root => {
                engine.clone_from(&rebind.engine);
                model.clone_from(&rebind.model);
            }
            Event::AgentModel(rebind) if rebind.agent_id == root => {
                model.clone_from(&rebind.model);
            }
            Event::TurnStarted(started) if started.agent_id == root => {
                turn = (engine.clone(), model.clone());
            }
            Event::Usage(usage) if usage.agent_id == root && *seq > after => {
                boundaries.push(ForkAnchor {
                    seq: *seq,
                    engine: turn.0.clone(),
                    model: turn.1.clone(),
                    native_session: None,
                    path: None,
                    bytes: None,
                    sha256: None,
                    usage_baseline: None,
                });
            }
            _ => {}
        }
    }
    boundaries
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

    use std::collections::BTreeMap;

    use serde_json::json;

    use ctx_wire::wire::{
        AgentInput, AgentModel, AgentStarted, AgentSteered, AgentText, Delivery, SessionCreate,
        SessionState, ToolFinished, ToolOutput, ToolStarted, TurnStarted, Usage,
    };

    use super::*;
    use crate::store::AgentMeta;

    fn frames(events: &[Event]) -> Vec<EventFrame> {
        events
            .iter()
            .enumerate()
            .map(|(i, event)| EventFrame::new("s1", u64::try_from(i).unwrap() + 1, event).unwrap())
            .collect()
    }

    fn anchor(seq: u64) -> ForkAnchor {
        ForkAnchor {
            seq,
            engine: "fake".to_owned(),
            model: "fake-1".to_owned(),
            native_session: None,
            path: None,
            bytes: None,
            sha256: None,
            usage_baseline: None,
        }
    }

    fn native_anchor(seq: u64) -> ForkAnchor {
        ForkAnchor {
            native_session: Some("es1".to_owned()),
            path: Some("transcripts/es1.jsonl".into()),
            bytes: Some(7),
            sha256: Some("beef".to_owned()),
            ..anchor(seq)
        }
    }

    fn meta_with(anchors: Vec<ForkAnchor>) -> SessionMeta {
        SessionMeta {
            config: SessionCreate::default(),
            state: SessionState::WaitingInput,
            applied_seq: 0,
            stop_cause: None,
            agents: BTreeMap::from([(
                "a1".to_owned(),
                AgentMeta {
                    parent_id: None,
                    engine: "fake".to_owned(),
                    model: "fake-1".to_owned(),
                    effort: None,
                    definition: None,
                    tools: None,
                    max_turns: None,
                    system_prompt_extra: None,
                    depth: 0,
                    status: None,
                    handoff_triggered: false,
                    stop_cause: None,
                    engine_sessions: BTreeMap::new(),
                    engine_marks: BTreeMap::new(),
                    turns_used: 0,
                    spent_usd: 0.0,
                    native: None,
                    anchors,
                    usage_baselines: BTreeMap::new(),
                    queue: Vec::new(),
                    retry: None,
                    rate_waited_s: 0,
                    rate_backoff: 0,
                    overload_waited_s: 0,
                    overload_backoff: 0,
                    input_turn: None,
                    held: 0,
                    unanchored: Vec::new(),
                    ..AgentMeta::default()
                },
            )]),
            pins: BTreeMap::new(),
            kit: None,
            owner: None,
            lineage: None,
            ending: None,
        }
    }

    fn started() -> Event {
        Event::AgentStarted(AgentStarted {
            agent_id: "a1".to_owned(),
            parent_id: None,
            engine: "fake".to_owned(),
            source: AgentSource::Ctx,
            model: Some("fake-1".to_owned()),
            effort: None,
            name: None,
            depth: 0,
            definition: None,
            phase_index: None,
            phase_title: None,
        })
    }

    fn input(text: &str) -> Event {
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: text.to_owned(),
            ..AgentInput::default()
        })
    }

    fn turn() -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            ..TurnStarted::default()
        })
    }

    fn listing(inputs: &[u64]) -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: Some(inputs.to_vec()),
        })
    }

    fn nudge_turn() -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: true,
            inputs: None,
        })
    }

    fn usage() -> Event {
        Event::Usage(Usage {
            agent_id: "a1".to_owned(),
            input_tokens: 3,
            cached_input_tokens: None,
            output_tokens: 2,
            cost_usd: None,
        })
    }

    fn steered(delivery: Delivery, text: &str) -> Event {
        Event::AgentSteered(AgentSteered {
            agent_id: "a1".to_owned(),
            delivery,
            text: text.to_owned(),
        })
    }

    /// started(1) input(2) turn(3) usage(4) input(5) turn(6) usage(7):
    /// two settled turns, boundaries at 4 and 7.
    fn two_turn_log() -> Vec<EventFrame> {
        frames(&[
            started(),
            input("one"),
            turn(),
            usage(),
            input("two"),
            turn(),
            usage(),
        ])
    }

    #[test]
    fn resolution_picks_the_greatest_anchor_at_or_before_the_request() {
        let meta = meta_with(vec![anchor(4), anchor(7)]);
        let log = two_turn_log();
        assert_eq!(resolve(&meta, &log, Some(4)).unwrap().seq, 4);
        assert_eq!(resolve(&meta, &log, Some(6)).unwrap().seq, 4);
        assert_eq!(resolve(&meta, &log, Some(7)).unwrap().seq, 7);
    }

    #[test]
    fn an_absent_seq_selects_the_newest_anchor() {
        let meta = meta_with(vec![anchor(4), anchor(7)]);
        assert_eq!(resolve(&meta, &two_turn_log(), None).unwrap().seq, 7);
    }

    #[test]
    fn a_zero_seq_and_a_past_tail_seq_are_invalid() {
        let meta = meta_with(vec![anchor(4)]);
        let log = two_turn_log();
        let zero = resolve(&meta, &log, Some(0)).unwrap_err();
        assert!(zero.to_string().starts_with("invalid seq:"), "{zero}");
        let past = resolve(&meta, &log, Some(8)).unwrap_err();
        assert!(past.to_string().contains("past the log tail 7"), "{past}");
    }

    #[test]
    fn a_seq_before_the_first_boundary_is_invalid() {
        let meta = meta_with(vec![anchor(4), anchor(7)]);
        let log = two_turn_log();
        // Seq 1 precedes every boundary; seq 2 names the create prompt's
        // input, whose consuming turn is the first - nothing precedes it
        // to inherit.
        for seq in [1, 2] {
            let err = resolve(&meta, &log, Some(seq)).unwrap_err();
            assert!(
                err.to_string()
                    .contains("no conversation boundary at or before"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_pre_anchor_log_resolves_over_root_usage_events() {
        // A rebind between the turns: the second turn's boundary carries
        // the rebound model. The third turn ends without usage and is no
        // boundary on this path.
        let log = frames(&[
            started(),
            input("one"),
            turn(),
            usage(),
            Event::AgentModel(AgentModel {
                agent_id: "a1".to_owned(),
                model: "fake-2".to_owned(),
                effort: None,
            }),
            input("two"),
            turn(),
            usage(),
            input("three"),
            turn(),
        ]);
        let meta = meta_with(Vec::new());
        let first = resolve(&meta, &log, Some(7)).unwrap();
        assert_eq!(first.seq, 4);
        assert_eq!(first.model, "fake-1");
        let second = resolve(&meta, &log, None).unwrap();
        assert_eq!(second.seq, 8);
        assert_eq!(second.model, "fake-2");
        assert_eq!(
            second.native_session, None,
            "scanned boundaries carry no native extension"
        );
    }

    #[test]
    fn settled_turns_past_the_newest_anchor_resolve_carry_only() {
        // Only the first turn's anchor survived; the second settled turn
        // is visible through its usage event alone.
        let meta = meta_with(vec![native_anchor(4)]);
        let log = two_turn_log();
        let lost = resolve(&meta, &log, None).unwrap();
        assert_eq!(lost.seq, 7);
        assert_eq!(lost.native_session, None);
        let kept = resolve(&meta, &log, Some(6)).unwrap();
        assert_eq!(
            kept,
            native_anchor(4),
            "a surviving anchor resolves verbatim"
        );
    }

    #[test]
    fn a_queued_inputs_seq_resolves_before_its_consuming_turn() {
        // started(1) input(2) turn(3) input-mid-turn(4) usage(5)
        // input-idle(6) turn(7) usage(8): the mid-turn input at 4 is
        // consumed by the turn at 7, so it resolves to the running
        // turn's boundary at 5; the idle input at 6 resolves there too.
        let log = frames(&[
            started(),
            input("one"),
            turn(),
            input("edit me"),
            usage(),
            input("also queued"),
            turn(),
            usage(),
        ]);
        let meta = meta_with(vec![anchor(5), anchor(8)]);
        assert_eq!(resolve(&meta, &log, Some(4)).unwrap().seq, 5);
        assert_eq!(resolve(&meta, &log, Some(6)).unwrap().seq, 5);
    }

    #[test]
    fn an_injected_inputs_seq_resolves_before_the_running_turn() {
        // The steer at 7 injected its text into the turn running since
        // 6, so that turn is the consumer and the input resolves to the
        // boundary before it, at 4.
        let log = frames(&[
            started(),
            input("one"),
            turn(),
            usage(),
            input("two"),
            turn(),
            steered(Delivery::Injected, "join in"),
            input("join in"),
            usage(),
        ]);
        let meta = meta_with(vec![anchor(4), anchor(9)]);
        assert_eq!(
            resolve(&meta, &log, Some(8)).unwrap().seq,
            4,
            "the running turn consumed the injection, so its own exchange is not inherited"
        );
    }

    #[test]
    fn an_unconsumed_inputs_seq_resolves_to_the_newest_boundary() {
        // The input at 5 has no consuming turn yet; every boundary known
        // now precedes its eventual consumer.
        let log = frames(&[started(), input("one"), turn(), usage(), input("pending")]);
        let meta = meta_with(vec![anchor(4)]);
        assert_eq!(resolve(&meta, &log, Some(5)).unwrap().seq, 4);
    }

    #[test]
    fn the_prefix_filter_keeps_the_roots_renderer_kinds_through_the_boundary() {
        let text = |agent: &str, body: &str, fin: Option<bool>| {
            Event::AgentText(AgentText {
                agent_id: agent.to_owned(),
                text: body.to_owned(),
                r#final: fin,
            })
        };
        let tool_started = |agent: &str, call: &str| {
            Event::ToolStarted(ToolStarted {
                agent_id: agent.to_owned(),
                call_id: call.to_owned(),
                tool: "Shell".to_owned(),
                args: json!({}),
                display_name: None,
            })
        };
        let tool_finished = |call: &str| {
            Event::ToolFinished(ToolFinished {
                call_id: call.to_owned(),
                ok: true,
                result: None,
                error: None,
            })
        };
        // 1 started, 2 input, 3 turn, 4 partial text, 5 root tool start,
        // 6 child tool start, 7 child tool finish, 8 root tool finish,
        // 9 final text, 10 usage, 11 input past the boundary.
        let log = frames(&[
            started(),
            input("go"),
            turn(),
            text("a1", "thinking", Some(false)),
            tool_started("a1", "c1"),
            tool_started("a2", "c2"),
            tool_finished("c2"),
            tool_finished("c1"),
            text("a1", "done", Some(true)),
            usage(),
            input("after"),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 10).iter().map(|f| f.seq).collect();
        assert_eq!(kept, vec![2, 3, 5, 8, 9]);
    }

    #[test]
    fn the_prefix_filter_keeps_the_output_of_the_calls_it_keeps() {
        let tool_started = |agent: &str, call: &str| {
            Event::ToolStarted(ToolStarted {
                agent_id: agent.to_owned(),
                call_id: call.to_owned(),
                tool: "bash".to_owned(),
                args: json!({"command": "cargo test"}),
                display_name: None,
            })
        };
        let tool_output = |call: &str| {
            Event::ToolOutput(ToolOutput {
                call_id: call.to_owned(),
                chunk: "test result: FAILED\n".to_owned(),
            })
        };
        // 1 started, 2 input, 3 turn, 4 root tool start, 5 child tool
        // start, 6 root output, 7 child output, 8 usage, 9 root output
        // past the boundary.
        let log = frames(&[
            started(),
            input("go"),
            turn(),
            tool_started("a1", "c1"),
            tool_started("a2", "c2"),
            tool_output("c1"),
            tool_output("c2"),
            usage(),
            tool_output("c1"),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 8).iter().map(|f| f.seq).collect();
        assert_eq!(kept, vec![2, 3, 4, 6]);
    }

    #[test]
    fn a_childs_start_on_a_call_id_the_root_used_ends_the_roots_pairing() {
        let tool_started = |agent: &str| {
            Event::ToolStarted(ToolStarted {
                agent_id: agent.to_owned(),
                call_id: "c1".to_owned(),
                tool: "bash".to_owned(),
                args: json!({}),
                display_name: None,
            })
        };
        let tool_output = Event::ToolOutput(ToolOutput {
            call_id: "c1".to_owned(),
            chunk: "theirs\n".to_owned(),
        });
        let tool_finished = Event::ToolFinished(ToolFinished {
            call_id: "c1".to_owned(),
            ok: true,
            result: None,
            error: None,
        });
        // 1 started, 2 input, 3 turn, 4 root start c1, 5 root finish c1,
        // 6 child start c1, 7 child output, 8 child finish, 9 usage.
        let log = frames(&[
            started(),
            input("go"),
            turn(),
            tool_started("a1"),
            tool_finished.clone(),
            tool_started("a2"),
            tool_output,
            tool_finished,
            usage(),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 9).iter().map(|f| f.seq).collect();
        assert_eq!(kept, vec![2, 3, 4, 5]);
    }

    #[test]
    fn the_prefix_filter_splits_boundary_turn_inputs_by_delivery() {
        // 1 started, 2 input, 3 turn, 4-5 an injected steer with its
        // input, 6-7 a queued steer with its input, 8 final text,
        // 9 usage: at the boundary the injected input was consumed by
        // the running turn while the queued one awaits the next.
        let log = frames(&[
            started(),
            input("go"),
            turn(),
            steered(Delivery::Injected, "join in"),
            input("join in"),
            steered(Delivery::Queued, "later"),
            input("later"),
            Event::AgentText(AgentText {
                agent_id: "a1".to_owned(),
                text: "done".to_owned(),
                r#final: Some(true),
            }),
            usage(),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 9).iter().map(|f| f.seq).collect();
        assert_eq!(
            kept,
            vec![2, 3, 4, 5, 8],
            "the injected input keeps its steer record; the queued one keeps neither"
        );
    }

    #[test]
    fn a_snapshot_keeps_an_injected_input_with_the_turn_it_joined() {
        // started(1) input(2) turn[2](3) steered-injected(4) input(5)
        // usage(6) input(7) turn[7](8) usage(9): the steer joined the
        // first turn; the later turn lists only its own input.
        let log = frames(&[
            started(),
            input("one"),
            listing(&[2]),
            steered(Delivery::Injected, "join in"),
            input("join in"),
            usage(),
            input("two"),
            listing(&[7]),
            usage(),
        ]);
        let snapshot: Vec<(u64, Event)> = prefix_frames(&log, 9)
            .iter()
            .map(|f| (f.seq, Event::decode(&f.r#type, &f.data).unwrap()))
            .collect();
        let seqs: Vec<u64> = snapshot.iter().map(|(seq, _)| *seq).collect();
        assert_eq!(seqs, vec![2, 3, 4, 5, 7, 8]);
        let consumers = consume::consumers(&snapshot, "a1");
        assert_eq!(
            consumers[3],
            Some(Consumer::Injected),
            "the replay tags the steer with the turn it joined, not a turn of its own"
        );
        assert_eq!(consumers[4], Some(Consumer::Turn(5)));
    }

    #[test]
    fn a_nudge_turn_neither_consumes_an_input_nor_resolves_its_seq() {
        // started(1) input(2) turn(3) input-queued(4) nudge(5) usage(6)
        // input(7) turn(8) usage(9): the nudge resumed the first turn, so
        // the queued input at 4 waits for the draining turn at 8.
        let log = frames(&[
            started(),
            input("one"),
            turn(),
            input("queued"),
            nudge_turn(),
            usage(),
            input("two"),
            turn(),
            usage(),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 6).iter().map(|f| f.seq).collect();
        assert_eq!(
            kept,
            vec![2, 3, 5],
            "the queued input is unconsumed at the nudge turn's boundary"
        );
        let meta = meta_with(vec![anchor(6), anchor(9)]);
        assert_eq!(
            resolve(&meta, &log, Some(4)).unwrap().seq,
            6,
            "the consumer is the draining turn at 8, so the nudge boundary precedes it"
        );
    }

    #[test]
    fn a_listing_turn_consumes_only_its_listed_inputs_at_the_boundary() {
        // started(1) input(2) turn[2](3) input-a(4) input-b(5) usage(6)
        // turn[4](7) usage(8) turn[5](9) usage(10): a and b were queued
        // behind the first turn and drained by different turns.
        let log = frames(&[
            started(),
            input("one"),
            listing(&[2]),
            input("a"),
            input("b"),
            usage(),
            listing(&[4]),
            usage(),
            listing(&[5]),
            usage(),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 8).iter().map(|f| f.seq).collect();
        assert_eq!(
            kept,
            vec![2, 3, 4, 7],
            "b is listed only by the turn past the boundary, so it is still queued there"
        );
        let meta = meta_with(vec![anchor(6), anchor(8), anchor(10)]);
        assert_eq!(resolve(&meta, &log, Some(4)).unwrap().seq, 6);
        assert_eq!(
            resolve(&meta, &log, Some(5)).unwrap().seq,
            8,
            "b resolves before the turn that lists it, not the first turn after it"
        );
    }

    #[test]
    fn a_refused_injection_belongs_to_the_turn_that_lists_it() {
        // started(1) input(2) turn[2](3) steered-injected(4) input(5)
        // usage(6) turn[5](7) usage(8): the running turn refused the
        // injection and the next turn delivered it.
        let log = frames(&[
            started(),
            input("one"),
            listing(&[2]),
            steered(Delivery::Injected, "join in"),
            input("join in"),
            usage(),
            listing(&[5]),
            usage(),
        ]);
        let kept: Vec<u64> = prefix_frames(&log, 6).iter().map(|f| f.seq).collect();
        assert_eq!(kept, vec![2, 3]);
        let meta = meta_with(vec![anchor(6), anchor(8)]);
        assert_eq!(resolve(&meta, &log, Some(5)).unwrap().seq, 6);
    }

    #[test]
    fn the_snapshot_reads_back_in_file_order() {
        let dir = tempfile::tempdir().unwrap();
        // A parent-fork snapshot whose seqs run past where the parent's
        // own slice restarts: the flattened file is multi-sid and
        // non-monotonic in seq, and file order is what survives.
        let inherited: Vec<EventFrame> = [(5, input("origin")), (6, turn())]
            .iter()
            .map(|(seq, event)| EventFrame::new("g1", *seq, event).unwrap())
            .collect();
        let inherited_path = dir.path().join("parent-prefix.jsonl");
        let mut data = Vec::new();
        for frame in &inherited {
            data.extend_from_slice(&serde_json::to_vec(frame).unwrap());
            data.push(b'\n');
        }
        fs::write(&inherited_path, data).unwrap();
        let dst = dir.path().join(FORK_PREFIX_FILE);
        let truncated =
            write_prefix_snapshot(Some(&inherited_path), &two_turn_log(), 4, &dst).unwrap();
        assert!(!truncated);
        let read = read_prefix_snapshot(&dst).unwrap();
        assert_eq!(read[..inherited.len()], inherited[..]);
        assert!(read[inherited.len()..].iter().all(|f| f.sid == "s1"));
        let seqs: Vec<u64> = read.iter().map(|f| f.seq).collect();
        assert_eq!(seqs, vec![5, 6, 2, 3]);
    }

    #[test]
    fn overrides_reduce_against_the_anchors_binding() {
        let anchor = anchor(4);
        let absent = reduce_overrides(&anchor, None, None);
        assert_eq!(
            absent,
            ForkOverrides {
                engine: None,
                model: None
            }
        );
        let equal = reduce_overrides(&anchor, Some("fake"), Some("fake-1"));
        assert_eq!(
            equal,
            ForkOverrides {
                engine: None,
                model: None
            }
        );
        let switched = reduce_overrides(&anchor, Some("other"), Some("fake-1"));
        assert_eq!(switched.engine.as_deref(), Some("other"));
        assert_eq!(switched.model, None);
    }

    #[test]
    fn the_verified_prefix_reads_exactly_the_anchored_bytes_of_a_grown_file() {
        let dir = tempfile::tempdir().unwrap();
        let rel = Path::new("t.jsonl");
        let prefix = b"line one\n";
        fs::write(dir.path().join(rel), b"line one\nline two appended later\n").unwrap();
        let bytes = u64::try_from(prefix.len()).unwrap();
        let read = verified_prefix(dir.path(), rel, bytes, &sha256_hex(prefix)).unwrap();
        assert_eq!(read, prefix);
    }

    #[test]
    fn a_link_in_place_of_an_anchored_transcript_is_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let content = b"line one\n";
        fs::write(outside.path().join("t.jsonl"), content).unwrap();
        std::os::unix::fs::symlink(outside.path().join("t.jsonl"), dir.path().join("t.jsonl"))
            .unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("sub")).unwrap();
        for rel in ["t.jsonl", "sub/t.jsonl"] {
            let refused = verified_prefix(dir.path(), Path::new(rel), 9, &sha256_hex(content));
            assert_eq!(
                refused.unwrap_err(),
                "could not be read: symlink in path",
                "{rel}"
            );
        }
    }

    const OVER: &str = "is over the limit of 134217728 bytes";

    /// The anchored bytes of the file are intact, so its length alone
    /// decides.
    #[test]
    fn an_oversized_transcript_is_refused_whatever_its_prefix_holds() {
        let dir = tempfile::tempdir().unwrap();
        let rel = Path::new("t.jsonl");
        let file = fs::File::create(dir.path().join(rel)).unwrap();
        let anchored = sha256_hex(&[0; 9]);
        for len in [(128 << 20) + 1, 200 << 30] {
            file.set_len(len).unwrap();
            let refused = verified_prefix(dir.path(), rel, 9, &anchored);
            assert_eq!(refused.unwrap_err(), OVER, "{len}");
            assert_eq!(read_transcript(dir.path(), rel).unwrap_err(), OVER, "{len}");
        }
        file.set_len(128 << 20).unwrap();
        verified_prefix(dir.path(), rel, 9, &anchored).unwrap();
        let refused = verified_prefix(dir.path(), rel, (128 << 20) + 1, &anchored);
        assert_eq!(refused.unwrap_err(), OVER);
    }

    /// Files in `/proc` report a length of 0 whatever they hold, as a file
    /// does that grows once its length was looked up.
    #[test]
    fn a_transcript_longer_than_its_reported_length_is_cut_off_at_the_limit() {
        let root = Path::new("/proc/self");
        let rel = Path::new("status");
        assert_eq!(fs::metadata(root.join(rel)).unwrap().len(), 0);
        let refused = read_capped(root, rel, 16);
        assert_eq!(refused.unwrap_err(), "is over the limit of 16 bytes");
        read_capped(root, rel, 1 << 20).unwrap();
    }

    #[test]
    fn a_missing_short_or_rewritten_file_names_its_divergence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.jsonl");
        let read = |sha256: &str| verified_prefix(dir.path(), Path::new("t.jsonl"), 9, sha256);
        let anchored = sha256_hex(b"line one\n");
        let missing = read(&anchored).unwrap_err();
        assert!(missing.starts_with("could not be read:"), "{missing}");

        fs::write(&path, b"short\n").unwrap();
        let short = read(&anchored).unwrap_err();
        assert_eq!(short, "holds 6 bytes, short of the anchored 9");

        fs::write(&path, b"rewritten\n").unwrap();
        let diverged = read(&anchored).unwrap_err();
        assert_eq!(diverged, "does not match the anchored digest");
    }

    #[test]
    fn the_mechanism_is_native_only_for_an_unoverridden_native_anchor() {
        let native = native_anchor(4);
        let plain = anchor(4);
        let none = ForkOverrides {
            engine: None,
            model: None,
        };
        let model = ForkOverrides {
            engine: None,
            model: Some("fake-2".to_owned()),
        };
        assert_eq!(mechanism(&native, &none), ForkMechanism::Native);
        assert_eq!(mechanism(&native, &model), ForkMechanism::Carry);
        assert_eq!(mechanism(&plain, &none), ForkMechanism::Carry);
    }
}
