//! Conversation-boundary resolution for session forks: the anchor rule
//! over the root agent's stamped fork anchors, a best-effort usage scan
//! for logs predating anchors and for settled root turns visible past
//! the newest anchor, and the override reduction that decides a fork's
//! starting binding and mechanism.

use ctx_wire::wire::{AgentSource, Delivery, Event, EventFrame, ForkMechanism};

use crate::store::{ForkAnchor, SessionMeta};

/// A fork-resolution failure; every variant is a create-style `invalid`
/// naming the offending request field.
#[derive(Debug, thiserror::Error)]
pub enum ForkError {
    #[error("invalid seq: {detail}")]
    InvalidSeq { detail: String },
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
/// mark settled turn ends best-effort and resolve carry-only.
///
/// # Errors
///
/// Returns [`ForkError::InvalidSeq`] for a seq of 0, one past the log
/// tail, or one with no conversation boundary at or before it.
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
    let anchors = root
        .and_then(|id| meta.agents.get(id))
        .map(|agent| agent.anchors.as_slice())
        .unwrap_or_default();
    let newest = anchors.last().map_or(0, |anchor| anchor.seq);
    let scanned = usage_boundaries(&events, root, newest);
    anchors
        .iter()
        .chain(scanned.iter())
        .filter(|anchor| anchor.seq <= target)
        .max_by_key(|anchor| anchor.seq)
        .cloned()
        .ok_or_else(|| ForkError::InvalidSeq {
            detail: match requested {
                Some(seq) => format!("no conversation boundary at or before {seq}"),
                None => "the log holds no conversation boundary".to_owned(),
            },
        })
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
/// accept for an injected steer, else the next root turn to start - the
/// log tail when none has started yet, since the eventual consumer sits
/// past every boundary known now. Any other seq is its own target.
fn boundary_target(events: &[(u64, Event)], root: Option<&str>, seq: u64, tail: u64) -> u64 {
    let Some(root) = root else {
        return seq;
    };
    let Some((_, Event::AgentInput(input))) = events.iter().find(|(s, _)| *s == seq) else {
        return seq;
    };
    if input.agent_id != root || injected(events, root, seq, &input.text) {
        return seq;
    }
    events
        .iter()
        .find(|(s, event)| {
            *s > seq && matches!(event, Event::TurnStarted(turn) if turn.agent_id == root)
        })
        .map_or(tail, |(s, _)| *s - 1)
}

/// Whether the input at `seq` was injected into a running turn: its
/// steer accept record - the closest preceding root `agent.steered`
/// with no other root input between - carries the injected delivery.
fn injected(events: &[(u64, Event)], root: &str, seq: u64, text: &str) -> bool {
    events
        .iter()
        .rev()
        .filter(|(s, _)| *s < seq)
        .find_map(|(_, event)| match event {
            Event::AgentInput(input) if input.agent_id == root => Some(false),
            Event::AgentSteered(steer) if steer.agent_id == root => {
                Some(steer.text == text && steer.delivery == Delivery::Injected)
            }
            _ => None,
        })
        .unwrap_or(false)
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

    use ctx_wire::wire::{
        AgentInput, AgentModel, AgentStarted, AgentSteered, SessionCreate, SessionState,
        TurnStarted, Usage,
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
                    engine_sessions: BTreeMap::new(),
                    engine_marks: BTreeMap::new(),
                    pending_rebind: None,
                    turns_used: 0,
                    spent_usd: 0.0,
                    native: None,
                    anchors,
                },
            )]),
            pins: BTreeMap::new(),
            kit: None,
            owner: None,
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
        })
    }

    fn turn() -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
        })
    }

    fn usage() -> Event {
        Event::Usage(Usage {
            agent_id: "a1".to_owned(),
            input_tokens: 3,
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
