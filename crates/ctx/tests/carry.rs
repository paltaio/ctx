//! The carry renderer over synthetic event logs: turn grouping, tool
//! lines, the degradation tiers, the exhaustion order, the never-drop
//! set, the structural floor, framing, and determinism.

use ctx::carry::{self, CarryElision, CarryFraming};
use ctx::wire::{
    AgentInput, AgentReasoning, AgentText, Event, Notify, ToolFinished, ToolOutput, ToolStarted,
    TurnInterrupted, TurnStarted, Usage,
};
use serde_json::json;

const AGENT: &str = "a1";

fn input(text: &str) -> Event {
    Event::AgentInput(AgentInput {
        agent_id: AGENT.to_owned(),
        text: text.to_owned(),
    })
}

fn final_text(text: &str) -> Event {
    Event::AgentText(AgentText {
        agent_id: AGENT.to_owned(),
        text: text.to_owned(),
        r#final: Some(true),
    })
}

fn turn_started() -> Event {
    Event::TurnStarted(TurnStarted {
        agent_id: AGENT.to_owned(),
        nudge: false,
    })
}

fn nudge_started() -> Event {
    Event::TurnStarted(TurnStarted {
        agent_id: AGENT.to_owned(),
        nudge: true,
    })
}

fn bash(call: &str, cmd: &str) -> Event {
    Event::ToolStarted(ToolStarted {
        agent_id: AGENT.to_owned(),
        call_id: call.to_owned(),
        tool: "bash".to_owned(),
        args: json!({"command": cmd}),
    })
}

fn bash_exit(call: &str, code: i64) -> Event {
    Event::ToolFinished(ToolFinished {
        call_id: call.to_owned(),
        ok: code == 0,
        result: Some(json!({"exit_code": code, "aggregated_output": "TOOL-BODY"})),
        error: None,
    })
}

/// A scripted history: per turn one queued input, the `turn.started`
/// that consumes it, one bash call with its exit, and one final text.
fn history(turns: usize) -> Vec<Event> {
    let mut events = Vec::new();
    for t in 0..turns {
        events.push(input(&format!("input-{t} do the thing")));
        events.push(turn_started());
        events.push(bash(&format!("c{t}"), &format!("cmd-{t} --run")));
        events.push(bash_exit(&format!("c{t}"), 0));
        events.push(final_text(&format!("final-{t} it is done")));
    }
    events
}

/// The byte count the first elision marker in the text states.
fn marker_cut(text: &str) -> u64 {
    let start = text.find("[... ").expect("an elision marker") + 5;
    let rest = &text[start..];
    let end = rest.find(' ').expect("the marker's number ends");
    rest[..end].parse().expect("the marker states a number")
}

#[test]
fn a_generous_budget_renders_everything_untrimmed() {
    let events = history(3);
    let carry = carry::render(&events, AGENT, 100_000, CarryFraming::Replay);
    assert!(carry.text.starts_with("=== begin inherited context ==="));
    assert!(carry.text.ends_with("=== end inherited context ==="));
    for t in 0..3 {
        assert!(
            carry
                .text
                .contains(&format!("[input]\ninput-{t} do the thing"))
        );
        assert!(
            carry
                .text
                .contains(&format!("[tool] bash: cmd-{t} --run -> exit 0"))
        );
        assert!(
            carry
                .text
                .contains(&format!("[assistant]\nfinal-{t} it is done"))
        );
    }
    assert_eq!(carry.elision, CarryElision::default());
    let bytes = u64::try_from(carry.text.len()).expect("length fits");
    assert_eq!(carry.tokens, bytes.div_ceil(3));
}

#[test]
fn tool_lines_carry_the_salient_argument_and_outcome() {
    let events = vec![
        input("fix the bug"),
        bash("c1", "cargo test"),
        bash_exit("c1", 2),
        Event::ToolStarted(ToolStarted {
            agent_id: AGENT.to_owned(),
            call_id: "c2".to_owned(),
            tool: "edit".to_owned(),
            args: json!({"file_path": "src/lib.rs", "old_string": "EDIT-BODY-OLD", "new_string": "EDIT-BODY-NEW"}),
        }),
        Event::ToolFinished(ToolFinished {
            call_id: "c2".to_owned(),
            ok: true,
            result: Some(json!({"file_path": "src/lib.rs"})),
            error: None,
        }),
        bash("c3", "echo hi"),
        Event::ToolFinished(ToolFinished {
            call_id: "c3".to_owned(),
            ok: false,
            result: None,
            error: Some("ERROR-BODY".to_owned()),
        }),
        bash("c4", "sleep 999"),
        final_text("done"),
    ];
    let carry = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    assert!(carry.text.contains("[tool] bash: cargo test -> exit 2"));
    assert!(carry.text.contains("[tool] edit: src/lib.rs -> ok"));
    assert!(carry.text.contains("[tool] bash: echo hi -> failed"));
    assert!(carry.text.contains("[tool] bash: sleep 999 -> unknown"));
    assert!(!carry.text.contains("ERROR-BODY"));
    assert!(!carry.text.contains("EDIT-BODY-OLD"));
    assert!(!carry.text.contains("EDIT-BODY-NEW"));
}

#[test]
fn tool_bodies_reasoning_and_deltas_never_render() {
    let events = vec![
        input("start"),
        Event::AgentText(AgentText {
            agent_id: AGENT.to_owned(),
            text: "DELTA-BODY".to_owned(),
            r#final: Some(false),
        }),
        Event::AgentReasoning(AgentReasoning {
            agent_id: AGENT.to_owned(),
            summary: "REASONING-BODY".to_owned(),
        }),
        bash("c1", "ls"),
        Event::ToolOutput(ToolOutput {
            call_id: "c1".to_owned(),
            chunk: "CHUNK-BODY".to_owned(),
        }),
        bash_exit("c1", 0),
        final_text("finished"),
    ];
    let carry = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    assert!(carry.text.contains("finished"));
    assert!(!carry.text.contains("DELTA-BODY"));
    assert!(!carry.text.contains("REASONING-BODY"));
    assert!(!carry.text.contains("CHUNK-BODY"));
    assert!(!carry.text.contains("TOOL-BODY"));
}

#[test]
fn an_unflagged_text_snapshot_counts_as_final() {
    let events = vec![
        input("start"),
        Event::AgentText(AgentText {
            agent_id: AGENT.to_owned(),
            text: "unflagged answer".to_owned(),
            r#final: None,
        }),
    ];
    let carry = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    assert!(carry.text.contains("[assistant]\nunflagged answer"));
}

#[test]
fn other_agents_events_are_skipped() {
    let mut events = history(2);
    events.push(Event::AgentInput(AgentInput {
        agent_id: "b2".to_owned(),
        text: "OTHER-INPUT".to_owned(),
    }));
    events.push(Event::AgentText(AgentText {
        agent_id: "b2".to_owned(),
        text: "OTHER-TEXT".to_owned(),
        r#final: Some(true),
    }));
    events.push(Event::ToolStarted(ToolStarted {
        agent_id: "b2".to_owned(),
        call_id: "bc1".to_owned(),
        tool: "bash".to_owned(),
        args: json!({"command": "OTHER-CMD"}),
    }));
    events.push(Event::ToolFinished(ToolFinished {
        call_id: "bc1".to_owned(),
        ok: true,
        result: None,
        error: None,
    }));
    let carry = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    assert!(carry.text.contains("input-1"));
    assert!(!carry.text.contains("OTHER-INPUT"));
    assert!(!carry.text.contains("OTHER-TEXT"));
    assert!(!carry.text.contains("OTHER-CMD"));
}

#[test]
fn a_slice_starting_mid_turn_renders_a_leading_headless_turn() {
    let events = vec![
        bash("c9", "make build"),
        bash_exit("c9", 0),
        final_text("caught up"),
        input("next step"),
        turn_started(),
        final_text("done"),
    ];
    let carry = carry::render(&events, AGENT, u64::MAX, CarryFraming::Bridge);
    assert!(carry.text.contains("[tool] bash: make build -> exit 0"));
    assert!(carry.text.contains("[assistant]\ncaught up"));
    assert!(carry.text.contains("[input]\nnext step"));
}

#[test]
fn an_oversized_message_trims_to_head_and_tail_around_a_marker() {
    let big = format!("HEAD{}TAIL", "x".repeat(3000));
    let events = vec![input(&big), final_text("short answer")];
    let budget = 400;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(carry.text.contains("[input]\nHEAD"));
    assert!(carry.text.contains("TAIL"));
    assert!(!carry.text.contains(&"x".repeat(100)));
    assert!(carry.text.contains("short answer"));
    assert_eq!(carry.elision.messages_trimmed, 1);
    // The marker states exactly how many bytes were cut: the body minus
    // what a 50-token cap keeps around the marker.
    let body_len = u64::try_from("[input]\n".len() + big.len()).expect("length fits");
    let kept = budget / 8 * 3 - 48;
    assert_eq!(marker_cut(&carry.text), body_len - kept);
    assert_eq!(carry.elision.trimmed_bytes, body_len - kept);
}

#[test]
fn tool_lines_drop_from_all_but_the_five_most_recent_turns() {
    let events = history(7);
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let budget = full.tokens - 1;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(!carry.text.contains("cmd-0"));
    assert!(!carry.text.contains("cmd-1"));
    for t in 2..7 {
        assert!(carry.text.contains(&format!("cmd-{t} --run")));
    }
    assert!(carry.text.contains("final-0"));
    assert!(carry.text.contains("input-0"));
    assert_eq!(carry.elision.old_tool_lines_dropped, 2);
    assert_eq!(carry.elision.turns_collapsed, 0);
    assert_eq!(carry.elision.messages_trimmed, 0);
}

#[test]
fn turns_older_than_the_tail_collapse_to_their_input_line() {
    let events = history(7);
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let after_tools = carry::render(&events, AGENT, full.tokens - 1, CarryFraming::Replay);
    let budget = after_tools.tokens - 1;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(!carry.text.contains("final-0"));
    assert!(!carry.text.contains("final-1"));
    assert!(carry.text.contains("input-0"));
    assert!(carry.text.contains("input-1"));
    for t in 2..7 {
        assert!(carry.text.contains(&format!("final-{t}")));
    }
    assert_eq!(carry.elision.turns_collapsed, 2);
    assert_eq!(carry.elision.inputs_dropped, 0);
}

#[test]
fn collapsed_inputs_drop_oldest_first_sparing_the_first() {
    let events = history(8);
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let after_tools = carry::render(&events, AGENT, full.tokens - 1, CarryFraming::Replay);
    let collapsed = carry::render(&events, AGENT, after_tools.tokens - 1, CarryFraming::Replay);
    let budget = collapsed.tokens - 1;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(carry.text.contains("input-0"));
    assert!(!carry.text.contains("input-1"));
    assert!(carry.text.contains("input-2"));
    for t in 3..8 {
        assert!(carry.text.contains(&format!("input-{t}")));
        assert!(carry.text.contains(&format!("final-{t}")));
    }
    assert_eq!(carry.elision.inputs_dropped, 1);
    assert_eq!(carry.elision.tail_tool_lines_dropped, 0);
}

#[test]
fn tail_tool_lines_drop_oldest_first_after_collapsed_inputs() {
    let events = history(6);
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let after_tools = carry::render(&events, AGENT, full.tokens - 1, CarryFraming::Replay);
    let collapsed = carry::render(&events, AGENT, after_tools.tokens - 1, CarryFraming::Replay);
    let budget = collapsed.tokens - 1;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    // The oldest turn is the only collapsed turn and holds the first
    // input, so no input is droppable; the tail's oldest tool line goes
    // instead.
    assert_eq!(carry.elision.inputs_dropped, 0);
    assert_eq!(carry.elision.tail_tool_lines_dropped, 1);
    assert!(carry.text.contains("input-0"));
    assert!(!carry.text.contains("cmd-1"));
    for t in 2..6 {
        assert!(carry.text.contains(&format!("cmd-{t} --run")));
    }
}

#[test]
fn the_terminal_tier_halves_the_cap_and_retrims_protected_messages() {
    let mut events = Vec::new();
    for t in 0..6 {
        events.push(input(&format!("input-{t}")));
        events.push(turn_started());
        events.push(final_text(&format!("final-{t}-{}", "y".repeat(600))));
    }
    let budget = 200;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(carry.elision.cap_halvings >= 1);
    assert!(!carry.elision.floor_overrun);
    // The five tail finals survive as trimmed remnants; the short inputs
    // survive whole.
    assert_eq!(carry.elision.messages_trimmed, 5);
    for t in 0..6 {
        assert!(carry.text.contains(&format!("[input]\ninput-{t}")));
    }
}

#[test]
fn a_pathological_budget_delivers_the_structural_floor() {
    let events = history(7);
    let carry = carry::render(&events, AGENT, 2, CarryFraming::Replay);
    assert!(carry.elision.floor_overrun);
    assert!(carry.tokens > 2);
    assert!(carry.text.starts_with("=== begin inherited context ==="));
    assert!(carry.text.ends_with("=== end inherited context ==="));
    // The never-drop set survives as marker remnants: the first input
    // plus the five tail turns' inputs and final texts.
    assert_eq!(carry.text.matches("bytes trimmed").count(), 11);
    assert_eq!(carry.elision.messages_trimmed, 11);
    assert!(!carry.text.contains("cmd-"));
    assert!(!carry.text.contains("input-1 do"));
}

#[test]
fn identical_events_and_budget_render_identical_bytes() {
    let events = history(6);
    let first = carry::render(&events, AGENT, 120, CarryFraming::Replay);
    let second = carry::render(&events, AGENT, 120, CarryFraming::Replay);
    assert_eq!(first, second);
    assert_eq!(first.text.as_bytes(), second.text.as_bytes());
}

#[test]
fn irrelevant_events_shuffled_into_the_log_change_nothing() {
    let base = history(6);
    let noise = [
        Event::Notify(Notify {
            agent_id: AGENT.to_owned(),
            level: "info".to_owned(),
            message: "NOISE".to_owned(),
            id: None,
        }),
        Event::AgentReasoning(AgentReasoning {
            agent_id: AGENT.to_owned(),
            summary: "NOISE".to_owned(),
        }),
        // The agent's own `turn.started` delimits turns, so only another
        // agent's is noise; its own `turn.interrupted` plays no grouping
        // role and stays noise.
        Event::TurnStarted(TurnStarted {
            agent_id: "b2".to_owned(),
            nudge: false,
        }),
        Event::TurnInterrupted(TurnInterrupted {
            agent_id: AGENT.to_owned(),
        }),
        Event::Usage(Usage {
            agent_id: AGENT.to_owned(),
            input_tokens: 1,
            output_tokens: 1,
            cost_usd: None,
        }),
    ];
    let mut interleaved = Vec::new();
    for (i, event) in base.iter().enumerate() {
        interleaved.push(noise[i % noise.len()].clone());
        interleaved.push(event.clone());
    }
    interleaved.extend(noise.iter().cloned());
    let clean = carry::render(&base, AGENT, 120, CarryFraming::Replay);
    let with_noise = carry::render(&interleaved, AGENT, 120, CarryFraming::Replay);
    assert_eq!(clean.text, with_noise.text);
    assert!(!clean.text.contains("NOISE"));
}

#[test]
fn a_multi_input_batch_drains_into_one_tail_turn_with_all_inputs_protected() {
    // Five real turns of history, then six queued sends drained by one
    // turn: the batch turn takes a single tail slot.
    let mut events = history(5);
    for i in 0..6 {
        events.push(input(&format!("queued-{i} batch line")));
    }
    events.push(turn_started());
    events.push(bash("cb", "drain --batch"));
    events.push(bash_exit("cb", 0));
    events.push(final_text("batch drained"));

    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let carry = carry::render(&events, AGENT, full.tokens - 1, CarryFraming::Replay);
    // The tail spans the batch turn plus four prior real turns; only the
    // oldest turn's tool line is pre-tail.
    assert!(carry.tokens < full.tokens);
    assert!(!carry.text.contains("cmd-0"));
    for t in 1..5 {
        assert!(carry.text.contains(&format!("cmd-{t} --run")));
    }
    assert!(carry.text.contains("drain --batch"));
    assert_eq!(carry.elision.old_tool_lines_dropped, 1);
    for i in 0..6 {
        assert!(carry.text.contains(&format!("queued-{i} batch line")));
    }

    // At the floor no input drops: the first input, the tail's four
    // history inputs, the six batch inputs, and the five tail finals
    // survive as trimmed remnants.
    let floor = carry::render(&events, AGENT, 2, CarryFraming::Replay);
    assert!(floor.elision.floor_overrun);
    assert_eq!(floor.elision.inputs_dropped, 0);
    assert_eq!(floor.text.matches("bytes trimmed").count(), 16);
    assert_eq!(floor.elision.messages_trimmed, 16);
}

#[test]
fn a_mid_turn_queued_input_tags_to_the_next_turn_and_renders_in_log_order() {
    // Seven real turns; a queued send lands mid-turn between the second
    // turn's tool call and its final text, so the third turn consumes it.
    let mut events = Vec::new();
    for t in 0..7 {
        events.push(input(&format!("input-{t} do the thing")));
        events.push(turn_started());
        events.push(bash(&format!("c{t}"), &format!("cmd-{t} --run")));
        events.push(bash_exit(&format!("c{t}"), 0));
        if t == 1 {
            events.push(input("queued mid-turn send"));
        }
        events.push(final_text(&format!("final-{t} it is done")));
    }

    // Log order holds: the queued send renders between the surrounding
    // turn's tool line and final text.
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let queued_at = full
        .text
        .find("queued mid-turn send")
        .expect("the queued send renders");
    assert!(full.text.find("cmd-1 --run").expect("the tool line") < queued_at);
    assert!(queued_at < full.text.find("final-1 it").expect("the final text"));

    // Squeezed to the input-dropping tier, the surrounding turn's own
    // input drops as a pre-tail collapsed input while the queued send,
    // tagged into the tail-opening turn, survives in log order.
    let after_tools = carry::render(&events, AGENT, full.tokens - 1, CarryFraming::Replay);
    let collapsed = carry::render(&events, AGENT, after_tools.tokens - 1, CarryFraming::Replay);
    let carry = carry::render(&events, AGENT, collapsed.tokens - 1, CarryFraming::Replay);
    assert_eq!(carry.elision.inputs_dropped, 1);
    assert!(!carry.text.contains("input-1 do"));
    let queued_at = carry
        .text
        .find("queued mid-turn send")
        .expect("the queued send survives");
    assert!(carry.text.find("input-0 do").expect("the first input") < queued_at);
    assert!(queued_at < carry.text.find("input-2 do").expect("a tail input"));
}

#[test]
fn a_nudge_turn_takes_no_queued_input_and_the_next_draining_turn_does() {
    // A send queued behind the first turn, which a nudge turn resumes;
    // five draining turns follow, so the tail opens on the first of them.
    let log = |resume: Event| {
        let mut events = vec![
            input("input-0 do the thing"),
            turn_started(),
            final_text("final-0 it is done"),
            input("queued while dying"),
            resume,
            final_text("nudged back"),
        ];
        for t in 1..=5 {
            events.push(input(&format!("input-{t} do the thing")));
            events.push(turn_started());
            events.push(final_text(&format!("final-{t} it is done")));
        }
        events
    };

    // The queued send tags into the tail's first turn, whose inputs never
    // drop, and still renders in log order.
    let events = log(nudge_started());
    let floor = carry::render(&events, AGENT, 2, CarryFraming::Replay);
    assert_eq!(floor.elision.inputs_dropped, 0);
    let full = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let queued_at = full
        .text
        .find("queued while dying")
        .expect("the queued send renders");
    assert!(queued_at < full.text.find("nudged back").expect("the nudge's text"));

    // Read as a draining turn, the same resume would have consumed it
    // pre-tail, where it drops.
    let floor = carry::render(&log(turn_started()), AGENT, 2, CarryFraming::Replay);
    assert_eq!(floor.elision.inputs_dropped, 1);
}

/// The head and tail the first trimmed block keeps, split around its
/// elision marker.
fn trimmed_head_tail(text: &str) -> (String, String) {
    let block_start = text.find("[input]").expect("the input block renders");
    let marker_start = text.find("[... ").expect("an elision marker");
    let marker_end = marker_start
        + text[marker_start..]
            .find("...]")
            .expect("the marker closes")
        + 4;
    let block_end = marker_end + text[marker_end..].find("\n\n").expect("a block boundary");
    (
        text[block_start..marker_start].to_owned(),
        text[marker_end..block_end].to_owned(),
    )
}

#[test]
fn multibyte_bodies_trim_on_char_boundaries_with_exact_markers() {
    // Two-byte chars with a one-byte suffix: at budget 400 the cap keeps
    // 102 bytes and both the keep/2 split and the tail re-entry point
    // land mid-char.
    let big = format!("{}Z", "α".repeat(1200));
    let events = vec![input(&big), final_text("short answer")];
    let body = format!("[input]\n{big}");
    let body_len = u64::try_from(body.len()).expect("length fits");

    let budget = 400;
    let carry = carry::render(&events, AGENT, budget, CarryFraming::Replay);
    assert!(carry.tokens <= budget);
    assert!(std::str::from_utf8(carry.text.as_bytes()).is_ok());
    let (head, tail) = trimmed_head_tail(&carry.text);
    assert!(body.starts_with(&head));
    assert!(body.ends_with(&tail));
    let kept = u64::try_from(head.len() + tail.len()).expect("length fits");
    assert_eq!(marker_cut(&carry.text), body_len - kept);
    assert_eq!(carry.elision.trimmed_bytes, body_len - kept);

    // At the floor the remnant is the marker alone, stating the whole
    // body as cut.
    let floor = carry::render(&events, AGENT, 2, CarryFraming::Replay);
    assert!(floor.elision.floor_overrun);
    assert!(std::str::from_utf8(floor.text.as_bytes()).is_ok());
    assert_eq!(marker_cut(&floor.text), body_len);
}

#[test]
fn bridge_and_replay_framings_wrap_the_same_transcript() {
    let events = history(2);
    let replay = carry::render(&events, AGENT, u64::MAX, CarryFraming::Replay);
    let bridge = carry::render(&events, AGENT, u64::MAX, CarryFraming::Bridge);
    assert!(replay.text.contains("inherited from another agent"));
    assert!(replay.text.contains("not your own memory"));
    assert!(bridge.text.starts_with("=== begin interim context ==="));
    assert!(bridge.text.ends_with("=== end interim context ==="));
    assert!(bridge.text.contains("Since your last turn"));
    for text in [&replay.text, &bridge.text] {
        assert!(text.contains("[input]\ninput-1 do the thing"));
        assert!(text.contains("[assistant]\nfinal-1 it is done"));
    }
}

#[test]
fn the_budget_floors_the_fraction_of_a_reported_window() {
    let budget = carry::budget(0.25, Some(258_401));
    assert_eq!(budget.budget_tokens, 64_600);
    assert_eq!(budget.window, 258_401);
    assert!(!budget.fallback);
}

#[test]
fn an_unknown_window_falls_back_to_the_fixed_constant() {
    let budget = carry::budget(0.25, None);
    assert_eq!(budget.window, carry::FALLBACK_WINDOW_TOKENS);
    assert_eq!(budget.budget_tokens, 32_000);
    assert!(budget.fallback);
}
