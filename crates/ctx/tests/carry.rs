//! The carry renderer over synthetic event logs: turn grouping, tool
//! lines, command output tails, the degradation tiers, the exhaustion
//! order, the never-drop set, the structural floor, framing, and
//! determinism.

use ctx::carry::{self, Carry, CarryElision, CarryFraming, CarryOutput, CarryRange};
use ctx::wire::{
    AgentInput, AgentReasoning, AgentText, Event, Notify, ToolFinished, ToolOutput, ToolStarted,
    TurnInterrupted, TurnStarted, Usage,
};
use serde_json::{Value, json};

const AGENT: &str = "a1";

/// The log range every render here records.
const RANGE: CarryRange = CarryRange {
    after: 0,
    through: 40,
    fork_prefix: false,
};

/// The history pointer a render over [`RANGE`] opens with when it elides.
const POINTER: &str = "Parts of this transcript were shortened to fit. Read the full record, \
    tool results included, with: ctx history --after 0 --through 40";

fn carry_render(
    events: &[Event],
    agent: &str,
    budget: u64,
    framing: CarryFraming,
    output: CarryOutput,
) -> Carry {
    carry::render(&numbered(events), agent, budget, framing, output, RANGE)
}

/// The events with log seqs from 1, in order.
fn numbered(events: &[Event]) -> Vec<(u64, Event)> {
    (1..).zip(events.iter().cloned()).collect()
}

/// Renders the agent's history under the `none` output policy.
fn render(events: &[Event], budget: u64, framing: CarryFraming) -> Carry {
    carry_render(events, AGENT, budget, framing, CarryOutput::None)
}

/// A render's text with the history pointer in place after the preamble.
fn pointed(text: &str) -> String {
    text.replacen("\n\n", &format!("\n\n{POINTER}\n\n"), 1)
}

/// The token charge of rendered text.
fn tokens(text: &str) -> u64 {
    u64::try_from(text.len())
        .expect("length fits")
        .div_ceil(carry::BYTES_PER_TOKEN)
}

/// The token charge of a whole render once the pointer joins it: the
/// size every tier past the full one is measured at.
fn with_pointer(full: &Carry) -> u64 {
    tokens(&pointed(&full.text))
}

fn input(text: &str) -> Event {
    Event::AgentInput(AgentInput {
        agent_id: AGENT.to_owned(),
        text: text.to_owned(),
        ..AgentInput::default()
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
        inputs: None,
    })
}

fn nudge_started() -> Event {
    Event::TurnStarted(TurnStarted {
        agent_id: AGENT.to_owned(),
        nudge: true,
        inputs: None,
    })
}

fn bash(call: &str, cmd: &str) -> Event {
    Event::ToolStarted(ToolStarted {
        agent_id: AGENT.to_owned(),
        call_id: call.to_owned(),
        tool: "bash".to_owned(),
        args: json!({"command": cmd}),
        display_name: None,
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
    scripted(turns, |t| format!("cmd-{t} --run"))
}

/// A tool line longer than the history pointer, so dropping one pays
/// for the pointer the tiers past the full one render.
fn wide_command(t: usize) -> String {
    format!("cmd-{t} --run {}", "x".repeat(200))
}

/// [`history`] with every command [`wide_command`].
fn wide_history(turns: usize) -> Vec<Event> {
    scripted(turns, wide_command)
}

fn scripted(turns: usize, command: impl Fn(usize) -> String) -> Vec<Event> {
    let mut events = Vec::new();
    for t in 0..turns {
        events.push(input(&format!("input-{t} do the thing")));
        events.push(turn_started());
        events.push(bash(&format!("c{t}"), &command(t)));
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
    let carry = render(&events, 100_000, CarryFraming::Replay);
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
    assert_eq!(carry.tokens, tokens(&carry.text));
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
            display_name: None,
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
    let carry = render(&events, u64::MAX, CarryFraming::Replay);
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
    let carry = render(&events, u64::MAX, CarryFraming::Replay);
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
    let carry = render(&events, u64::MAX, CarryFraming::Replay);
    assert!(carry.text.contains("[assistant]\nunflagged answer"));
}

#[test]
fn other_agents_events_are_skipped() {
    let mut events = history(2);
    events.push(Event::AgentInput(AgentInput {
        agent_id: "b2".to_owned(),
        text: "OTHER-INPUT".to_owned(),
        ..AgentInput::default()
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
        display_name: None,
    }));
    events.push(Event::ToolFinished(ToolFinished {
        call_id: "bc1".to_owned(),
        ok: true,
        result: None,
        error: None,
    }));
    let carry = render(&events, u64::MAX, CarryFraming::Replay);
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
    let carry = render(&events, u64::MAX, CarryFraming::Bridge);
    assert!(carry.text.contains("[tool] bash: make build -> exit 0"));
    assert!(carry.text.contains("[assistant]\ncaught up"));
    assert!(carry.text.contains("[input]\nnext step"));
}

#[test]
fn an_oversized_message_trims_to_head_and_tail_around_a_marker() {
    let big = format!("HEAD{}TAIL", "x".repeat(3000));
    let events = vec![input(&big), final_text("short answer")];
    let budget = 400;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let events = wide_history(7);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let budget = full.tokens - 1;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let events = wide_history(7);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let after_tools = render(&events, full.tokens - 1, CarryFraming::Replay);
    let budget = after_tools.tokens - 1;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let events = wide_history(8);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let after_tools = render(&events, full.tokens - 1, CarryFraming::Replay);
    let collapsed = render(&events, after_tools.tokens - 1, CarryFraming::Replay);
    let budget = collapsed.tokens - 1;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let events = wide_history(6);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let after_tools = render(&events, full.tokens - 1, CarryFraming::Replay);
    let collapsed = render(&events, after_tools.tokens - 1, CarryFraming::Replay);
    let budget = collapsed.tokens - 1;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let budget = 260;
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let carry = render(&events, 2, CarryFraming::Replay);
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
    let first = render(&events, 120, CarryFraming::Replay);
    let second = render(&events, 120, CarryFraming::Replay);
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
            inputs: None,
        }),
        Event::TurnInterrupted(TurnInterrupted {
            agent_id: AGENT.to_owned(),
        }),
        Event::Usage(Usage {
            agent_id: AGENT.to_owned(),
            input_tokens: 1,
            cached_input_tokens: None,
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
    let clean = render(&base, 120, CarryFraming::Replay);
    let with_noise = render(&interleaved, 120, CarryFraming::Replay);
    assert_eq!(clean.text, with_noise.text);
    assert!(!clean.text.contains("NOISE"));
}

#[test]
fn a_multi_input_batch_drains_into_one_tail_turn_with_all_inputs_protected() {
    // Five real turns of history, then six queued sends drained by one
    // turn: the batch turn takes a single tail slot.
    let mut events = wide_history(5);
    for i in 0..6 {
        events.push(input(&format!("queued-{i} batch line")));
    }
    events.push(turn_started());
    events.push(bash("cb", "drain --batch"));
    events.push(bash_exit("cb", 0));
    events.push(final_text("batch drained"));

    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let carry = render(&events, full.tokens - 1, CarryFraming::Replay);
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
    let floor = render(&events, 2, CarryFraming::Replay);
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
        events.push(bash(&format!("c{t}"), &wide_command(t)));
        events.push(bash_exit(&format!("c{t}"), 0));
        if t == 1 {
            events.push(input("queued mid-turn send"));
        }
        events.push(final_text(&format!("final-{t} it is done")));
    }

    // Log order holds: the queued send renders between the surrounding
    // turn's tool line and final text.
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let queued_at = full
        .text
        .find("queued mid-turn send")
        .expect("the queued send renders");
    assert!(full.text.find("cmd-1 --run").expect("the tool line") < queued_at);
    assert!(queued_at < full.text.find("final-1 it").expect("the final text"));

    // Squeezed to the input-dropping tier, the surrounding turn's own
    // input drops as a pre-tail collapsed input while the queued send,
    // tagged into the tail-opening turn, survives in log order.
    let after_tools = render(&events, full.tokens - 1, CarryFraming::Replay);
    let collapsed = render(&events, after_tools.tokens - 1, CarryFraming::Replay);
    let carry = render(&events, collapsed.tokens - 1, CarryFraming::Replay);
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
    let floor = render(&events, 2, CarryFraming::Replay);
    assert_eq!(floor.elision.inputs_dropped, 0);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let queued_at = full
        .text
        .find("queued while dying")
        .expect("the queued send renders");
    assert!(queued_at < full.text.find("nudged back").expect("the nudge's text"));

    // Read as a draining turn, the same resume would have consumed it
    // pre-tail, where it drops.
    let floor = render(&log(turn_started()), 2, CarryFraming::Replay);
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
    let carry = render(&events, budget, CarryFraming::Replay);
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
    let floor = render(&events, 2, CarryFraming::Replay);
    assert!(floor.elision.floor_overrun);
    assert!(std::str::from_utf8(floor.text.as_bytes()).is_ok());
    assert_eq!(marker_cut(&floor.text), body_len);
}

#[test]
fn bridge_and_replay_framings_wrap_the_same_transcript() {
    let events = history(2);
    let replay = render(&events, u64::MAX, CarryFraming::Replay);
    let bridge = render(&events, u64::MAX, CarryFraming::Bridge);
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
fn the_none_policy_preambles_are_byte_identical_to_the_fixed_text() {
    let events = history(1);
    let replay = render(&events, u64::MAX, CarryFraming::Replay);
    assert!(
        replay.text.starts_with(
            "=== begin inherited context ===\n\
             The transcript below is prior work on this task, inherited from another agent. \
             It is not your own memory. Tool outputs are omitted; the workspace already holds \
             the resulting file state, so re-read whatever you need.\n\n"
        ),
        "got {}",
        replay.text
    );
    let bridge = render(&events, u64::MAX, CarryFraming::Bridge);
    assert!(
        bridge.text.starts_with(
            "=== begin interim context ===\n\
             Since your last turn, the following happened: another agent carried this task \
             forward. The transcript below is that agent's work, not your own memory. Tool \
             outputs are omitted; the workspace already holds the resulting file state, so \
             re-read whatever you need.\n\n"
        ),
        "got {}",
        bridge.text
    );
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

fn done(call: &str, ok: bool, result: Value, error: Option<&str>) -> Event {
    Event::ToolFinished(ToolFinished {
        call_id: call.to_owned(),
        ok,
        result: Some(result),
        error: error.map(str::to_owned),
    })
}

fn chunk(call: &str, text: &str) -> Event {
    Event::ToolOutput(ToolOutput {
        call_id: call.to_owned(),
        chunk: text.to_owned(),
    })
}

/// The lines of the first output tail in a render, up to the end of its
/// message.
fn first_tail(text: &str) -> &str {
    let marker = "[output tail]\n";
    let start = text.find(marker).expect("an output tail") + marker.len();
    let rest = &text[start..];
    let end = rest
        .find("\n\n")
        .or_else(|| rest.find("\n==="))
        .expect("the message ends");
    &rest[..end]
}

#[test]
fn each_output_policy_tails_the_bash_calls_it_selects() {
    let events = vec![
        input("run the checks"),
        turn_started(),
        bash("c1", "make build"),
        done(
            "c1",
            true,
            json!({"exit_code": 0, "output": "built fine\n"}),
            None,
        ),
        bash("c2", "make test"),
        done(
            "c2",
            false,
            json!({"exit_code": 2, "output": "test a ... FAILED\nerror: 1 failed\n"}),
            None,
        ),
        final_text("tests fail"),
    ];
    let render_as = |framing, output| carry_render(&events, AGENT, u64::MAX, framing, output);
    let passing = "[tool] bash: make build -> exit 0\n[output tail]\nbuilt fine\n";
    let failing =
        "[tool] bash: make test -> exit 2\n[output tail]\ntest a ... FAILED\nerror: 1 failed\n";

    let none = render_as(CarryFraming::Replay, CarryOutput::None);
    assert!(!none.text.contains("[output tail]"), "got {}", none.text);
    assert!(!none.text.contains("FAILED"));
    assert!(none.text.contains("[tool] bash: make test -> exit 2\n"));
    assert!(
        none.text
            .contains("Tool outputs are omitted; the workspace")
    );

    let failed = render_as(CarryFraming::Replay, CarryOutput::FailedTail);
    assert!(failed.text.contains(failing), "got {}", failed.text);
    assert!(!failed.text.contains("built fine"));
    assert!(failed.text.contains(
        "Tool outputs are omitted except the last lines of failed commands; the workspace"
    ));

    let all = render_as(CarryFraming::Replay, CarryOutput::AllTail);
    assert!(all.text.contains(passing), "got {}", all.text);
    assert!(all.text.contains(failing));
    assert!(
        all.text.contains(
            "Tool outputs are omitted except the last lines of each command; the workspace"
        )
    );

    let bridge = render_as(CarryFraming::Bridge, CarryOutput::FailedTail);
    assert!(bridge.text.contains("Since your last turn"));
    assert!(
        bridge
            .text
            .contains("except the last lines of failed commands;")
    );
    assert!(bridge.text.contains(failing));

    for carry in [&none, &failed, &all, &bridge] {
        assert_eq!(carry.elision, CarryElision::default());
    }
}

#[test]
fn a_tail_keeps_the_last_ten_lines_without_carriage_returns() {
    let lines: Vec<String> = (1..=15).map(|i| format!("line-{i}")).collect();
    let output = format!("{}\r\n", lines.join("\r\n"));
    let events = vec![
        input("run"),
        bash("c1", "cargo test"),
        done(
            "c1",
            false,
            json!({"exit_code": 101, "output": output}),
            None,
        ),
    ];
    let carry = carry_render(
        &events,
        AGENT,
        u64::MAX,
        CarryFraming::Replay,
        CarryOutput::FailedTail,
    );
    let expected: Vec<String> = (6..=15).map(|i| format!("line-{i}")).collect();
    assert_eq!(first_tail(&carry.text), expected.join("\n"));
    assert!(
        carry
            .text
            .contains("[tool] bash: cargo test -> exit 101\n[output tail]\nline-6\n")
    );
}

#[test]
fn a_lone_carriage_return_has_no_tail_and_blank_lines_keep_theirs() {
    let render_output = |output: &str| {
        let events = vec![
            input("run"),
            bash("c1", "blank"),
            done("c1", false, json!({"exit_code": 1, "output": output}), None),
        ];
        carry_render(
            &events,
            AGENT,
            u64::MAX,
            CarryFraming::Replay,
            CarryOutput::FailedTail,
        )
        .text
    };
    let text = render_output("\r\n");
    assert!(!text.contains("[output tail]"), "got {text}");
    assert!(text.contains("[tool] bash: blank -> exit 1\n==="));
    let text = render_output("\n\n");
    assert!(
        text.contains("[tool] bash: blank -> exit 1\n[output tail]\n\n\n==="),
        "got {text}"
    );
}

#[test]
fn a_tail_keeps_at_most_its_last_2048_bytes_cut_on_a_char_boundary() {
    let tail_for = |output: String| {
        let events = vec![
            input("run"),
            bash("c1", "big"),
            done("c1", false, json!({"exit_code": 1, "output": output}), None),
        ];
        let carry = carry_render(
            &events,
            AGENT,
            u64::MAX,
            CarryFraming::Replay,
            CarryOutput::FailedTail,
        );
        first_tail(&carry.text).to_owned()
    };

    // One 3,001-byte line of two-byte chars and a one-byte suffix: the
    // 2,048-byte cut lands mid-char and moves forward to the next one.
    let tail = tail_for(format!("{}Z", "α".repeat(1500)));
    assert_eq!(tail.len(), 2047);
    assert_eq!(tail, format!("{}Z", "α".repeat(1023)));

    // Twelve 300-byte lines: the last ten span 3,009 bytes, so the byte
    // bound cuts inside them.
    let lines: Vec<String> = (0..12)
        .map(|i| format!("{i:02}{}", "x".repeat(298)))
        .collect();
    let tail = tail_for(lines.join("\n"));
    assert_eq!(tail.len(), 2048);
    assert!(tail.starts_with('x'), "the cut lands inside a line");
    assert!(tail.contains("06x") && !tail.contains("05x"));
    assert!(tail.ends_with(&lines[11]));
}

#[test]
fn tails_drop_oldest_first_before_any_other_tier() {
    // Each tail is longer than the history pointer, so dropping one pays
    // for the pointer.
    let tail_text = |t: usize| format!("failure {t} detail {}", "z".repeat(200));
    let log = |with_output: bool| {
        let mut events = Vec::new();
        for t in 0..3 {
            events.push(input(&format!("input-{t}")));
            events.push(turn_started());
            events.push(bash(&format!("c{t}"), &format!("check-{t}")));
            let result = if with_output {
                json!({"exit_code": 1, "output": tail_text(t)})
            } else {
                json!({"exit_code": 1})
            };
            events.push(done(&format!("c{t}"), false, result, None));
            events.push(final_text(&format!("final-{t}")));
        }
        events
    };
    let tail_bytes = |t: usize| {
        u64::try_from(format!("[output tail]\n{}", tail_text(t)).len()).expect("length fits")
    };
    let render_at = |events: &[Event], budget| {
        carry_render(
            events,
            AGENT,
            budget,
            CarryFraming::Replay,
            CarryOutput::FailedTail,
        )
    };

    let events = log(true);
    let full = render_at(&events, u64::MAX);
    for t in 0..3 {
        assert!(full.text.contains(&tail_text(t)));
    }

    // One token short: only the oldest tail goes, and no other tier runs.
    let budget = full.tokens - 1;
    let carry = render_at(&events, budget);
    assert!(carry.tokens <= budget);
    assert!(!carry.text.contains(&tail_text(0)));
    assert!(carry.text.contains(&tail_text(1)));
    assert!(carry.text.contains(&tail_text(2)));
    assert_eq!(
        carry.elision,
        CarryElision {
            output_tails_dropped: 1,
            output_tail_bytes: tail_bytes(0),
            ..CarryElision::default()
        }
    );

    // At the size of the render with no tails, every tail goes and every
    // tool line, input, and final text stays.
    let bare = render_at(&log(false), u64::MAX);
    let carry = render_at(&events, with_pointer(&bare));
    assert_eq!(carry.text, pointed(&bare.text));
    assert_eq!(
        carry.elision,
        CarryElision {
            output_tails_dropped: 3,
            output_tail_bytes: (0..3).map(tail_bytes).sum(),
            ..CarryElision::default()
        }
    );
    for t in 0..3 {
        assert!(
            carry
                .text
                .contains(&format!("[tool] bash: check-{t} -> exit 1"))
        );
        assert!(carry.text.contains(&format!("final-{t}")));
    }
}

#[test]
fn output_comes_from_result_output_then_chunks_then_error() {
    let events = vec![
        input("go"),
        bash("c1", "first"),
        chunk("c1", "from-chunk"),
        done(
            "c1",
            false,
            json!({"exit_code": 1, "output": "from-result"}),
            Some("from-error"),
        ),
        bash("c2", "second"),
        chunk("c2", "chunk-one\nchunk-"),
        chunk("c2", "two"),
        done("c2", false, json!({"exit_code": 1}), Some("from-error")),
        bash("c3", "empty"),
        chunk("c3", "IGNORED-CHUNK"),
        done(
            "c3",
            false,
            json!({"exit_code": 1, "output": ""}),
            Some("IGNORED-ERROR"),
        ),
        // Another agent's call: its chunk pairs with no call of this one.
        Event::ToolStarted(ToolStarted {
            agent_id: "b2".to_owned(),
            call_id: "c9".to_owned(),
            tool: "bash".to_owned(),
            args: json!({"command": "other"}),
            display_name: None,
        }),
        chunk("c9", "OTHER-CHUNK"),
        bash("c4", "third"),
        done(
            "c4",
            false,
            json!({"exit_code": 1}),
            Some("boom\nfatal: bad"),
        ),
    ];
    let carry = carry_render(
        &events,
        AGENT,
        u64::MAX,
        CarryFraming::Replay,
        CarryOutput::FailedTail,
    );
    let text = &carry.text;
    assert!(
        text.contains("[tool] bash: first -> exit 1\n[output tail]\nfrom-result\n\n"),
        "got {text}"
    );
    assert!(
        text.contains("[tool] bash: second -> exit 1\n[output tail]\nchunk-one\nchunk-two\n\n")
    );
    assert!(
        text.contains("[tool] bash: empty -> exit 1\n\n"),
        "an empty output has no tail"
    );
    assert!(text.contains("[tool] bash: third -> exit 1\n[output tail]\nboom\nfatal: bad\n"));
    for absent in [
        "from-chunk",
        "from-error",
        "IGNORED-CHUNK",
        "IGNORED-ERROR",
        "OTHER-CHUNK",
    ] {
        assert!(!text.contains(absent), "{absent} in {text}");
    }
}

#[test]
fn without_an_exit_code_a_false_ok_marks_the_failure() {
    let events = vec![
        input("go"),
        bash("c1", "denied-cmd"),
        done("c1", false, json!({"output": "permission denied\n"}), None),
        bash("c2", "fine-cmd"),
        done("c2", true, json!({"output": "FINE-OUT"}), None),
        bash("c3", "zero-cmd"),
        done(
            "c3",
            false,
            json!({"exit_code": 0, "output": "ZERO-OUT"}),
            None,
        ),
        bash("c4", "odd-cmd"),
        done(
            "c4",
            true,
            json!({"exit_code": 3, "output": "exit three"}),
            None,
        ),
    ];
    let carry = carry_render(
        &events,
        AGENT,
        u64::MAX,
        CarryFraming::Replay,
        CarryOutput::FailedTail,
    );
    let text = &carry.text;
    assert!(
        text.contains("[tool] bash: denied-cmd -> failed\n[output tail]\npermission denied\n"),
        "got {text}"
    );
    assert!(!text.contains("FINE-OUT"));
    assert!(
        !text.contains("ZERO-OUT"),
        "an integer exit code outranks ok"
    );
    assert!(text.contains("[tool] bash: odd-cmd -> exit 3\n[output tail]\nexit three\n"));
}

#[test]
fn all_tail_covers_unfinished_bash_calls_and_skips_other_tools() {
    let events = vec![
        input("go"),
        Event::ToolStarted(ToolStarted {
            agent_id: AGENT.to_owned(),
            call_id: "c1".to_owned(),
            tool: "read".to_owned(),
            args: json!({"file_path": "src/lib.rs"}),
            display_name: None,
        }),
        done("c1", true, json!({"output": "READ-BODY"}), None),
        bash("c2", "sleep 999"),
        chunk("c2", "still running\n"),
    ];
    let render_as = |output| carry_render(&events, AGENT, u64::MAX, CarryFraming::Replay, output);
    let all = render_as(CarryOutput::AllTail);
    assert!(!all.text.contains("READ-BODY"), "got {}", all.text);
    assert!(
        all.text
            .contains("[tool] bash: sleep 999 -> unknown\n[output tail]\nstill running\n")
    );
    let failed = render_as(CarryOutput::FailedTail);
    assert!(
        !failed.text.contains("[output tail]"),
        "an unfinished call has not failed"
    );
}

#[test]
fn a_carry_that_fits_whole_has_no_history_pointer() {
    let events = history(3);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    let exact = render(&events, full.tokens, CarryFraming::Replay);
    assert_eq!(exact.text, full.text);
    assert_eq!(exact.elision, CarryElision::default());
    assert!(!exact.text.contains("ctx history"));
}

#[test]
fn an_eliding_carry_opens_with_the_pointer_after_its_preamble() {
    let events = history(7);
    let full = render(&events, u64::MAX, CarryFraming::Replay);
    // The pointer is measured into every tier past the full one, so one
    // token short of the whole render still fits it; at the structural
    // floor it overruns with the floor.
    for (budget, overrun) in [
        (full.tokens - 1, Some(false)),
        (full.tokens / 2, None),
        (300, None),
        (120, None),
        (2, Some(true)),
    ] {
        let carry = render(&events, budget, CarryFraming::Replay);
        assert_ne!(carry.elision, CarryElision::default(), "budget {budget}");
        assert_eq!(carry.text.matches(POINTER).count(), 1, "budget {budget}");
        let (head, _) = carry.text.split_once(POINTER).expect("the pointer renders");
        assert!(
            head.ends_with("so re-read whatever you need.\n\n"),
            "the pointer follows the preamble: {head}"
        );
        assert!(
            carry.text[head.len() + POINTER.len()..].starts_with("\n\n["),
            "the transcript follows the pointer"
        );
        if let Some(overrun) = overrun {
            assert_eq!(carry.elision.floor_overrun, overrun, "budget {budget}");
        }
        if !carry.elision.floor_overrun {
            assert!(carry.tokens <= budget, "budget {budget}");
        }
        assert_eq!(carry.tokens, tokens(&carry.text), "budget {budget}");
    }
}

#[test]
fn a_fork_carry_points_at_the_prefix_then_its_own_range() {
    let events = history(7);
    let range = CarryRange {
        after: 0,
        through: 812,
        fork_prefix: true,
    };
    let carry = carry::render(
        &numbered(&events),
        AGENT,
        100,
        CarryFraming::Replay,
        CarryOutput::None,
        range,
    );
    assert!(
        carry.text.contains(
            "Parts of this transcript were shortened to fit. Read the full record, tool results \
             included, with: ctx history --prefix for the inherited part, then ctx history \
             --after 0 --through 812"
        ),
        "got {}",
        carry.text
    );
    let bridge = carry::render(
        &numbered(&events),
        AGENT,
        100,
        CarryFraming::Bridge,
        CarryOutput::None,
        CarryRange {
            after: 37,
            through: 90,
            fork_prefix: false,
        },
    );
    assert!(bridge.text.contains(
        "Read the full record, tool results included, with: ctx history --after 37 --through 90"
    ));
}

#[test]
fn a_later_start_reusing_a_call_id_never_rewrites_an_older_line() {
    let events = vec![
        input("go"),
        turn_started(),
        bash("c1", "make build"),
        // Another agent's call reuses the id while this one is open.
        Event::ToolStarted(ToolStarted {
            agent_id: "a2".to_owned(),
            call_id: "c1".to_owned(),
            tool: "bash".to_owned(),
            args: json!({"command": "other"}),
            display_name: None,
        }),
        chunk("c1", "OTHER-OUTPUT"),
        bash_exit("c1", 1),
        // This agent's own later call reuses an id it already finished.
        bash("c2", "make test"),
        bash_exit("c2", 0),
        bash("c2", "make lint"),
        bash_exit("c2", 3),
    ];
    let carry = carry_render(
        &events,
        AGENT,
        u64::MAX,
        CarryFraming::Replay,
        CarryOutput::AllTail,
    );
    let text = &carry.text;
    assert!(
        text.contains("[tool] bash: make build -> unknown"),
        "got {text}"
    );
    assert!(!text.contains("OTHER-OUTPUT"));
    assert!(text.contains("[tool] bash: make test -> exit 0"));
    assert!(text.contains("[tool] bash: make lint -> exit 3"));
}
