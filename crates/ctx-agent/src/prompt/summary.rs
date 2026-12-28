//! The last user message of a summary request.

const OPENING: &str = "This session is being compacted to free context. Write a summary that will replace the conversation above";
const TAIL: &str = ", except the most recent messages, which are kept after your summary";
const CONTINUE: &str =
    ". You or another model will continue from it with no other record of what came before.";

const SHORTER: &str = ". The previous summary was cut off. Write a shorter summary.";
const DROPPED: &str = "The oldest part of the session was too long to include here; it began before the first message shown.";

const SECTIONS: &str = "\
Write plain text in these sections:
1. Task: what was asked, with every explicit instruction, constraint and preference. Quote the user where the wording matters.
2. Done: what has been done and what is true now: files created or changed (paths), commands that matter, services started, checks run and their results.
3. Findings: facts about the system or code that the remaining work depends on, including errors met and how they were resolved.
4. Remaining: what is left, in order, and any open decision.
5. Subagents: id, task and status of each subagent started, if any.

Be specific: paths, names, versions, numbers and exact error messages. Leave out finished work that does not matter for what remains. Do not call tools. Reply with the summary only.";

/// Replaces the summarized items when no part of them fits in a request.
pub(crate) const TOO_LARGE: &str =
    "The earlier part of this session was too large to summarize and was removed from context.";

/// The prompt that asks for the summary. `dropped`: the oldest summarized
/// items were left out of the request. `instructions` come from the
/// client's `session.compact`.
pub(crate) fn summary_prompt(
    dropped: bool,
    has_tail: bool,
    shorter: bool,
    instructions: Option<&str>,
) -> String {
    let mut prompt = OPENING.to_owned();
    if has_tail {
        prompt.push_str(TAIL);
    }
    // The retry must fit in the same space as the first request.
    prompt.push_str(if shorter { SHORTER } else { CONTINUE });
    if dropped {
        prompt.push('\n');
        prompt.push_str(DROPPED);
    }
    prompt.push_str("\n\n");
    prompt.push_str(SECTIONS);
    if let Some(instructions) = instructions {
        prompt.push_str("\n\nAdditional instructions for this summary: ");
        prompt.push_str(instructions);
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_summary_of_the_entire_exchange_promises_no_tail() {
        for dropped in [false, true] {
            let prompt = summary_prompt(dropped, false, false, None);
            assert!(prompt.contains("conversation above. You"));
            assert!(!prompt.contains(TAIL));
            assert!(summary_prompt(dropped, true, false, None).contains(TAIL));
        }
    }

    #[test]
    fn the_dropped_line_and_the_instructions_appear_only_when_given() {
        let plain = summary_prompt(false, true, false, None);
        assert!(plain.starts_with("This session is being compacted"));
        assert!(plain.contains("before.\n\nWrite plain text in these sections:\n1. Task"));
        assert!(!plain.contains("too long to include"));
        assert!(plain.ends_with("Reply with the summary only."));
        let full = summary_prompt(true, true, false, Some("Keep the error messages."));
        assert!(full.contains(
            "before.\nThe oldest part of the session was too long to include here; it began \
             before the first message shown.\n\nWrite plain text"
        ));
        assert!(full.ends_with(
            "Reply with the summary only.\n\nAdditional instructions for this summary: Keep the \
             error messages."
        ));
    }
}
