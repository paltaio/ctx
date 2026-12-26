//! The system prompt a session sends with every request, the session
//! context item, and the prompt of a summary request.

mod context;
mod summary;

pub(crate) use context::context_item;
pub(crate) use summary::{TOO_LARGE, summary_prompt};

use crate::store::{StoredSystem, StoredSystemMode};

/// The built-in system prompt, before the optional subagents bullet.
const BUILT_IN_HEAD: &str = "\
You are ctx-agent, an agent working on a Linux machine through tools. People may follow this session live or read it later.

Work
- Do the task with your tools instead of describing what you would do. Inspect before you change things, and check the result after: run the build, the test or the command, or read the file back.
- Keep going until the task is done or you are blocked. If you are blocked, say exactly what is missing.
- To ask a person a question, finish what does not depend on it and end your turn with the question.
- Relative paths resolve against the working directory given in the environment block. You can read and write anywhere the process user can; be careful outside the working directory, and do not overwrite or delete anything you did not create unless the task asks for it.
- The machine may be small. Tools such as bash, git, python, curl or timeout may be missing; check with \"command -v\" before relying on one.

Tools
- Several tool calls in one reply run in order.
- Read a file again before editing it if it changed. When an edit fails, read the lines again instead of guessing.
- Every shell call starts in the working directory, so chain what depends on cd or a variable (cd sub && make).
- Search with grep and find through shell.
";

/// Included in the built-in prompt only when the subagent tools are offered.
const SUBAGENTS_LINE: &str = "\
- Use agent_spawn for independent subtasks or another model, and agent_status, agent_send and agent_cancel to manage subagents. A subagent does not see this conversation, so give it a complete task. Its answer arrives after your turn ends as a message starting with \"[subagent\"; do not poll for it.
";

/// The rest of the built-in system prompt.
const BUILT_IN_TAIL: &str = "\
- Other tools come from the application you are working for. Follow their descriptions.

Answers
- Be brief and concrete. When you finish, start with the outcome: what changed, where, and how you checked it. Say what you could not check.
- Never invent command output, file contents or results. If you did not run something, say so.";

fn built_in(subagents: bool) -> String {
    if subagents {
        format!("{BUILT_IN_HEAD}{SUBAGENTS_LINE}{BUILT_IN_TAIL}")
    } else {
        format!("{BUILT_IN_HEAD}{BUILT_IN_TAIL}")
    }
}

/// The prompt of a session: the built-in text, the client's text alone, or
/// the built-in text, a blank line and the client's text. `subagents`:
/// whether the session offers the subagent tools.
pub(crate) fn system(system: &StoredSystem, subagents: bool) -> String {
    let text = system.text.as_deref().unwrap_or_default();
    match system.mode {
        StoredSystemMode::Default => built_in(subagents),
        StoredSystemMode::Replace => text.to_owned(),
        StoredSystemMode::Append => format!("{}\n\n{text}", built_in(subagents)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_replace_or_append_the_built_in_prompt() {
        let stored = |mode, text: Option<&str>| StoredSystem {
            mode,
            text: text.map(str::to_owned),
        };
        let without = system(&stored(StoredSystemMode::Default, None), false);
        assert!(!without.contains("agent_spawn") && !without.contains("subagent"));
        assert!(!without.contains("read returns numbered lines"));
        assert!(!without.contains("head, tail or grep"));
        assert!(without.contains("Several tool calls in one reply run in order."));
        assert!(without.contains("end your turn with the question."));
        let with = system(&stored(StoredSystemMode::Default, None), true);
        assert!(with.contains("agent_spawn") && with.contains("after your turn ends"));
        assert_eq!(
            system(&stored(StoredSystemMode::Replace, Some("only this")), true),
            "only this"
        );
        let appended = system(&stored(StoredSystemMode::Append, Some("and this")), false);
        assert!(appended.starts_with("You are ctx-agent, an agent"));
        assert!(!appended.contains("agent_spawn"));
        assert!(appended.ends_with("say so.\n\nand this"));
    }
}
