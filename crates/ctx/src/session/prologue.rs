//! The per-agent prologue: harness instructions appended to each
//! engine's system-prompt surface, teaching agents the helper CLI, the
//! workspace, spawn rules, registered callback tools, and the result
//! contract.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::Value;

use crate::wire::ToolSpec;

/// What one turn's prologue is built from.
pub(super) struct PrologueInput<'a> {
    /// The engines the session may spawn onto.
    pub engines: Vec<&'a str>,
    /// Spawns left before `max_total_spawns` is exhausted.
    pub spawns_left: u32,
    /// Live-agent slots left before `max_live_agents` is exhausted.
    pub live_slots_left: u32,
    /// Tree depth available below this agent.
    pub depth_left: u32,
    /// Registered callback tools, by name.
    pub tools: &'a BTreeMap<String, ToolSpec>,
    /// The session result schema; carried only for the root agent.
    pub result_schema: Option<&'a Value>,
    /// The embedder's `system_prompt_extra`, appended verbatim.
    pub extra: Option<&'a str>,
}

/// The helper command reference: one usage line per operation.
const COMMANDS: &str = "\
- `ctx ask <question> [--option TEXT]... [--multi] [--allow-other] [--block S]`: ask the human operator; the answer prints to stdout. A detach notice means the answer arrives later as a message; poll it with `ctx wait <id>`.
- `ctx notify [--level info|warn|error] <message>`: send the operator a status update.
- `ctx spawn --engine ENGINE --prompt TEXT [--model MODEL] [--effort EFFORT]`: start a child agent; prints its agent id, and its completion summary arrives as a message.
- `ctx send <agent> <text>`: queue a message for another agent's next turn.
- `ctx agents`: list this session's agents, one JSON object per line.
- `ctx stop <agent>`: stop one of your descendant agents.
- `ctx fetch <url> [--method M] [--header NAME:VALUE]... [--data @FILE|TEXT]`: HTTP request through the host; allowlisted domains only.
- `ctx result [--file PATH]`: submit the session's final result; reads stdin without --file. Root agent only.
- `ctx tool <name> --json '<args>'`: invoke a registered tool.
- `ctx wait <id> [--timeout S]`: poll a detached ask or tool call.";

/// Assembles the prologue text for one agent's turn.
pub(super) fn build(input: &PrologueInput<'_>) -> String {
    let mut text = String::from(
        "ctx harness instructions.\n\n\
         The shared session workspace is /workspace; do all file work there.\n\n\
         The `ctx` CLI handles everything outside your native tools; run it with your shell tool:\n",
    );
    text.push_str(COMMANDS);
    let _ = write!(
        text,
        "\n\nSpawning: engines available: {}. Remaining caps: {} spawns, {} live agent slots, \
         depth {} below you. When children work in parallel, partition the files between them: \
         give each child its own set of paths, and never let two agents edit the same file.",
        input.engines.join(", "),
        input.spawns_left,
        input.live_slots_left,
        input.depth_left,
    );
    if !input.tools.is_empty() {
        text.push_str("\n\nRegistered tools, invoked as `ctx tool <name> --json '<args>'`:");
        for tool in input.tools.values() {
            let schema = serde_json::to_string(&tool.json_schema).unwrap_or_default();
            let _ = write!(
                text,
                "\n- {}: {} (args schema: {schema})",
                tool.name, tool.description
            );
        }
    }
    if let Some(schema) = input.result_schema {
        let schema = serde_json::to_string(schema).unwrap_or_default();
        let _ = write!(
            text,
            "\n\nResult contract: when the task is done, submit your final answer as JSON \
             through `ctx result` - pipe it to stdin (for example `echo '<json>' | ctx result`) \
             or pass `--file <path>`. The payload must validate against this schema:\n{schema}\n\
             A rejected submit prints the validation errors on stderr; fix the payload and \
             submit again. Wait for your child agents to finish before submitting."
        );
    }
    if let Some(extra) = input.extra {
        text.push_str("\n\n");
        text.push_str(extra);
    }
    text
}
