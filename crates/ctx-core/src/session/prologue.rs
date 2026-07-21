//! The per-agent prologue: harness instructions appended to each
//! engine's system-prompt surface, teaching agents the helper CLI, the
//! workspace, spawn rules, registered callback tools, and the result
//! contract.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::Value;

use ctx_wire::wire::{AgentDefinition, ToolSpec};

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
    /// The session's agent definitions, create-time-fixed.
    pub definitions: Option<&'a BTreeMap<String, AgentDefinition>>,
    /// Registered callback tools, by name.
    pub tools: &'a BTreeMap<String, ToolSpec>,
    /// The session result schema; carried only for the root agent.
    pub result_schema: Option<&'a Value>,
    /// The embedder's `system_prompt_extra`, appended verbatim.
    pub extra: Option<&'a str>,
    /// The kit's prologue text, appended after the session prologue.
    pub kit_prologue: Option<&'a str>,
    /// Whether the daemon mounts a helpers directory at `/ctx/bin`.
    pub helpers_mounted: bool,
    /// Whether the session's kit mounts its memory directory at
    /// `/ctx/memory`.
    pub kit_memory: bool,
    /// Whether a bridge-capable client is attached as this prologue is
    /// authored.
    pub bridge: bool,
}

/// The helper command reference: one usage entry per operation.
const COMMANDS: &str = "\
- `ctx ask <question> [--option TEXT]... [--multi] [--allow-other] [--block S]`: ask the human operator one question; pass one `--option` flag per choice, or none for a freeform answer; the answer prints to stdout. A detach notice means the answer arrives later as a message; poll it with `ctx wait <id>`.
- `ctx form [--file PATH] [--block S]`: ask the operator several questions at once; reads a JSON document from stdin without `--file`. Each question carries `id` and `prompt` plus either `\"freeform\": true` or `options` (`[{\"label\": ..., \"detail\"?: ...}]`, optionally with `multi`, `allow_other`, `notes`); the document may also carry `block_s` and `ttl_s`. Quote the heredoc so the shell leaves the JSON alone:
ctx form <<'EOF'
{\"questions\": [{\"id\": \"scope\", \"prompt\": \"Which machines?\", \"options\": [{\"label\": \"all\"}, {\"label\": \"linux-only\"}]},
               {\"id\": \"reason\", \"prompt\": \"Ticket ref?\", \"freeform\": true}]}
EOF
Answers print to stdout as JSON keyed by question id (a single question's simple answer prints raw); detach and polling work as with `ctx ask`.
- `ctx notify [--level info|warn|error] [--id ID] <message>`: send the operator a status update; reuse the same opaque `--id` across updates so renderers can coalesce them into one line.
- `ctx spawn --prompt TEXT [--agent NAME] [--engine ENGINE] [--model MODEL] [--effort EFFORT]`: start a child agent; prints its agent id, and when the child finishes its summary or failure arrives as a message. `--agent` applies a session agent definition as defaults; `--engine` is required when neither it nor a definition names one.
- `ctx send <agent> <text>`: queue a message for another agent's next turn.
- `ctx agents`: list this session's agents, one JSON object per line.
- `ctx stop <agent>`: stop one of your descendant agents.
- `ctx fetch <url> [--method M] [--header NAME:VALUE]... [--data TEXT] [--out PATH]`: HTTP request through the host, subject to the session's egress policy; a refused domain names the policy in its error. `--out PATH` writes the response body to a file and prints a one-line summary instead of the full response.
- `ctx result [--file PATH]`: submit the session's final result; reads stdin without --file. Root agent only.
- `ctx tool <name> --json '<args>'`: invoke a registered tool.
- `ctx wait <id>... [--any | --all] [--timeout S]`: join your child agents, or poll detached asks and tool calls; ids may mix kinds. `--all` (the default) delivers every result together, `--any` the first one.
The argument slots `spawn --prompt`, `send <text>`, `tool --json`, and `fetch --data` expand a leading `@`: `@PATH` reads the file, `@-` reads stdin.";

/// What a session-static prologue is built from: the session's
/// configured caps and shared inputs, never any agent's remaining
/// counters, so the text can live in session-owned files every agent of
/// the session reads.
pub(super) struct StaticPrologueInput<'a> {
    /// The engines the session may spawn onto.
    pub engines: Vec<&'a str>,
    /// The session's configured `max_total_spawns`.
    pub max_spawns: u32,
    /// The session's configured `max_live_agents`.
    pub max_live_agents: u32,
    /// The session's configured `max_depth`.
    pub max_depth: u32,
    /// The session's agent definitions, create-time-fixed.
    pub definitions: Option<&'a BTreeMap<String, AgentDefinition>>,
    /// Registered callback tools, by name.
    pub tools: &'a BTreeMap<String, ToolSpec>,
    /// The session result schema.
    pub result_schema: Option<&'a Value>,
    /// The embedder's `system_prompt_extra`, appended verbatim.
    pub extra: Option<&'a str>,
    /// The kit's prologue text, appended after the session prologue.
    pub kit_prologue: Option<&'a str>,
    /// Whether the daemon mounts a helpers directory at `/ctx/bin`.
    pub helpers_mounted: bool,
    /// Whether the session's kit mounts its memory directory at
    /// `/ctx/memory`.
    pub kit_memory: bool,
    /// Whether a bridge-capable client is attached as this prologue is
    /// authored.
    pub bridge: bool,
}

/// Assembles the prologue text for one agent's turn.
pub(super) fn build(input: &PrologueInput<'_>) -> String {
    let mut text = header(input.helpers_mounted, input.kit_memory);
    let _ = write!(
        text,
        "\n\nSpawning: engines available: {}. Remaining caps: {} spawns, {} live agent slots, \
         depth {} below you. {PARTITION}",
        input.engines.join(", "),
        input.spawns_left,
        input.live_slots_left,
        input.depth_left,
    );
    push_definitions(&mut text, input.definitions);
    push_tools(&mut text, input.tools);
    push_bridge(&mut text, input.bridge);
    if let Some(schema) = input.result_schema {
        push_result_contract(&mut text, schema);
    }
    push_extra(&mut text, input.extra);
    push_extra(&mut text, input.kit_prologue);
    text
}

/// Assembles the session-static prologue: the [`build`] text with the
/// configured caps in place of per-agent remaining counters, and the
/// result contract scoped to the root agent, since every agent of the
/// session reads the same text.
pub(super) fn build_static(input: &StaticPrologueInput<'_>) -> String {
    let mut text = header(input.helpers_mounted, input.kit_memory);
    let _ = write!(
        text,
        "\n\nSpawning: engines available: {}. Session caps: {} total spawns, {} live agent \
         slots, max depth {}. {PARTITION}",
        input.engines.join(", "),
        input.max_spawns,
        input.max_live_agents,
        input.max_depth,
    );
    push_definitions(&mut text, input.definitions);
    push_tools(&mut text, input.tools);
    push_bridge(&mut text, input.bridge);
    if let Some(schema) = input.result_schema {
        push_result_contract(&mut text, schema);
        text.push_str(" Only the root agent's `ctx result` is accepted.");
    }
    push_extra(&mut text, input.extra);
    push_extra(&mut text, input.kit_prologue);
    text
}

/// The parallel-work rule closing both spawning sections.
const PARTITION: &str = "When children work in parallel, partition the files between them: \
     give each child its own set of paths, and never let two agents edit the same file.";

fn header(helpers_mounted: bool, kit_memory: bool) -> String {
    let mut text = String::from(
        "ctx harness instructions.\n\n\
         The shared session workspace is /workspace; do all file work there.\n\n",
    );
    if helpers_mounted {
        text.push_str("Embedder-provided helper CLIs are mounted at /ctx/bin.\n\n");
    }
    if kit_memory {
        text.push_str(
            "A memory directory is mounted read-write at /ctx/memory; \
             files there outlive this session and are shared with other sessions.\n\n",
        );
    }
    text.push_str(
        "The `ctx` CLI handles everything outside your native tools; run it with your shell tool:\n",
    );
    text.push_str(COMMANDS);
    text
}

/// Lists the session's agent definitions: each name with a one-line
/// engine/model summary. The list is create-time-fixed, so the
/// session-static prologue carries it unchanged.
fn push_definitions(text: &mut String, definitions: Option<&BTreeMap<String, AgentDefinition>>) {
    let Some(definitions) = definitions.filter(|d| !d.is_empty()) else {
        return;
    };
    text.push_str("\n\nAgent definitions, applied with `ctx spawn --agent <name>`:");
    for (name, def) in definitions {
        let engine = def.engine.as_deref().unwrap_or("engine from flags");
        match &def.model {
            Some(model) => {
                let _ = write!(text, "\n- {name}: {engine}, model {model}");
            }
            None => {
                let _ = write!(text, "\n- {name}: {engine}");
            }
        }
    }
}

/// The client-bridge section, present only when a bridge-capable
/// client was attached as the prologue was authored.
const BRIDGE: &str = "\n\nClient bridge: a client machine is attached and `ctx client` reaches it. \
     Run it with your shell tool:\n\
- `ctx client exec [--timeout s] [--cwd PATH] -- <argv...>`: run a command on the client machine; \
     its stdout, stderr, and exit code pass through.\n\
- `ctx client read <path>`: print a client file to stdout.\n\
- `ctx client write <path>`: write stdin to a client file.\n\
Every call is approved on the client side; a denied call fails with the client's reason. \
     Bridge failures are fail-fast: the helper exits 125 with a one-line `bridge ...` message \
     on stderr, and a call with no capable client attached fails immediately; nothing hangs \
     or retries. The client can attach and detach at any time, so this section may appear or \
     disappear between turns; the helper's fail-fast error is the live truth either way.";

fn push_bridge(text: &mut String, bridge: bool) {
    if bridge {
        text.push_str(BRIDGE);
    }
}

fn push_tools(text: &mut String, tools: &BTreeMap<String, ToolSpec>) {
    if tools.is_empty() {
        return;
    }
    text.push_str("\n\nRegistered tools, invoked as `ctx tool <name> --json '<args>'`:");
    for tool in tools.values() {
        let schema = serde_json::to_string(&tool.json_schema).unwrap_or_default();
        let _ = write!(
            text,
            "\n- {}: {} (args schema: {schema})",
            tool.name, tool.description
        );
    }
}

fn push_result_contract(text: &mut String, schema: &Value) {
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

fn push_extra(text: &mut String, extra: Option<&str>) {
    if let Some(extra) = extra {
        text.push_str("\n\n");
        text.push_str(extra);
    }
}
