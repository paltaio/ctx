//! The built-in tools as requests offer them: name, description and the
//! JSON schema of their arguments.

use serde_json::Value;

use crate::protocol::CallbackTool;
use crate::provider::ToolDef;

const READ_SCHEMA: &str = r#"{"type":"object","properties":{
  "path":{"type":"string","description":"File path, absolute or relative to the working directory."},
  "offset":{"type":"integer","minimum":1,"description":"First line to return, 1-based. Default 1."},
  "limit":{"type":"integer","minimum":1,"maximum":2000,"description":"Maximum number of lines. Default 2000."}},
 "required":["path"],"additionalProperties":false}"#;

const READ: &str = "Read a text file. Returns numbered lines. Long files are returned in windows; follow the PARTIAL notice to read more.";

const WRITE_SCHEMA: &str = r#"{"type":"object","properties":{
  "path":{"type":"string","description":"File path, absolute or relative to the working directory."},
  "content":{"type":"string","description":"The full new content of the file."}},
 "required":["path","content"],"additionalProperties":false}"#;

const WRITE: &str = "Create a file or replace a whole file. Replacing an existing file requires reading it first. Prefer edit for changes to existing files.";

const EDIT_SCHEMA: &str = r#"{"type":"object","properties":{
  "path":{"type":"string","description":"File path, absolute or relative to the working directory."},
  "old_string":{"type":"string","description":"Exact text to replace, including whitespace and indentation."},
  "new_string":{"type":"string","description":"Replacement text."},
  "replace_all":{"type":"boolean","description":"Replace every occurrence. Default false."}},
 "required":["path","old_string","new_string"],"additionalProperties":false}"#;

const EDIT: &str = "Replace old_string with new_string in a file. old_string must match exactly and be unique unless replace_all is true; include enough surrounding lines to make it unique. Read the file first.";

const SHELL_SCHEMA: &str = r#"{"type":"object","properties":{
  "command":{"type":"string","description":"Command line run with /bin/sh -c in the working directory."},
  "timeout_s":{"type":"integer","minimum":1,"maximum":3600,"description":"Seconds before the command is killed. Default 120."}},
 "required":["command"],"additionalProperties":false}"#;

const SHELL: &str = "Run a shell command with /bin/sh -c in the session working directory. Each call is a new process: cd and exported variables do not carry over. The command is killed at its timeout (default 120 s, max 3600 s). To wait for something, make one long blocking call instead of polling. A command that must outlive the turn goes in the background with output redirected to a file (cmd > /tmp/cmd.log 2>&1 &). Large output is cut to its head and tail; the full output is saved to a file named in the result.";

const SPAWN_SCHEMA: &str = r#"{"type":"object","properties":{
  "prompt":{"type":"string","description":"Complete task for the subagent. It does not see this conversation."},
  "provider":{"type":"string","description":"Provider profile name. Default: this session's provider."},
  "model":{"type":"string","description":"Model id. Default: the provider's default model, or this session's model when provider is omitted."},
  "effort":{"type":"string","enum":["none","minimal","low","medium","high","xhigh","max"]},
  "cwd":{"type":"string","description":"Working directory. Default: this session's."},
  "title":{"type":"string","description":"Short label shown to users."},
  "system_append":{"type":"string","description":"Extra instructions appended to the subagent's system prompt."}},
 "required":["prompt"],"additionalProperties":false}"#;

const SPAWN: &str = "Start a subagent session that works on a task in parallel, on any configured provider and model. Returns its id at once. Its final answer arrives later as a new message; do not poll.";

const STATUS_SCHEMA: &str = r#"{"type":"object","properties":{
  "id":{"type":"string","description":"A subagent id. Omit to list all subagents of this session."}},
 "additionalProperties":false}"#;

const STATUS: &str =
    "List this session's subagents with their state, or show one subagent with its last answer.";

const SEND_SCHEMA: &str = r#"{"type":"object","properties":{
  "id":{"type":"string"},
  "message":{"type":"string","description":"Message to send; it starts or queues a turn for the subagent."}},
 "required":["id","message"],"additionalProperties":false}"#;

const SEND: &str =
    "Send a message to one of this session's subagents. Its reply arrives later as a new message.";

const CANCEL_SCHEMA: &str = r#"{"type":"object","properties":{"id":{"type":"string"}},
 "required":["id"],"additionalProperties":false}"#;

const CANCEL: &str = "End a subagent and every subagent it started.";

fn defs(tools: &[(&str, &str, &str)]) -> Vec<ToolDef> {
    tools
        .iter()
        .map(|&(name, description, schema)| ToolDef {
            name: name.to_owned(),
            description: description.to_owned(),
            schema: serde_json::from_slice(schema.as_bytes()).expect("tool schemas are valid JSON"),
        })
        .collect()
}

/// The built-in tools in the order requests send them.
pub(crate) fn built_in() -> Vec<ToolDef> {
    defs(&[
        ("read", READ, READ_SCHEMA),
        ("write", WRITE, WRITE_SCHEMA),
        ("edit", EDIT, EDIT_SCHEMA),
        ("shell", SHELL, SHELL_SCHEMA),
    ])
}

/// The subagent tools in the order requests send them.
pub(crate) fn subagent() -> Vec<ToolDef> {
    defs(&[
        ("agent_spawn", SPAWN, SPAWN_SCHEMA),
        ("agent_status", STATUS, STATUS_SCHEMA),
        ("agent_send", SEND, SEND_SCHEMA),
        ("agent_cancel", CANCEL, CANCEL_SCHEMA),
    ])
}

/// The tools a session's requests offer: the built-ins, the subagent
/// tools when `subagents` holds, then its callback tools in the order
/// they were declared.
pub(crate) fn offered(subagents: bool, callbacks: &[CallbackTool]) -> Vec<ToolDef> {
    let mut tools = built_in();
    if subagents {
        tools.extend(subagent());
    }
    tools.extend(callbacks.iter().map(|tool| ToolDef {
        name: tool.name.clone(),
        description: tool.description.clone(),
        schema: Value::Object(tool.input_schema.clone()),
    }));
    tools
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_built_ins_go_out_in_order_with_their_schemas() {
        let tools = built_in();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["read", "write", "edit", "shell"]);
        assert_eq!(tools[0].schema["required"], json!(["path"]));
        assert_eq!(tools[0].schema["properties"]["limit"]["maximum"], 2000);
        assert_eq!(
            tools[2].schema["required"],
            json!(["path", "old_string", "new_string"])
        );
        assert_eq!(tools[3].schema["properties"]["timeout_s"]["maximum"], 3600);
        for tool in &tools {
            assert_eq!(tool.schema["additionalProperties"], false, "{}", tool.name);
        }
        assert!(tools[3].description.contains("max 3600 s"));
        assert!(tools[3].description.contains("blocking call"));
        assert!(tools[3].description.contains("outlive the turn"));
        assert!(
            tools[3]
                .description
                .ends_with("saved to a file named in the result.")
        );
    }

    #[test]
    fn callback_tools_follow_the_built_ins_in_declaration_order() {
        let tool = |name: &str| CallbackTool {
            name: name.into(),
            description: format!("{name} tool"),
            input_schema: json!({"type": "object", "properties": {"q": {"type": "string"}}})
                .as_object()
                .cloned()
                .unwrap_or_default(),
            timeout_s: 300,
        };
        let tools = offered(false, &[tool("zeta"), tool("alpha")]);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["read", "write", "edit", "shell", "zeta", "alpha"]);
        assert_eq!(tools[4].description, "zeta tool");
        assert_eq!(tools[4].schema["properties"]["q"]["type"], "string");
    }

    #[test]
    fn subagent_tools_sit_between_the_built_ins_and_the_callback_tools() {
        let pick = CallbackTool {
            name: "pick".into(),
            description: "Pick a file.".into(),
            input_schema: serde_json::Map::new(),
            timeout_s: 300,
        };
        let tools = offered(true, &[pick]);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "read",
                "write",
                "edit",
                "shell",
                "agent_spawn",
                "agent_status",
                "agent_send",
                "agent_cancel",
                "pick"
            ]
        );
        assert_eq!(tools[4].schema["required"], json!(["prompt"]));
        assert_eq!(
            tools[4].schema["properties"]["effort"]["enum"],
            json!(["none", "minimal", "low", "medium", "high", "xhigh", "max"])
        );
        assert!(tools[5].schema.get("required").is_none());
        assert_eq!(tools[6].schema["required"], json!(["id", "message"]));
        assert_eq!(tools[7].schema["required"], json!(["id"]));
        for tool in &tools[4..8] {
            assert_eq!(tool.schema["additionalProperties"], false, "{}", tool.name);
        }
    }
}
