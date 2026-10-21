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
  "timeout_s":{"type":"integer","minimum":1,"maximum":600,"description":"Seconds before the command is killed. Default 120."}},
 "required":["command"],"additionalProperties":false}"#;

const SHELL: &str = "Run a shell command with /bin/sh -c in the session working directory. Each call is a new process: cd and exported variables do not carry over. The command is killed at its timeout (default 120 s, max 600 s). For long-running processes, start them in the background with output redirected to a file (cmd > /tmp/cmd.log 2>&1 &) and check the file later. Large output is cut to its head and tail; the full output is saved to a file named in the result.";

/// The built-in tools in the order requests send them.
pub(crate) fn built_in() -> Vec<ToolDef> {
    [
        ("read", READ, READ_SCHEMA),
        ("write", WRITE, WRITE_SCHEMA),
        ("edit", EDIT, EDIT_SCHEMA),
        ("shell", SHELL, SHELL_SCHEMA),
    ]
    .into_iter()
    .map(|(name, description, schema)| ToolDef {
        name: name.to_owned(),
        description: description.to_owned(),
        schema: serde_json::from_str::<Value>(schema).expect("built-in schemas are valid JSON"),
    })
    .collect()
}

/// The tools a session's requests offer: the built-ins, then its callback
/// tools in the order they were declared.
pub(crate) fn offered(callbacks: &[CallbackTool]) -> Vec<ToolDef> {
    let mut tools = built_in();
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
        assert_eq!(tools[3].schema["properties"]["timeout_s"]["maximum"], 600);
        for tool in &tools {
            assert_eq!(tool.schema["additionalProperties"], false, "{}", tool.name);
        }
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
        let tools = offered(&[tool("zeta"), tool("alpha")]);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["read", "write", "edit", "shell", "zeta", "alpha"]);
        assert_eq!(tools[4].description, "zeta tool");
        assert_eq!(tools[4].schema["properties"]["q"]["type"], "string");
    }
}
