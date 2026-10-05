//! `ctx-shim permission`: the claude `PermissionRequest` hook under
//! `dangerous_commands = "ask"`, registered with matcher `Bash` by the
//! host-authored settings file. The engine writes the ask as JSON on
//! stdin; the hook sends the command to the harness as one `native_tool`
//! request, authenticated with the agent token the hook inherits from
//! the engine's environment, and blocks until the operator's answer or
//! the approval window decides it.
//!
//! It always prints one decision and exits 0. Allow carries nothing but
//! the behavior. Every failure - unreadable or malformed input, a missing
//! token, a socket error, a harness error, a dropped connection - prints
//! a deny whose message names it, so the call never runs on a fault.

use std::io::Read;
use std::process::ExitCode;

use serde_json::{Value, json};

use crate::helper::{AGENT_TOKEN_ENV, Outcome, classify, harness_target, invoke};

/// Marks every deny message as coming from ctx.
const PREFIX: &str = "[ctx] ";

/// What the hook tells the engine.
enum Decision {
    Allow,
    Deny(String),
}

pub(crate) fn run() -> ExitCode {
    println!("{}", render(&decide()));
    ExitCode::SUCCESS
}

fn decide() -> Decision {
    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut input) {
        return unavailable(&format!("cannot read the hook input: {e}"));
    }
    let args = match native_tool_args(&input) {
        Ok(args) => args,
        Err(cause) => return unavailable(&cause),
    };
    let Some((token, socket)) = harness_target() else {
        return unavailable(&format!("{AGENT_TOKEN_ENV} is not set"));
    };
    let response = match invoke(&socket, &token, "native_tool", &args) {
        Ok(response) => response,
        Err(cause) => return unavailable(&cause),
    };
    match classify(response) {
        Outcome::Data(data) => {
            let data = data.unwrap_or_default();
            match data["allow"].as_bool() {
                Some(true) => Decision::Allow,
                Some(false) => Decision::Deny(format!(
                    "{PREFIX}{}",
                    data["message"]
                        .as_str()
                        .unwrap_or("the operator denied this command")
                )),
                None => unavailable("the response carries no decision"),
            }
        }
        Outcome::Error(cause) => unavailable(&cause),
        Outcome::Detached(_) | Outcome::Expired(_) => unavailable("unexpected response"),
    }
}

fn unavailable(cause: &str) -> Decision {
    Decision::Deny(format!(
        "{PREFIX}approval unavailable: {cause}; the command was not run"
    ))
}

/// Reads the engine's `PermissionRequest` input, a `Bash` ask, into the
/// `native_tool` args: its command, working directory, and optional
/// description.
fn native_tool_args(input: &str) -> Result<Value, String> {
    let value: Value =
        serde_json::from_str(input).map_err(|e| format!("unparseable hook input: {e}"))?;
    let tool = value.get("tool_name").and_then(Value::as_str);
    if tool != Some("Bash") {
        return Err(format!("unsupported tool {}", tool.unwrap_or("(none)")));
    }
    let input = value.get("tool_input");
    let command = input
        .and_then(|i| i.get("command"))
        .and_then(Value::as_str)
        .ok_or("the hook input names no command")?;
    let cwd = value
        .get("cwd")
        .and_then(Value::as_str)
        .ok_or("the hook input names no working directory")?;
    let mut args = json!({"tool": "bash", "command": command, "cwd": cwd});
    if let Some(description) = input
        .and_then(|i| i.get("description"))
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty())
    {
        args["description"] = json!(description);
    }
    Ok(args)
}

/// The decision as claude's `PermissionRequest` hook output.
fn render(decision: &Decision) -> String {
    let decision = match decision {
        Decision::Allow => json!({"behavior": "allow"}),
        Decision::Deny(message) => json!({"behavior": "deny", "message": message}),
    };
    json!({
        "hookSpecificOutput": {
            "hookEventName": "PermissionRequest",
            "decision": decision,
        },
    })
    .to_string()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    #[test]
    fn an_absent_description_stays_absent() {
        let args =
            native_tool_args(r#"{"tool_name":"Bash","cwd":"/w","tool_input":{"command":"ls"}}"#)
                .unwrap();
        assert_eq!(args, json!({"tool": "bash", "command": "ls", "cwd": "/w"}));
    }

    #[test]
    fn malformed_input_is_refused() {
        for (input, cause) in [
            ("not json", "unparseable hook input"),
            (
                r#"{"tool_name":"Write","cwd":"/w","tool_input":{}}"#,
                "unsupported tool Write",
            ),
            (
                r#"{"tool_name":"Bash","cwd":"/w","tool_input":{}}"#,
                "the hook input names no command",
            ),
            (
                r#"{"tool_name":"Bash","tool_input":{"command":"ls"}}"#,
                "the hook input names no working directory",
            ),
        ] {
            let err = native_tool_args(input).unwrap_err();
            assert!(err.starts_with(cause), "{input}: {err}");
        }
    }
}
