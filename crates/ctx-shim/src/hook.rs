//! `ctx-shim hook <state> <ack>`: the context-ladder delivery hook,
//! registered as a claude `PostToolUse` hook by the host-authored
//! settings file. The state and ack paths arrive in argv, so the hook
//! needs no environment and no agent-matching logic.
//!
//! The state file is host-written `{"step", "message"}` JSON; the ack
//! file records the last delivered step. Iff `state.step > ack.step`,
//! the hook prints the pending message as `PostToolUse`
//! `additionalContext` (which reaches the model on its next request) and
//! bumps the ack. Anything else - missing arguments, unreadable or
//! malformed files - prints nothing. The exit code is always 0: the
//! engine must never see a broken hook.

use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

use serde_json::{Value, json};

pub(crate) fn run(args: &[String]) -> ExitCode {
    // The engine writes the hook payload to stdin; drain it so the
    // writer never sees a broken pipe.
    let mut sink = Vec::new();
    let _ = std::io::stdin().read_to_end(&mut sink);
    if let [state, ack] = args
        && let Some(context) = deliver(Path::new(state), Path::new(ack))
    {
        println!("{context}");
    }
    ExitCode::SUCCESS
}

/// The pending escalation as hook output, when the state file carries a
/// step the ack has not recorded. Delivery comes first, then the ack
/// bump: a lost bump repeats the nudge, which is harmless.
fn deliver(state: &Path, ack: &Path) -> Option<String> {
    let state = read_json(state)?;
    let step = state.get("step")?.as_u64()?;
    let message = state.get("message")?.as_str()?;
    let acked = read_json(ack)?.get("step")?.as_u64()?;
    if step <= acked {
        return None;
    }
    let context = json!({
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": message,
        },
    })
    .to_string();
    let _ = fs::write(ack, format!("{{\"step\":{step}}}"));
    Some(context)
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    use std::path::PathBuf;

    fn files(dir: &Path, state: &str, ack: &str) -> (PathBuf, PathBuf) {
        let state_path = dir.join("state.json");
        let ack_path = dir.join("ack.json");
        fs::write(&state_path, state).unwrap();
        fs::write(&ack_path, ack).unwrap();
        (state_path, ack_path)
    }

    #[test]
    fn a_pending_step_is_delivered_and_acked() {
        let dir = tempfile::tempdir().unwrap();
        let (state, ack) = files(
            dir.path(),
            r#"{"step":2,"message":"wrap it up"}"#,
            r#"{"step":1}"#,
        );
        let output = deliver(&state, &ack).unwrap();
        let parsed: Value = serde_json::from_str(&output).unwrap();
        assert_eq!(parsed["hookSpecificOutput"]["hookEventName"], "PostToolUse");
        assert_eq!(
            parsed["hookSpecificOutput"]["additionalContext"],
            "wrap it up"
        );
        let acked: Value = serde_json::from_slice(&fs::read(&ack).unwrap()).unwrap();
        assert_eq!(acked["step"], 2);
    }

    #[test]
    fn an_already_acked_step_delivers_nothing() {
        let dir = tempfile::tempdir().unwrap();
        for ack_content in [r#"{"step":2}"#, r#"{"step":5}"#] {
            let (state, ack) = files(
                dir.path(),
                r#"{"step":2,"message":"wrap it up"}"#,
                ack_content,
            );
            assert_eq!(deliver(&state, &ack), None);
            assert_eq!(fs::read(&ack).unwrap(), ack_content.as_bytes());
        }
    }

    #[test]
    fn the_initial_files_deliver_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (state, ack) = files(dir.path(), r#"{"step":0,"message":""}"#, r#"{"step":0}"#);
        assert_eq!(deliver(&state, &ack), None);
    }

    #[test]
    fn malformed_or_missing_files_deliver_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let good_state = r#"{"step":1,"message":"m"}"#;
        let good_ack = r#"{"step":0}"#;
        for (state_content, ack_content) in [
            ("not json", good_ack),
            ("", good_ack),
            (r#"{"step":"one","message":"m"}"#, good_ack),
            (r#"{"message":"m"}"#, good_ack),
            (r#"{"step":1}"#, good_ack),
            (good_state, "corrupt"),
            (good_state, r#"{"step":"x"}"#),
            (good_state, "{}"),
        ] {
            let (state, ack) = files(dir.path(), state_content, ack_content);
            assert_eq!(
                deliver(&state, &ack),
                None,
                "state {state_content:?} ack {ack_content:?}"
            );
        }
        assert_eq!(
            deliver(&dir.path().join("gone"), &dir.path().join("also-gone")),
            None
        );
    }
}
