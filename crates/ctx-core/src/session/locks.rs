//! Path handling for the advisory lock observer: which normalized tool
//! events count as file writes, and the lexical canonical form written
//! paths are keyed by.

use serde_json::Value;

use ctx_wire::wire::Event;

/// Where workspace-relative written paths anchor: the sandbox workspace
/// mount.
const WORKSPACE: &str = "/workspace";

/// The canonical path a normalized tool event writes, when the event is
/// a genuine file write. Only the `edit` and `write` tools count; bash
/// side effects are not observed.
pub(super) fn written_path(event: &Event) -> Option<String> {
    let Event::ToolStarted(tool) = event else {
        return None;
    };
    if tool.tool != "edit" && tool.tool != "write" {
        return None;
    }
    tool.args
        .get("file_path")
        .and_then(Value::as_str)
        .map(canonical)
}

/// Normalizes a path lexically: workspace-relative paths anchor at
/// `/workspace`, empty and `.` segments drop, and `..` pops. No
/// filesystem resolution happens - the host cannot resolve container
/// paths - so two lexical spellings of the same path map to one key.
pub(super) fn canonical(path: &str) -> String {
    let mut segments: Vec<&str> = if path.starts_with('/') {
        Vec::new()
    } else {
        WORKSPACE.trim_start_matches('/').split('/').collect()
    };
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            segment => segments.push(segment),
        }
    }
    format!("/{}", segments.join("/"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{canonical, written_path};
    use ctx_wire::wire::{Event, ToolStarted};

    fn tool_event(tool: &str, args: serde_json::Value) -> Event {
        Event::ToolStarted(ToolStarted {
            agent_id: "a1".to_owned(),
            call_id: "c1".to_owned(),
            tool: tool.to_owned(),
            args,
            display_name: None,
        })
    }

    #[test]
    fn spellings_of_one_path_share_a_canonical_form() {
        for spelling in [
            "/workspace/src/a.rs",
            "src/a.rs",
            "./src/a.rs",
            "src//./a.rs",
            "/workspace/src/../src/a.rs",
            "notes/../src/a.rs",
        ] {
            assert_eq!(canonical(spelling), "/workspace/src/a.rs", "{spelling}");
        }
    }

    #[test]
    fn absolute_paths_outside_the_workspace_keep_their_root() {
        assert_eq!(canonical("/tmp/x"), "/tmp/x");
        assert_eq!(canonical("/workspace/../etc/passwd"), "/etc/passwd");
        assert_eq!(canonical("../shared.txt"), "/shared.txt");
    }

    #[test]
    fn only_edit_and_write_tools_count_as_writes() {
        let args = json!({"file_path": "a.txt"});
        assert_eq!(
            written_path(&tool_event("write", args.clone())).as_deref(),
            Some("/workspace/a.txt")
        );
        assert_eq!(
            written_path(&tool_event("edit", args.clone())).as_deref(),
            Some("/workspace/a.txt")
        );
        for tool in ["read", "glob", "grep", "bash", "todo_write"] {
            assert_eq!(written_path(&tool_event(tool, args.clone())), None);
        }
        assert_eq!(
            written_path(&tool_event("write", json!({"command": "rm a.txt"}))),
            None,
            "a write event without a file_path is not observable"
        );
    }
}
