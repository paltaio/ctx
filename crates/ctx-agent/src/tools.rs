//! The tools a session's agent runs: the built-in file tools and shell,
//! the client's callback tools, the checks their arguments pass, and loop
//! detection.

mod args;
mod edit;
mod file;
pub mod group;
mod loops;
mod read;
mod shell;
mod spec;
mod write;

pub(crate) use args::{AgentCall, Call, FileCall, ShellArgs, SpawnArgs, prepare};
pub(crate) use file::Ledger;
pub(crate) use loops::{Detection, LOOP_NOTE, Window, call_key};
pub(crate) use shell::{Backlog, Capture, LiveTail, Spill, Status, result_text, spawn_reader};
pub(crate) use spec::offered;

use std::path::Path;

/// What a tool call returns to the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) ok: bool,
    pub(crate) text: String,
}

impl Outcome {
    pub(crate) fn ok(text: impl Into<String>) -> Self {
        Self {
            ok: true,
            text: text.into(),
        }
    }

    pub(crate) fn error(text: impl Into<String>) -> Self {
        Self {
            ok: false,
            text: text.into(),
        }
    }
}

/// Runs a read, write or edit call against the working directory `cwd`.
pub(crate) fn run_file_call(call: &FileCall, cwd: &Path, ledger: &mut Ledger) -> Outcome {
    let result = match call {
        FileCall::Read(args) => read::run(args, cwd, ledger),
        FileCall::Write(args) => write::run(args, cwd, ledger),
        FileCall::Edit(args) => edit::run(args, cwd, ledger),
    };
    result.map_or_else(Outcome::error, Outcome::ok)
}
