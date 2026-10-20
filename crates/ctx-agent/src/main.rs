//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod cli;

use std::ffi::OsString;
use std::io::Write;
use std::process::ExitCode;

use cli::{Command, UsageError};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const TARGET: &str = env!("CTX_AGENT_TARGET");

fn main() -> ExitCode {
    let args = std::env::args_os()
        .skip(1)
        .map(OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| UsageError::NotUtf8)
        .and_then(cli::parse);
    match args {
        Ok(Command::Version) => version(),
        Ok(command) => {
            report(&format!("ctx-agent {}: not implemented", command.name()));
            ExitCode::FAILURE
        }
        Err(err) => {
            report(&err.to_string());
            ExitCode::from(2)
        }
    }
}

fn version() -> ExitCode {
    match writeln!(std::io::stdout(), "ctx-agent {VERSION} {TARGET}") {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

fn report(message: &str) {
    let _ = writeln!(std::io::stderr(), "{message}");
}
