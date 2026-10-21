//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod cli;
mod start;

use std::ffi::OsString;
use std::io::{IsTerminal, Write};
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
    let command = match args {
        Ok(Command::Version) => return version(),
        Ok(Command::Worker(args)) => return worker(args),
        Ok(command) => command,
        Err(err) => {
            report(&err.to_string());
            return ExitCode::from(2);
        }
    };
    let started = match &command {
        Command::Serve(args) => start::serve(args),
        Command::Stdio(args) => start::stdio(args),
        _ => {
            report(&format!("ctx-agent {}: not implemented", command.name()));
            return ExitCode::FAILURE;
        }
    };
    match started {
        Ok(options) => {
            ctx_agent::log::set_level(options.log_level);
            ctx_agent::supervisor::run(options)
        }
        Err(err) => {
            report(&format!("ctx-agent {}: {err}", command.name()));
            ExitCode::from(2)
        }
    }
}

fn worker(args: cli::Worker) -> ExitCode {
    ctx_agent::log::set_level(args.log_level);
    if std::io::stdin().is_terminal() {
        report("ctx-agent worker: stdin is a terminal; a supervisor starts workers");
        return ExitCode::from(2);
    }
    ctx_agent::worker::run(args.state_dir, args.session)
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
