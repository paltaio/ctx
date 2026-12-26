//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod cli;
mod start;

use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::process::ExitCode;

use cli::{Command, UsageError};
use ctx_agent::update::{Report, Request};

#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

fn main() -> ExitCode {
    let args = std::env::args_os()
        .skip(1)
        .map(OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| UsageError::NotUtf8)
        .and_then(cli::parse);
    let (name, started) = match args {
        Ok(Command::Serve(args)) => ("serve", start::serve(&args)),
        Ok(Command::Stdio(args)) => ("stdio", start::stdio(&args)),
        Ok(Command::Send(args)) => return send(&args),
        Ok(Command::Update(args)) => return update(&args),
        Ok(Command::Version) => return version(),
        Ok(Command::Worker(args)) => return worker(args),
        Err(err) => {
            report(&err.to_string());
            return ExitCode::from(2);
        }
    };
    match started {
        Ok(options) => {
            ctx_agent::log::set_level(options.log_level);
            ctx_agent::supervisor::run(options)
        }
        Err(err) => {
            report(&format!("ctx-agent {name}: {err}"));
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
    detach_terminal();
    raise_oom_score_adj();
    ctx_agent::worker::run(args.state_dir, args.session)
}

/// Starts a new session so the worker and its tool processes have no
/// controlling terminal to stop on, and lead their own process group.
fn detach_terminal() {
    if let Err(e) = nix::unistd::setsid() {
        ctx_agent::log::warn(format_args!("cannot detach from terminal with setsid: {e}"));
    }
}

/// Puts the worker first in line for the OOM killer, ahead of the
/// supervisor and the host's own services. Forked children inherit the
/// value and keep it across exec, so tool processes carry it too.
fn raise_oom_score_adj() {
    let written = OpenOptions::new()
        .write(true)
        .open("/proc/self/oom_score_adj")
        .and_then(|mut file| file.write_all(b"1000"));
    if let Err(e) = written {
        ctx_agent::log::warn(format_args!("cannot set oom_score_adj to 1000: {e}"));
    }
}

fn send(args: &cli::Send) -> ExitCode {
    match ctx_agent::send::run(args.config.as_deref(), &args.session, &args.text) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            report(&format!("ctx-agent send: {err}"));
            ExitCode::from(if err.is_usage() { 2 } else { 1 })
        }
    }
}

fn update(args: &cli::Update) -> ExitCode {
    let request = Request {
        config: args.config.as_deref(),
        url: args.url.as_deref(),
        mode: args.mode,
    };
    match ctx_agent::update::run(&request, &mut report) {
        Ok(done) => {
            let written = writeln!(std::io::stdout(), "{done}");
            if let Some(warning) = done.warning() {
                report(&warning);
            }
            // Once the binary is replaced the update succeeded, whether or
            // not its line could be written.
            if written.is_ok() || matches!(done, Report::Updated { .. }) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            report(&format!("ctx-agent update: {err}"));
            ExitCode::from(if err.is_usage() { 2 } else { 1 })
        }
    }
}

fn version() -> ExitCode {
    let line = ctx_agent::version_line(ctx_agent::VERSION);
    match std::io::stdout().write_all(line.as_bytes()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

fn report(message: &str) {
    let _ = writeln!(std::io::stderr(), "{message}");
}
