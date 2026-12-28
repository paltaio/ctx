//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod cli;
mod start;

use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{IsTerminal, Write};
use std::process::ExitCode;

use cli::{Command, UsageError};
use ctx_agent::config::{ConfigFile, Reader};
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
        Ok(Command::Help) => return help(),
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
    match ctx_agent::send::run(
        args.config.as_deref(),
        args.listen,
        &args.session,
        &args.text,
    ) {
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

fn help() -> ExitCode {
    let config = ConfigFile::locate(None, Reader::Supervisor).map_or_else(
        |_| "~/.config/ctx-agent/config.toml".to_owned(),
        |file| file.path().display().to_string(),
    );
    let text = help_text(&config);
    match std::io::stdout().write_all(text.as_bytes()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

fn help_text(config_path: &str) -> String {
    format!(
        "\
Usage: ctx-agent <subcommand> [flags]

Subcommands:
  serve    Run the WebSocket/connect-out supervisor
             [--config PATH] [--state-dir DIR] [--listen ADDR]
             [--listen-external] [--no-listen] [--connect URL] [--log-level LEVEL]
  stdio    Run the JSONL supervisor on stdin and stdout
             [--config PATH] [--state-dir DIR] [--log-level LEVEL]
  send     Give one message to a session of the running serve
             [--config PATH] [--listen ADDR] [--] <session> <text | ->
  update   Check or install a binary update
             [--config PATH] [--url URL] [--check | --force]
  version  Print the version and target
  help     Print this message

Config file: {config_path} (override with --config; mode 0600)

Sample config:
  default_provider = \"anthropic\"

  [providers.anthropic]
  dialect = \"anthropic\"
  base_url = \"https://api.anthropic.com\"
  api_key_env = \"ANTHROPIC_API_KEY\"
  default_model = \"claude-sonnet-5-5\"
"
    )
}

fn report(message: &str) {
    let _ = writeln!(std::io::stderr(), "{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_lists_subcommands_config_path_and_valid_sample() {
        let text = help_text("/etc/ctx-agent/config.toml");
        for word in ["serve", "stdio", "send", "update", "version", "help"] {
            assert!(text.contains(word), "missing {word}: {text}");
        }
        assert!(text.contains("/etc/ctx-agent/config.toml"), "{text}");
        let sample = text
            .split_once("Sample config:\n")
            .expect("sample section")
            .1
            .lines()
            .map(|line| line.strip_prefix("  ").unwrap_or(line))
            .collect::<Vec<_>>()
            .join("\n");
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        std::fs::write(&path, sample).expect("write");
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .expect("chmod");
        let config = ConfigFile::locate(Some(&path), Reader::Supervisor)
            .expect("locate")
            .load()
            .expect("sample config must parse and validate");
        assert_eq!(config.live.default_provider.as_deref(), Some("anthropic"));
    }
}
