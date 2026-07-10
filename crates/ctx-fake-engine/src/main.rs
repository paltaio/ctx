//! A scriptable stand-in for an engine CLI: plays a script to stdout line
//! by line and exits with the scripted code.
//!
//! The script comes from a path argument, or inline from the
//! `CTX_FAKE_SCRIPT` environment variable when no path is given. A
//! `#sleep <ms>` line pauses playback, a `#exit <code>` line sets the
//! process exit code, a `#stdin` line reads one line from stdin and
//! echoes it to stdout, a `#stderr <text>` line writes the text to
//! stderr, and a `#hang` line closes stdout and parks the process
//! without ever exiting; every other line is written to stdout
//! verbatim.
//! A `--resume <id>` argument is accepted and ignored, so resume
//! invocations play their script the same way first turns do.

#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

use std::io::{self, BufRead, Write};
use std::process::ExitCode;
use std::time::Duration;
use std::{env, fs, thread};

/// The environment variable an inline script is read from.
const SCRIPT_ENV: &str = "CTX_FAKE_SCRIPT";

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("ctx-fake-engine: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut path = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--resume" => {
                args.next().ok_or("--resume needs a session id")?;
            }
            _ if path.is_none() => path = Some(arg),
            _ => return Err(format!("unexpected argument {arg:?}")),
        }
    }
    let script = match path {
        Some(path) => {
            fs::read_to_string(&path).map_err(|e| format!("cannot read script {path:?}: {e}"))?
        }
        None => env::var(SCRIPT_ENV)
            .map_err(|_| format!("no script: pass a path or set {SCRIPT_ENV}"))?,
    };

    let mut exit = ExitCode::SUCCESS;
    let mut stdout = io::stdout().lock();
    for line in script.lines() {
        if let Some(ms) = line.strip_prefix("#sleep ") {
            let ms: u64 = ms
                .trim()
                .parse()
                .map_err(|_| format!("bad sleep directive {line:?}"))?;
            thread::sleep(Duration::from_millis(ms));
        } else if let Some(text) = line.strip_prefix("#stderr ") {
            eprintln!("{text}");
        } else if line == "#stdin" {
            let mut echo = String::new();
            io::stdin()
                .lock()
                .read_line(&mut echo)
                .map_err(|e| format!("stdin: {e}"))?;
            write!(stdout, "{echo}").map_err(|e| format!("stdout: {e}"))?;
            stdout.flush().map_err(|e| format!("stdout: {e}"))?;
        } else if line == "#hang" {
            use std::os::unix::process::CommandExt;

            // Replacing the process with a silent sleep closes this
            // stdout while the pid lives on.
            let err = std::process::Command::new("sleep")
                .arg("1000000")
                .stdout(std::process::Stdio::null())
                .exec();
            return Err(format!("hang: {err}"));
        } else if let Some(code) = line.strip_prefix("#exit ") {
            let code: u8 = code
                .trim()
                .parse()
                .map_err(|_| format!("bad exit directive {line:?}"))?;
            exit = ExitCode::from(code);
        } else {
            // One write and flush per line, so a reader sees the stream
            // arrive line by line.
            writeln!(stdout, "{line}").map_err(|e| format!("stdout: {e}"))?;
            stdout.flush().map_err(|e| format!("stdout: {e}"))?;
        }
    }
    Ok(exit)
}
