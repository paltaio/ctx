#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use ctx::server::Server;
use ctx::store::FsStore;

const USAGE: &str = "usage: ctx serve --socket PATH [--state-dir PATH]
       ctx stdio [--state-dir PATH]";

enum Mode {
    Serve { socket: PathBuf },
    Stdio,
}

struct Cmd {
    mode: Mode,
    state_dir: PathBuf,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse(&args) {
        Ok(cmd) => cmd,
        Err(message) => {
            eprintln!("ctx: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(cmd) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprint!("ctx: {e}");
            let mut source = e.source();
            while let Some(cause) = source {
                eprint!(": {cause}");
                source = cause.source();
            }
            eprintln!();
            ExitCode::FAILURE
        }
    }
}

fn parse(args: &[String]) -> Result<Cmd, String> {
    let (command, rest) = args.split_first().ok_or("missing command")?;
    let mut socket: Option<PathBuf> = None;
    let mut state_dir: Option<PathBuf> = None;
    let mut rest = rest.iter();
    while let Some(arg) = rest.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_owned())),
            None => (arg.as_str(), None),
        };
        let slot = match flag {
            "--socket" => &mut socket,
            "--state-dir" => &mut state_dir,
            _ => return Err(format!("unknown argument {arg:?}")),
        };
        let value = match inline {
            Some(value) => value,
            None => rest.next().ok_or(format!("{flag} needs a value"))?.clone(),
        };
        if slot.replace(PathBuf::from(value)).is_some() {
            return Err(format!("{flag} given twice"));
        }
    }
    let mode = match command.as_str() {
        "serve" => Mode::Serve {
            socket: socket.ok_or("serve needs --socket")?,
        },
        "stdio" => {
            if socket.is_some() {
                return Err("stdio takes no --socket".to_owned());
            }
            Mode::Stdio
        }
        other => return Err(format!("unknown command {other:?}")),
    };
    let state_dir = match state_dir {
        Some(dir) => dir,
        None => default_state_dir()?,
    };
    Ok(Cmd { mode, state_dir })
}

fn default_state_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".local/state/ctx"))
        .ok_or_else(|| "HOME is not set; pass --state-dir".to_owned())
}

#[tokio::main]
async fn run(cmd: Cmd) -> Result<(), Box<dyn std::error::Error>> {
    let store = FsStore::open(&cmd.state_dir)?;
    let server = Server::new(Arc::new(store));
    match cmd.mode {
        Mode::Serve { socket } => server.serve_unix(&socket).await?,
        Mode::Stdio => server.serve_stdio().await?,
    }
    Ok(())
}
