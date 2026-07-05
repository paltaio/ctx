//! The in-sandbox side of ctx. `ctx-shim init` is the sandbox's pid 1:
//! it reaps orphaned children and bridges loopback TCP onto the host's
//! egress proxy socket. Every other subcommand is the `ctx` helper CLI
//! (the shim is symlinked as `ctx` in the image), speaking the harness
//! protocol over the mounted harness socket.

#![expect(clippy::print_stdout, reason = "helper results go to stdout")]
#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

mod helper;
mod init;

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args();
    let argv0 = args.next().unwrap_or_default();
    let rest: Vec<String> = args.collect();
    // Symlink dispatch: as `ctx` every argument is a helper subcommand;
    // as `ctx-shim`, `init` is accepted too.
    let as_ctx = Path::new(&argv0)
        .file_name()
        .is_some_and(|name| name == "ctx");
    let Some((command, tail)) = rest.split_first() else {
        eprintln!("ctx: missing command");
        eprintln!("{}", helper::USAGE);
        return ExitCode::from(2);
    };
    if !as_ctx && command == "init" {
        return init::run();
    }
    helper::run(command, tail)
}
