//! The in-sandbox side of ctx. `ctx-shim init` is the sandbox's pid 1:
//! it reaps orphaned children and bridges loopback TCP onto the host's
//! egress proxy socket. `ctx-shim hook` is the context-ladder delivery
//! hook, pure local file IO. `ctx-shim permission` is the ask mode's
//! permission hook, which turns an engine's command ask into a harness
//! approval. Every other subcommand is the `ctx` helper
//! CLI (the shim is symlinked as `ctx` in the image), speaking the
//! harness protocol over the mounted harness socket. Run as `rm` (the
//! image's guard symlink), the shim is the experimental command guard.

#![expect(clippy::print_stdout, reason = "helper results go to stdout")]
#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

mod client;
mod guard;
mod helper;
mod hook;
mod init;
mod permission;

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut raw = std::env::args_os();
    let argv0 = raw.next().unwrap_or_default();
    if Path::new(&argv0)
        .file_name()
        .is_some_and(|name| name == "rm")
    {
        return guard::run(&argv0, &raw.collect::<Vec<_>>());
    }
    let mut args = std::env::args();
    let argv0 = args.next().unwrap_or_default();
    let rest: Vec<String> = args.collect();
    // Symlink dispatch: as `ctx` every argument is a helper subcommand;
    // as `ctx-shim`, `init`, `hook`, and `permission` are accepted too.
    let as_ctx = Path::new(&argv0)
        .file_name()
        .is_some_and(|name| name == "ctx");
    let Some((command, tail)) = rest.split_first() else {
        println!("{}", helper::USAGE);
        return ExitCode::SUCCESS;
    };
    if command == "--help" {
        println!("{}", helper::USAGE);
        return ExitCode::SUCCESS;
    }
    if !as_ctx && command == "init" {
        return init::run();
    }
    if !as_ctx && command == "hook" {
        return hook::run(tail);
    }
    if !as_ctx && command == "permission" {
        return permission::run();
    }
    if command == "client" {
        return client::run(tail);
    }
    helper::run(command, tail)
}
