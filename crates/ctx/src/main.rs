#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]
#![expect(clippy::print_stdout, reason = "CLI results go to stdout")]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use ctx::engine::claude::ClaudeEngine;
use ctx::image::{BuildRequest, DEFAULT_TAG, ImageBuilder};
use ctx::sandbox::{DockerDriver, SandboxRegistry};
use ctx::server::Server;
use ctx::session::{IdleReaper, ManagerConfig, ReaperConfig, SessionManager, SessionSandboxRunner};
use ctx::store::{FsStore, Store};

const USAGE: &str = "usage: ctx serve --socket PATH [--state-dir PATH] [--reattach-all]
       ctx stdio [--state-dir PATH]
       ctx image build [--tag TAG] [--shim PATH] [--context DIR]
       ctx image status [--tag TAG]";

const DEFAULT_SHIM: &str = "target/x86_64-unknown-linux-musl/release/ctx-shim";
const DEFAULT_CONTEXT: &str = "image";

enum Cmd {
    Serve {
        socket: PathBuf,
        state_dir: PathBuf,
        reattach_all: bool,
    },
    Stdio {
        state_dir: PathBuf,
    },
    ImageBuild(BuildRequest),
    ImageStatus {
        tag: String,
    },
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
    match command.as_str() {
        "serve" | "stdio" => parse_daemon(command, rest),
        "image" => parse_image(rest),
        other => Err(format!("unknown command {other:?}")),
    }
}

/// Fills each named slot from `--flag value` or `--flag=value` arguments,
/// rejecting unknown flags and duplicates.
fn collect_flags(args: &[String], slots: &mut [(&str, &mut Option<String>)]) -> Result<(), String> {
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_owned())),
            None => (arg.as_str(), None),
        };
        let Some(slot) = slots
            .iter_mut()
            .find_map(|(name, slot)| (*name == flag).then_some(slot))
        else {
            return Err(format!("unknown argument {arg:?}"));
        };
        let value = match inline {
            Some(value) => value,
            None => rest.next().ok_or(format!("{flag} needs a value"))?.clone(),
        };
        if slot.replace(value).is_some() {
            return Err(format!("{flag} given twice"));
        }
    }
    Ok(())
}

fn parse_daemon(command: &str, rest: &[String]) -> Result<Cmd, String> {
    let mut socket = None;
    let mut state_dir = None;
    let mut rest: Vec<String> = rest.to_vec();
    let before = rest.len();
    rest.retain(|arg| arg != "--reattach-all");
    let reattach_all = rest.len() < before;
    collect_flags(
        &rest,
        &mut [("--socket", &mut socket), ("--state-dir", &mut state_dir)],
    )?;
    let state_dir = match state_dir {
        Some(dir) => PathBuf::from(dir),
        None => default_state_dir()?,
    };
    if command == "serve" {
        Ok(Cmd::Serve {
            socket: PathBuf::from(socket.ok_or("serve needs --socket")?),
            state_dir,
            reattach_all,
        })
    } else {
        if socket.is_some() {
            return Err("stdio takes no --socket".to_owned());
        }
        if reattach_all {
            return Err("stdio takes no --reattach-all".to_owned());
        }
        Ok(Cmd::Stdio { state_dir })
    }
}

fn parse_image(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("image needs a subcommand")?;
    let mut tag = None;
    match sub.as_str() {
        "build" => {
            let mut shim = None;
            let mut context = None;
            collect_flags(
                rest,
                &mut [
                    ("--tag", &mut tag),
                    ("--shim", &mut shim),
                    ("--context", &mut context),
                ],
            )?;
            Ok(Cmd::ImageBuild(BuildRequest {
                tag: tag.unwrap_or_else(|| DEFAULT_TAG.to_owned()),
                context_dir: PathBuf::from(context.unwrap_or_else(|| DEFAULT_CONTEXT.to_owned())),
                shim: PathBuf::from(shim.unwrap_or_else(|| DEFAULT_SHIM.to_owned())),
            }))
        }
        "status" => {
            collect_flags(rest, &mut [("--tag", &mut tag)])?;
            Ok(Cmd::ImageStatus {
                tag: tag.unwrap_or_else(|| DEFAULT_TAG.to_owned()),
            })
        }
        other => Err(format!("unknown image subcommand {other:?}")),
    }
}

fn default_state_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".local/state/ctx"))
        .ok_or_else(|| "HOME is not set; pass --state-dir".to_owned())
}

#[tokio::main]
async fn run(cmd: Cmd) -> Result<(), Box<dyn std::error::Error>> {
    match cmd {
        Cmd::Serve {
            socket,
            state_dir,
            reattach_all,
        } => {
            let store: Arc<dyn Store> = Arc::new(FsStore::open(&state_dir)?);
            let server = Server::new(Arc::clone(&store));
            // Recovery runs before the socket accepts callers, so a
            // caller's first session.list already reports orphans.
            let reaper = match DockerDriver::connect() {
                Ok(driver) => {
                    let registry = Arc::new(SandboxRegistry::new(Arc::new(driver)));
                    let manager = Arc::new(SessionManager::new(
                        Arc::clone(&store),
                        server.hub(),
                        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
                        ManagerConfig::default(),
                    ));
                    manager.register_engine(Arc::new(ClaudeEngine::new()));
                    let orphans = manager.reconcile_orphans(&registry).await?;
                    for sid in &orphans {
                        eprintln!("ctx: session {sid} orphaned");
                    }
                    if reattach_all {
                        for sid in &orphans {
                            registry.quiesce(sid).await?;
                            manager.adopt_session(sid).await?;
                            eprintln!("ctx: session {sid} adopted");
                        }
                    }
                    Some(IdleReaper::spawn(
                        manager,
                        registry,
                        ReaperConfig::default(),
                    ))
                }
                Err(e) if !reattach_all => {
                    eprintln!("ctx: sandbox reconcile skipped: {e}");
                    None
                }
                Err(e) => return Err(e.into()),
            };
            server.serve_unix(&socket).await?;
            if let Some(reaper) = reaper {
                reaper.stop().await;
            }
        }
        Cmd::Stdio { state_dir } => {
            let store = FsStore::open(&state_dir)?;
            Server::new(Arc::new(store)).serve_stdio().await?;
        }
        Cmd::ImageBuild(request) => {
            let builder = ImageBuilder::connect()?;
            builder.build(&request, |line| eprintln!("{line}")).await?;
            println!("built {}", request.tag);
        }
        Cmd::ImageStatus { tag } => {
            let status = ImageBuilder::connect()?.status(&tag).await?;
            if status.present {
                println!("image: {tag}");
                if let Some(id) = status.id {
                    println!("id: {id}");
                }
                println!(
                    "claude: {}",
                    status.claude_version.as_deref().unwrap_or("unknown")
                );
            } else {
                println!("image: {tag} (not built)");
            }
        }
    }
    Ok(())
}
