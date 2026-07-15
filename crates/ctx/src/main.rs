#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]
#![expect(clippy::print_stdout, reason = "CLI results go to stdout")]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::image::cache::{BinaryCache, fetch_targets, resolved_pins};
use ctx::image::{
    BuildRequest, DEFAULT_CONTEXT, DEFAULT_SHIM, DEFAULT_TAG, EXPECTED_VERSION, ImageBuilder,
};
use ctx::server::Server;
use ctx::session::{IdleReaper, ReaperConfig};
use ctx::wire::{
    EngineStatus, EngineStatusOk, Frame, FrameCodec, Hello, PROTO_VERSION, ReqFrame, Request,
    ResFrame, error_chain,
};
use futures_util::{SinkExt, StreamExt};
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

mod loop_cmd;

#[cfg(test)]
#[path = "../tests/common/driver.rs"]
#[expect(dead_code, reason = "the loop tests use only part of the scaffold")]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod common_driver;
#[cfg(test)]
#[path = "../tests/common/fake.rs"]
#[expect(dead_code, reason = "the loop tests use only part of the scaffold")]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod common_fake;
#[cfg(test)]
#[path = "../tests/common/helper.rs"]
#[expect(dead_code, reason = "the loop tests use only part of the scaffold")]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod common_helper;
#[cfg(test)]
#[path = "../tests/common/workspace.rs"]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod common_workspace;

const USAGE: &str =
    "usage: ctx serve --socket PATH [--state-dir PATH] [--config PATH] [--reattach-all]
       ctx stdio [--state-dir PATH] [--config PATH]
       ctx loop --workspace PATH [--ledger RUNBOOK.md] [--prompt-file F] [--engine E]
                [--model M] [--orchestrator-model M] [--profile P] [--until TEXT]
                [--max-iterations N] [--max-budget-usd X] [--state-dir D] [--config F] [-v]
       ctx image build [--tag TAG] [--shim PATH] [--context DIR]
       ctx image fetch [--engine ENGINE] [--version VERSION] [--state-dir PATH] [--config PATH]
       ctx image status [--tag TAG] [--state-dir PATH] [--config PATH]
       ctx engine status --socket PATH --engine ENGINE [--profile NAME]";

const CONFIG_FILE: &str = "config.toml";

enum Cmd {
    Serve {
        socket: PathBuf,
        state_dir: Option<PathBuf>,
        config: Option<PathBuf>,
        reattach_all: bool,
    },
    Stdio {
        state_dir: Option<PathBuf>,
        config: Option<PathBuf>,
    },
    ImageBuild(BuildRequest),
    ImageFetch {
        engine: Option<String>,
        version: Option<String>,
        state_dir: Option<PathBuf>,
        config: Option<PathBuf>,
    },
    ImageStatus {
        tag: String,
        state_dir: Option<PathBuf>,
        config: Option<PathBuf>,
    },
    EngineStatus {
        socket: PathBuf,
        engine: String,
        profile: Option<String>,
    },
    Loop(loop_cmd::LoopArgs),
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,ctx=info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse(&args) {
        Ok(cmd) => cmd,
        Err(message) => {
            eprintln!("ctx: {message}");
            eprintln!("{USAGE}");
            // Bad loop flags are a loop driver error, exiting 1.
            let code = if args.first().is_some_and(|a| a == "loop") {
                1
            } else {
                2
            };
            return ExitCode::from(code);
        }
    };
    match run(cmd) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("ctx: {}", error_chain(e.as_ref()));
            ExitCode::FAILURE
        }
    }
}

fn parse(args: &[String]) -> Result<Cmd, String> {
    let (command, rest) = args.split_first().ok_or("missing command")?;
    match command.as_str() {
        "serve" | "stdio" => parse_daemon(command, rest),
        "loop" => Ok(Cmd::Loop(loop_cmd::parse(rest)?)),
        "image" => parse_image(rest),
        "engine" => parse_engine(rest),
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
    let mut config = None;
    let mut rest: Vec<String> = rest.to_vec();
    let before = rest.len();
    rest.retain(|arg| arg != "--reattach-all");
    let reattach_all = rest.len() < before;
    collect_flags(
        &rest,
        &mut [
            ("--socket", &mut socket),
            ("--state-dir", &mut state_dir),
            ("--config", &mut config),
        ],
    )?;
    let state_dir = state_dir.map(PathBuf::from);
    let config = config.map(PathBuf::from);
    if command == "serve" {
        Ok(Cmd::Serve {
            socket: PathBuf::from(socket.ok_or("serve needs --socket")?),
            state_dir,
            config,
            reattach_all,
        })
    } else {
        if socket.is_some() {
            return Err("stdio takes no --socket".to_owned());
        }
        if reattach_all {
            return Err("stdio takes no --reattach-all".to_owned());
        }
        Ok(Cmd::Stdio { state_dir, config })
    }
}

fn parse_image(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("image needs a subcommand")?;
    let mut tag = None;
    let mut state_dir = None;
    let mut config = None;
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
        "fetch" => {
            let mut engine = None;
            let mut version = None;
            collect_flags(
                rest,
                &mut [
                    ("--engine", &mut engine),
                    ("--version", &mut version),
                    ("--state-dir", &mut state_dir),
                    ("--config", &mut config),
                ],
            )?;
            if version.is_some() && engine.is_none() {
                return Err("--version requires --engine".to_owned());
            }
            Ok(Cmd::ImageFetch {
                engine,
                version,
                state_dir: state_dir.map(PathBuf::from),
                config: config.map(PathBuf::from),
            })
        }
        "status" => {
            collect_flags(
                rest,
                &mut [
                    ("--tag", &mut tag),
                    ("--state-dir", &mut state_dir),
                    ("--config", &mut config),
                ],
            )?;
            Ok(Cmd::ImageStatus {
                tag: tag.unwrap_or_else(|| DEFAULT_TAG.to_owned()),
                state_dir: state_dir.map(PathBuf::from),
                config: config.map(PathBuf::from),
            })
        }
        other => Err(format!("unknown image subcommand {other:?}")),
    }
}

fn parse_engine(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("engine needs a subcommand")?;
    match sub.as_str() {
        "status" => {
            let mut socket = None;
            let mut engine = None;
            let mut profile = None;
            collect_flags(
                rest,
                &mut [
                    ("--socket", &mut socket),
                    ("--engine", &mut engine),
                    ("--profile", &mut profile),
                ],
            )?;
            Ok(Cmd::EngineStatus {
                socket: PathBuf::from(socket.ok_or("engine status needs --socket")?),
                engine: engine.ok_or("engine status needs --engine")?,
                profile,
            })
        }
        other => Err(format!("unknown engine subcommand {other:?}")),
    }
}

fn default_state_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".local/state/ctx"))
        .ok_or_else(|| "HOME is not set; pass --state-dir".to_owned())
}

/// Resolves the effective config: read from `--config` (default
/// `<state>/config.toml`, absent file means defaults), with a
/// `--state-dir` flag overriding the file's `state_dir`.
fn load_config(
    state_dir: Option<PathBuf>,
    config: Option<PathBuf>,
) -> Result<Config, Box<dyn std::error::Error>> {
    let path = match config {
        Some(path) => path,
        None => match &state_dir {
            Some(dir) => dir.join(CONFIG_FILE),
            None => default_state_dir()?.join(CONFIG_FILE),
        },
    };
    let mut config = Config::load(&path)?;
    if let Some(dir) = state_dir {
        config.state_dir = dir;
    } else if config.state_dir.as_os_str().is_empty() {
        config.state_dir = default_state_dir()?;
    }
    Ok(config)
}

#[tokio::main]
async fn run(cmd: Cmd) -> Result<u8, Box<dyn std::error::Error>> {
    match cmd {
        Cmd::Loop(args) => return loop_cmd::run(args).await,
        Cmd::Serve {
            socket,
            state_dir,
            config,
            reattach_all,
        } => {
            let config = load_config(state_dir, config)?;
            // The flag and the config key are twins: either turning it on
            // adopts every orphan at start.
            let reattach_all = reattach_all || config.daemon.reattach_all;
            let orphan_ttl = config.daemon.orphan_ttl_s.map(Duration::from_secs);
            let ctx = Ctx::builder().config(config).build().await?;
            let server = Server::with_core(&ctx);
            let manager = ctx.manager();
            let registry = ctx.registry();
            // Recovery runs before the socket accepts callers, so a
            // caller's first session.list already reports orphans. A
            // Docker daemon that cannot be reached fails serve here.
            let orphans = manager.reconcile_orphans(&registry).await?;
            for sid in &orphans {
                eprintln!("ctx: session {sid} orphaned");
            }
            if reattach_all {
                for sid in &orphans {
                    match ctx.adopt_session(sid).await {
                        Ok(()) => eprintln!("ctx: session {sid} adopted"),
                        // The failed orphan stays orphaned and remains
                        // resolvable later; the daemon still starts.
                        Err(e) => tracing::warn!(sid, error = %e, "reattach failed"),
                    }
                }
            }
            let reaper = IdleReaper::spawn(
                manager,
                registry,
                ReaperConfig {
                    orphan_ttl,
                    ..ReaperConfig::default()
                },
            );
            server.serve_unix(&socket).await?;
            reaper.stop().await;
        }
        Cmd::Stdio { state_dir, config } => {
            let config = load_config(state_dir, config)?;
            let ctx = Ctx::builder().config(config).build().await?;
            // The same recovery pass serve runs: stored sessions get
            // marked orphaned and their containers bound, so adoption
            // quiesces leftover engine processes instead of racing them.
            let orphans = ctx.manager().reconcile_orphans(&ctx.registry()).await?;
            for sid in &orphans {
                eprintln!("ctx: session {sid} orphaned");
            }
            Server::with_core(&ctx).serve_stdio().await?;
        }
        Cmd::ImageBuild(request) => {
            let builder = ImageBuilder::connect()?;
            builder.build(&request, |line| eprintln!("{line}")).await?;
            println!("built {}", request.tag);
        }
        Cmd::ImageFetch {
            engine,
            version,
            state_dir,
            config,
        } => {
            let config = load_config(state_dir, config)?;
            let pins = resolved_pins(&config.engines);
            let targets = fetch_targets(&pins, engine.as_deref(), version.as_deref())?;
            let cache = BinaryCache::new(&config.state_dir);
            for (engine, version) in targets {
                cache
                    .ensure(&engine, &version, |line| eprintln!("{line}"))
                    .await?;
                println!("fetched {engine} {version}");
            }
        }
        Cmd::EngineStatus {
            socket,
            engine,
            profile,
        } => return engine_status(&socket, engine, profile).await,
        Cmd::ImageStatus {
            tag,
            state_dir,
            config,
        } => image_status(&tag, state_dir, config).await?,
    }
    Ok(0)
}

/// Prints the environment image's state and each engine pin's cache
/// state.
async fn image_status(
    tag: &str,
    state_dir: Option<PathBuf>,
    config: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = load_config(state_dir, config)?;
    let status = ImageBuilder::connect()?.status(tag).await?;
    if status.present {
        println!("image: {tag}");
        if let Some(id) = status.id {
            println!("id: {id}");
        }
        let label = status.label.as_deref().unwrap_or("unknown");
        if status.stale {
            println!("label: {label} (stale: expected {EXPECTED_VERSION})");
        } else {
            println!("label: {label}");
        }
    } else {
        println!("image: {tag} (not built)");
    }
    let cache = BinaryCache::new(&config.state_dir);
    for (engine, version) in resolved_pins(&config.engines) {
        let state = if cache.valid(&engine, &version).await {
            "cached"
        } else {
            "not cached"
        };
        println!("{engine}: {version} ({state})");
    }
    Ok(())
}

/// The client mode behind `ctx engine status`: one wire connection to a
/// running daemon, the hello handshake, one `engine.status` request, and
/// the per-profile rows as JSON lines on stdout. The daemon owns the
/// state dir; a socket nobody serves is an error, not a fallback.
async fn engine_status(
    socket: &Path,
    engine: String,
    profile: Option<String>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let stream = UnixStream::connect(socket).await.map_err(|e| {
        format!(
            "cannot connect to {}: {e}; is a daemon serving that socket?",
            socket.display()
        )
    })?;
    let mut client = Framed::new(stream, FrameCodec);
    let hello = Request::Hello(Hello {
        proto: vec![PROTO_VERSION],
    });
    let res = round_trip(&mut client, "hello", &hello).await?;
    if !res.ok {
        return Err(res_failure("hello", &res).into());
    }
    let status = Request::EngineStatus(EngineStatus { engine, profile });
    let res = round_trip(&mut client, "status", &status).await?;
    if !res.ok {
        return Err(res_failure("engine.status", &res).into());
    }
    let data = res.data.ok_or("engine.status answered without data")?;
    let ok: EngineStatusOk = serde_json::from_value(data)
        .map_err(|_| "engine.status answered with an unexpected shape")?;
    for row in ok.profiles {
        println!("{}", serde_json::to_string(&row)?);
    }
    Ok(0)
}

/// Sends one request over the wire connection and returns its response,
/// skipping interleaved event frames.
async fn round_trip(
    client: &mut Framed<UnixStream, FrameCodec>,
    id: &str,
    request: &Request,
) -> Result<ResFrame, Box<dyn std::error::Error>> {
    client
        .send(&Frame::Req(ReqFrame::new(id, request)?))
        .await?;
    loop {
        let item = client
            .next()
            .await
            .ok_or("the daemon closed the connection")?;
        match item?? {
            Frame::Res(res) => return Ok(res),
            Frame::Event(_) => {}
            Frame::Req(_) => return Err("unexpected request frame from the daemon".into()),
        }
    }
}

/// One line naming a refused wire request.
fn res_failure(op: &str, res: &ResFrame) -> String {
    match &res.error {
        Some(error) => format!("{op} failed ({}): {}", error.code, error.message),
        None => format!("{op} failed"),
    }
}
