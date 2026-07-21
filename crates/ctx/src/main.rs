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
use ctx::server::{Server, WsConfig};
use ctx::session::{IdleReaper, ReaperConfig};
use ctx::wire::{
    EngineStatus, EngineStatusOk, Frame, FrameCodec, Hello, KeyCreate, KeyCreateOk, KeyList,
    KeyListOk, KeyRevoke, PROTO_VERSION, ReqFrame, Request, ResFrame, error_chain,
};
use futures_util::{SinkExt, StreamExt};
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

mod loop_cmd;
mod remotes;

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
    "usage: ctx serve --socket PATH [--ws ADDR[:PORT]] [--ws-external] [--state-dir PATH]
                 [--config PATH] [--reattach-all]
       ctx stdio [--state-dir PATH] [--config PATH]
       ctx loop --workspace PATH [--ledger RUNBOOK.md] [--prompt-file F] [--engine E]
                [--model M] [--orchestrator-model M] [--profile P] [--until TEXT]
                [--max-iterations N] [--max-budget-usd X] [--state-dir D] [--config F] [-v]
       ctx image build [--tag TAG] [--shim PATH] [--context DIR]
       ctx image fetch [--engine ENGINE] [--version VERSION] [--state-dir PATH] [--config PATH]
       ctx image status [--tag TAG] [--state-dir PATH] [--config PATH]
       ctx engine status --socket PATH --engine ENGINE [--profile NAME]
       ctx key create --socket PATH (--scopes S1,S2|--admin) [--name NAME] [--profile NAME]
       ctx key list --socket PATH
       ctx key revoke ID --socket PATH
       ctx remote add NAME URL [--key-file PATH]
       ctx remote list
       ctx remote remove NAME
       ctx remote default NAME
       ctx [-r NAME | --remote NAME] COMMAND ...";

const CONFIG_FILE: &str = "config.toml";

enum Cmd {
    Serve {
        socket: PathBuf,
        state_dir: Option<PathBuf>,
        config: Option<PathBuf>,
        reattach_all: bool,
        ws: Option<String>,
        ws_external: bool,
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
    KeyCreate {
        socket: PathBuf,
        name: Option<String>,
        scopes: Vec<String>,
        profile: Option<String>,
    },
    KeyList {
        socket: PathBuf,
    },
    KeyRevoke {
        socket: PathBuf,
        key: String,
    },
    RemoteAdd {
        name: String,
        url: String,
        key_file: Option<PathBuf>,
    },
    RemoteList,
    RemoteRemove {
        name: String,
    },
    RemoteDefault {
        name: String,
    },
    Loop(loop_cmd::LoopArgs),
}

impl Cmd {
    /// Whether this command manages the remotes file itself, which puts
    /// it outside remote-target selection.
    fn manages_remotes(&self) -> bool {
        matches!(
            self,
            Cmd::RemoteAdd { .. }
                | Cmd::RemoteList
                | Cmd::RemoteRemove { .. }
                | Cmd::RemoteDefault { .. }
        )
    }
}

/// One parsed command line: the global remote selection and the
/// command it applies to.
struct Invocation {
    remote: Option<String>,
    cmd: Cmd,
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
    let invocation = match parse_invocation(&args) {
        Ok(invocation) => invocation,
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
    match run(invocation) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("ctx: {}", error_chain(e.as_ref()));
            ExitCode::FAILURE
        }
    }
}

fn parse_invocation(args: &[String]) -> Result<Invocation, String> {
    let (remote, rest) = take_remote_flag(args)?;
    Ok(Invocation {
        remote,
        cmd: parse(rest)?,
    })
}

/// Splits off the global `-r`/`--remote` selection, which precedes the
/// command.
fn take_remote_flag(args: &[String]) -> Result<(Option<String>, &[String]), String> {
    let Some((first, rest)) = args.split_first() else {
        return Ok((None, args));
    };
    let (flag, inline) = match first.split_once('=') {
        Some((flag, value)) => (flag, Some(value)),
        None => (first.as_str(), None),
    };
    if flag != "-r" && flag != "--remote" {
        return Ok((None, args));
    }
    if let Some(value) = inline {
        Ok((Some(value.to_owned()), rest))
    } else {
        let (name, rest) = rest.split_first().ok_or(format!("{flag} needs a name"))?;
        Ok((Some(name.clone()), rest))
    }
}

fn parse(args: &[String]) -> Result<Cmd, String> {
    let (command, rest) = args.split_first().ok_or("missing command")?;
    match command.as_str() {
        "serve" | "stdio" => parse_daemon(command, rest),
        "loop" => Ok(Cmd::Loop(loop_cmd::parse(rest)?)),
        "image" => parse_image(rest),
        "engine" => parse_engine(rest),
        "key" => parse_key(rest),
        "remote" => parse_remote(rest),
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
    let mut ws = None;
    let mut rest: Vec<String> = rest.to_vec();
    let before = rest.len();
    rest.retain(|arg| arg != "--reattach-all");
    let reattach_all = rest.len() < before;
    let before = rest.len();
    rest.retain(|arg| arg != "--ws-external");
    let ws_external = rest.len() < before;
    collect_flags(
        &rest,
        &mut [
            ("--socket", &mut socket),
            ("--state-dir", &mut state_dir),
            ("--config", &mut config),
            ("--ws", &mut ws),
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
            ws,
            ws_external,
        })
    } else {
        if socket.is_some() {
            return Err("stdio takes no --socket".to_owned());
        }
        if reattach_all {
            return Err("stdio takes no --reattach-all".to_owned());
        }
        if ws.is_some() || ws_external {
            return Err("stdio takes no ws listener flags".to_owned());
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

fn parse_key(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("key needs a subcommand")?;
    match sub.as_str() {
        "create" => {
            let mut rest: Vec<String> = rest.to_vec();
            let before = rest.len();
            rest.retain(|arg| arg != "--admin");
            let admin = rest.len() < before;
            let mut socket = None;
            let mut name = None;
            let mut scopes = None;
            let mut profile = None;
            collect_flags(
                &rest,
                &mut [
                    ("--socket", &mut socket),
                    ("--name", &mut name),
                    ("--scopes", &mut scopes),
                    ("--profile", &mut profile),
                ],
            )?;
            let scopes = match (admin, scopes) {
                (true, Some(_)) => {
                    return Err("--admin and --scopes are mutually exclusive".to_owned());
                }
                (true, None) => vec!["admin".to_owned()],
                (false, Some(list)) => list.split(',').map(str::to_owned).collect(),
                (false, None) => return Err("key create needs --scopes or --admin".to_owned()),
            };
            Ok(Cmd::KeyCreate {
                socket: PathBuf::from(socket.ok_or("key create needs --socket")?),
                name,
                scopes,
                profile,
            })
        }
        "list" => {
            let mut socket = None;
            collect_flags(rest, &mut [("--socket", &mut socket)])?;
            Ok(Cmd::KeyList {
                socket: PathBuf::from(socket.ok_or("key list needs --socket")?),
            })
        }
        "revoke" => {
            let (key, rest) = rest.split_first().ok_or("key revoke needs a key id")?;
            if key.starts_with('-') {
                return Err("key revoke needs a key id".to_owned());
            }
            let mut socket = None;
            collect_flags(rest, &mut [("--socket", &mut socket)])?;
            Ok(Cmd::KeyRevoke {
                socket: PathBuf::from(socket.ok_or("key revoke needs --socket")?),
                key: key.clone(),
            })
        }
        other => Err(format!("unknown key subcommand {other:?}")),
    }
}

fn parse_remote(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("remote needs a subcommand")?;
    let positional = |rest: &[String], what: &str| -> Result<String, String> {
        match rest.split_first() {
            Some((name, rest)) if !name.starts_with('-') && rest.is_empty() => Ok(name.clone()),
            _ => Err(format!("remote {sub} needs exactly one {what}")),
        }
    };
    match sub.as_str() {
        "add" => {
            let (name, rest) = rest.split_first().ok_or("remote add needs a name")?;
            let (url, rest) = rest.split_first().ok_or("remote add needs a url")?;
            if name.starts_with('-') || url.starts_with('-') {
                return Err("remote add needs a name and a url".to_owned());
            }
            let mut key_file = None;
            collect_flags(rest, &mut [("--key-file", &mut key_file)])?;
            Ok(Cmd::RemoteAdd {
                name: name.clone(),
                url: url.clone(),
                key_file: key_file.map(PathBuf::from),
            })
        }
        "list" => {
            collect_flags(rest, &mut [])?;
            Ok(Cmd::RemoteList)
        }
        "remove" => Ok(Cmd::RemoteRemove {
            name: positional(rest, "name")?,
        }),
        "default" => Ok(Cmd::RemoteDefault {
            name: positional(rest, "name")?,
        }),
        other => Err(format!("unknown remote subcommand {other:?}")),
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
async fn run(invocation: Invocation) -> Result<u8, Box<dyn std::error::Error>> {
    let Invocation { remote, cmd } = invocation;
    // The selection resolves now so a bad name or an unreadable file
    // fails by name, but no command dials a remote yet.
    if let Some(name) = remote {
        if cmd.manages_remotes() {
            return Err(
                "ctx remote manages the remotes file and takes no --remote selection".into(),
            );
        }
        let path = remotes::config_path()?;
        remotes::resolve(Some(&name), &remotes::EnvSelection::from_env(), &path)?;
        return Err(
            format!("remote {name:?} selected, but remote transport is not yet supported").into(),
        );
    }
    match cmd {
        Cmd::Loop(args) => return loop_cmd::run(args).await,
        Cmd::Serve {
            socket,
            state_dir,
            config,
            reattach_all,
            ws,
            ws_external,
        } => serve(socket, state_dir, config, reattach_all, ws, ws_external).await?,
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
        Cmd::KeyCreate {
            socket,
            name,
            scopes,
            profile,
        } => return key_create(&socket, name, scopes, profile).await,
        Cmd::KeyList { socket } => return key_list(&socket).await,
        Cmd::KeyRevoke { socket, key } => return key_revoke(&socket, key).await,
        Cmd::RemoteAdd {
            name,
            url,
            key_file,
        } => {
            let key = read_remote_key(key_file.as_deref(), &name)?;
            remotes::add(&remotes::config_path()?, &name, &url, &key)?;
            println!("added {name}");
        }
        Cmd::RemoteList => {
            for row in remotes::list(&remotes::config_path()?)? {
                let marker = if row.is_default { "*" } else { " " };
                println!("{marker} {} {} {}", row.name, row.url, row.hint);
            }
        }
        Cmd::RemoteRemove { name } => {
            remotes::remove(&remotes::config_path()?, &name)?;
            println!("removed {name}");
        }
        Cmd::RemoteDefault { name } => {
            remotes::set_default(&remotes::config_path()?, &name)?;
            println!("default {name}");
        }
        Cmd::ImageStatus {
            tag,
            state_dir,
            config,
        } => image_status(&tag, state_dir, config).await?,
    }
    Ok(0)
}

/// The daemon behind `ctx serve`: recovery, the idle reaper, the unix
/// socket, and the WS listener when one is configured.
async fn serve(
    socket: PathBuf,
    state_dir: Option<PathBuf>,
    config: Option<PathBuf>,
    reattach_all: bool,
    ws: Option<String>,
    ws_external: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = load_config(state_dir, config)?;
    // The flag and the config key are twins: either turning it on
    // adopts every orphan at start.
    let reattach_all = reattach_all || config.daemon.reattach_all;
    let orphan_ttl = config.daemon.orphan_ttl_s.map(Duration::from_secs);
    // The --ws flag overrides the configured bind; either external
    // switch permits a non-loopback bind.
    let ws_config = ws
        .or_else(|| config.remote.ws_bind.clone())
        .map(|bind| WsConfig {
            bind,
            external: ws_external || config.remote.ws_external,
            trust_forwarded: config.remote.trust_forwarded,
        });
    let max_sessions = config.remote.max_sessions;
    let ctx = Ctx::builder().config(config).build().await?;
    let server = Server::with_core(&ctx).with_max_sessions(max_sessions);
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
    // The WS listener binds before serving starts, so a refused bind is
    // a startup error rather than a background failure.
    match ws_config {
        Some(ws_config) => {
            let listener = server.bind_ws(ws_config).await?;
            tokio::try_join!(server.serve_unix(&socket), listener.run())?;
        }
        None => server.serve_unix(&socket).await?,
    }
    reaper.stop().await;
    Ok(())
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
/// the per-profile rows as JSON lines on stdout.
async fn engine_status(
    socket: &Path,
    engine: String,
    profile: Option<String>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut client = connect_client(socket).await?;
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

/// The client mode behind `ctx key create`: mints a key over the
/// daemon's unix socket and prints the response as one JSON line. The
/// token appears in that line and nowhere else, ever; store it now.
async fn key_create(
    socket: &Path,
    name: Option<String>,
    scopes: Vec<String>,
    profile: Option<String>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut client = connect_client(socket).await?;
    let create = Request::KeyCreate(KeyCreate {
        name,
        scopes,
        profile,
    });
    let res = round_trip(&mut client, "create", &create).await?;
    if !res.ok {
        return Err(res_failure("key.create", &res).into());
    }
    let data = res.data.ok_or("key.create answered without data")?;
    let ok: KeyCreateOk =
        serde_json::from_value(data).map_err(|_| "key.create answered with an unexpected shape")?;
    println!("{}", serde_json::to_string(&ok)?);
    Ok(0)
}

/// The client mode behind `ctx key list`: one row per key as JSON
/// lines, revoked rows included; rows carry the hint, never the token.
async fn key_list(socket: &Path) -> Result<u8, Box<dyn std::error::Error>> {
    let mut client = connect_client(socket).await?;
    let res = round_trip(&mut client, "list", &Request::KeyList(KeyList {})).await?;
    if !res.ok {
        return Err(res_failure("key.list", &res).into());
    }
    let data = res.data.ok_or("key.list answered without data")?;
    let ok: KeyListOk =
        serde_json::from_value(data).map_err(|_| "key.list answered with an unexpected shape")?;
    for row in ok.keys {
        println!("{}", serde_json::to_string(&row)?);
    }
    Ok(0)
}

/// Reads the key for `ctx remote add` from `--key-file` or stdin -
/// never from argv - prompting on stderr when stdin is a terminal. The
/// value stays out of every error this can return.
fn read_remote_key(
    key_file: Option<&Path>,
    name: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    use std::io::{BufRead, IsTerminal, Read};

    let raw = if let Some(path) = key_file {
        std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?
    } else {
        let stdin = std::io::stdin();
        let mut text = String::new();
        if stdin.is_terminal() {
            eprint!("key for {name}: ");
            stdin.lock().read_line(&mut text)?;
        } else {
            stdin.lock().read_to_string(&mut text)?;
        }
        text
    };
    Ok(raw.trim().to_owned())
}

/// The client mode behind `ctx key revoke`: revokes the key by id.
async fn key_revoke(socket: &Path, key: String) -> Result<u8, Box<dyn std::error::Error>> {
    let mut client = connect_client(socket).await?;
    let revoke = Request::KeyRevoke(KeyRevoke { key: key.clone() });
    let res = round_trip(&mut client, "revoke", &revoke).await?;
    if !res.ok {
        return Err(res_failure("key.revoke", &res).into());
    }
    println!("revoked {key}");
    Ok(0)
}

/// Opens a wire connection to a running daemon and completes the hello
/// handshake. The daemon owns the state dir; a socket nobody serves is
/// an error, not a fallback.
async fn connect_client(
    socket: &Path,
) -> Result<Framed<UnixStream, FrameCodec>, Box<dyn std::error::Error>> {
    let stream = UnixStream::connect(socket).await.map_err(|e| {
        format!(
            "cannot connect to {}: {e}; is a daemon serving that socket?",
            socket.display()
        )
    })?;
    let mut client = Framed::new(stream, FrameCodec);
    let hello = Request::Hello(Hello {
        proto: vec![PROTO_VERSION],
        ..Hello::default()
    });
    let res = round_trip(&mut client, "hello", &hello).await?;
    if !res.ok {
        return Err(res_failure("hello", &res).into());
    }
    Ok(client)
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

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn serve_parses_the_ws_listener_flags() {
        let cmd = parse(&args(&[
            "serve",
            "--socket",
            "/tmp/ctx.sock",
            "--ws",
            "0.0.0.0:7433",
            "--ws-external",
        ]))
        .unwrap();
        let Cmd::Serve {
            ws, ws_external, ..
        } = cmd
        else {
            panic!("expected a serve command");
        };
        assert_eq!(ws.as_deref(), Some("0.0.0.0:7433"));
        assert!(ws_external);

        let cmd = parse(&args(&["serve", "--socket", "/tmp/ctx.sock"])).unwrap();
        let Cmd::Serve {
            ws, ws_external, ..
        } = cmd
        else {
            panic!("expected a serve command");
        };
        assert_eq!(ws, None);
        assert!(!ws_external);

        assert!(parse(&args(&["stdio", "--ws", "127.0.0.1:7433"])).is_err());
        assert!(parse(&args(&["stdio", "--ws-external"])).is_err());
    }

    #[test]
    fn key_create_admin_mints_the_admin_scope() {
        let cmd = parse(&args(&[
            "key",
            "create",
            "--admin",
            "--socket",
            "/tmp/ctx.sock",
            "--name",
            "bootstrap",
        ]))
        .unwrap();
        let Cmd::KeyCreate {
            socket,
            name,
            scopes,
            profile,
        } = cmd
        else {
            panic!("expected a key create command");
        };
        assert_eq!(socket, PathBuf::from("/tmp/ctx.sock"));
        assert_eq!(name.as_deref(), Some("bootstrap"));
        assert_eq!(scopes, ["admin"]);
        assert_eq!(profile, None);
    }

    #[test]
    fn key_create_splits_the_scopes_list() {
        let cmd = parse(&args(&[
            "key",
            "create",
            "--scopes",
            "sessions,read",
            "--profile",
            "default",
            "--socket",
            "/tmp/ctx.sock",
        ]))
        .unwrap();
        let Cmd::KeyCreate {
            scopes, profile, ..
        } = cmd
        else {
            panic!("expected a key create command");
        };
        assert_eq!(scopes, ["sessions", "read"]);
        assert_eq!(profile.as_deref(), Some("default"));
    }

    #[test]
    fn key_create_needs_exactly_one_scope_source() {
        let Err(both) = parse(&args(&[
            "key",
            "create",
            "--admin",
            "--scopes",
            "read",
            "--socket",
            "/tmp/ctx.sock",
        ])) else {
            panic!("expected an error");
        };
        assert!(both.contains("mutually exclusive"));
        let Err(neither) = parse(&args(&["key", "create", "--socket", "/tmp/ctx.sock"])) else {
            panic!("expected an error");
        };
        assert!(neither.contains("--scopes or --admin"));
    }

    #[test]
    fn remote_add_takes_positionals_and_an_optional_key_file() {
        let cmd = parse(&args(&[
            "remote",
            "add",
            "home",
            "wss://ctx.example.net/ws",
        ]))
        .unwrap();
        let Cmd::RemoteAdd {
            name,
            url,
            key_file,
        } = cmd
        else {
            panic!("expected a remote add command");
        };
        assert_eq!(name, "home");
        assert_eq!(url, "wss://ctx.example.net/ws");
        assert_eq!(key_file, None);

        let cmd = parse(&args(&[
            "remote",
            "add",
            "home",
            "wss://ctx.example.net/ws",
            "--key-file",
            "/tmp/key",
        ]))
        .unwrap();
        let Cmd::RemoteAdd { key_file, .. } = cmd else {
            panic!("expected a remote add command");
        };
        assert_eq!(key_file, Some(PathBuf::from("/tmp/key")));

        assert!(parse(&args(&["remote", "add", "home"])).is_err());
        assert!(parse(&args(&["remote", "add", "--key-file", "x", "y"])).is_err());
    }

    #[test]
    fn remote_subcommands_take_exactly_their_arguments() {
        assert!(matches!(
            parse(&args(&["remote", "list"])).unwrap(),
            Cmd::RemoteList
        ));
        assert!(parse(&args(&["remote", "list", "extra"])).is_err());

        let Cmd::RemoteRemove { name } = parse(&args(&["remote", "remove", "home"])).unwrap()
        else {
            panic!("expected a remote remove command");
        };
        assert_eq!(name, "home");
        assert!(parse(&args(&["remote", "remove"])).is_err());
        assert!(parse(&args(&["remote", "remove", "a", "b"])).is_err());

        let Cmd::RemoteDefault { name } = parse(&args(&["remote", "default", "home"])).unwrap()
        else {
            panic!("expected a remote default command");
        };
        assert_eq!(name, "home");
        assert!(parse(&args(&["remote", "wipe"])).is_err());
    }

    #[test]
    fn the_global_remote_flag_precedes_the_command() {
        for flagged in [
            args(&["-r", "home", "key", "list", "--socket", "/tmp/ctx.sock"]),
            args(&[
                "--remote",
                "home",
                "key",
                "list",
                "--socket",
                "/tmp/ctx.sock",
            ]),
            args(&["--remote=home", "key", "list", "--socket", "/tmp/ctx.sock"]),
        ] {
            let invocation = parse_invocation(&flagged).unwrap();
            assert_eq!(invocation.remote.as_deref(), Some("home"));
            assert!(matches!(invocation.cmd, Cmd::KeyList { .. }));
        }

        let invocation =
            parse_invocation(&args(&["key", "list", "--socket", "/tmp/ctx.sock"])).unwrap();
        assert_eq!(invocation.remote, None);

        assert!(parse_invocation(&args(&["-r"])).is_err());
    }

    #[test]
    fn key_revoke_takes_a_positional_id() {
        let cmd = parse(&args(&[
            "key",
            "revoke",
            "k_0123456789abcdef",
            "--socket",
            "/tmp/ctx.sock",
        ]))
        .unwrap();
        let Cmd::KeyRevoke { socket, key } = cmd else {
            panic!("expected a key revoke command");
        };
        assert_eq!(socket, PathBuf::from("/tmp/ctx.sock"));
        assert_eq!(key, "k_0123456789abcdef");

        let Err(missing) = parse(&args(&["key", "revoke", "--socket", "/tmp/ctx.sock"])) else {
            panic!("expected an error");
        };
        assert!(missing.contains("needs a key id"));
    }
}
