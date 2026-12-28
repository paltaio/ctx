#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]
#![expect(clippy::print_stdout, reason = "CLI results go to stdout")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::{Config, DangerousCommands};
use ctx::image::cache::{BinaryCache, fetch_targets, resolved_pins};
use ctx::image::{
    BuildRequest, DEFAULT_CONTEXT, DEFAULT_SHIM, DEFAULT_TAG, EXPECTED_VERSION,
    GUARD_SINCE_VERSION, ImageBuilder,
};
use ctx::sandbox::{DeploymentScope, STATE_DIR_LABEL};
use ctx::server::{Server, WsConfig};
use ctx::session::{IdleReaper, ReaperConfig};
use ctx::wire::{
    EngineStatus, EngineStatusOk, EventFrame, Frame, KeyCreate, KeyCreateOk, KeyList, KeyListOk,
    KeyRevoke, KeyRevokeOk, ReqFrame, Request, ResFrame, SessionAttach, SessionCreate,
    SessionDelete, SessionInterrupt, SessionKill, SessionList, SessionListOk, SessionSend,
    error_chain,
};
use serde_json::Value;

mod bridge;
mod client;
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
       ctx engine status --engine ENGINE [--profile NAME] [--socket PATH]
       ctx key create (--scopes S1,S2|--admin) [--name NAME] [--profile NAME] [--socket PATH]
       ctx key list [--socket PATH]
       ctx key revoke ID [--socket PATH]
       ctx session create --engine ENGINE --prompt TEXT [--model M] [--effort E]
                   [--profile NAME] [--socket PATH]
       ctx session send ID --text TEXT [--agent A] [--model M] [--effort E] [--socket PATH]
       ctx session attach ID [--after-seq N] [--bridge [--bridge-auto]] [--socket PATH]
       ctx session list [--socket PATH]
       ctx session interrupt ID [--agent A] [--socket PATH]
       ctx session kill ID [--socket PATH]
       ctx session delete ID [--socket PATH]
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
    /// Serves one connection over stdin and stdout. No socket tells it of a
    /// daemon on the same state directory, and its recovery removes the
    /// sandboxes of the logins and queries that daemon runs. While one runs,
    /// give it a state directory of its own.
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
        socket: Option<PathBuf>,
        engine: String,
        profile: Option<String>,
    },
    Key {
        socket: Option<PathBuf>,
        cmd: KeyCmd,
    },
    Session {
        socket: Option<PathBuf>,
        cmd: SessionCmd,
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

/// A `ctx key` client subcommand.
enum KeyCmd {
    Create {
        name: Option<String>,
        scopes: Vec<String>,
        profile: Option<String>,
    },
    List,
    Revoke {
        key: String,
    },
}

/// A `ctx session` client subcommand.
enum SessionCmd {
    Create(Box<SessionCreate>),
    Send(SessionSend),
    Attach {
        session: String,
        after_seq: u64,
        /// Advertise the `bridge` capability on the connection the
        /// attach rides, so the session's agents can reach this client
        /// through `ctx client`.
        bridge: bool,
        /// Auto-approve every bridge request on this connection instead
        /// of prompting per request.
        bridge_auto: bool,
    },
    List,
    Interrupt {
        session: String,
        agent: Option<String>,
    },
    Kill {
        session: String,
    },
    Delete {
        session: String,
    },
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

    /// Whether this command talks to a running daemon in client mode,
    /// making it subject to remote-target selection.
    fn is_client(&self) -> bool {
        matches!(
            self,
            Cmd::EngineStatus { .. } | Cmd::Key { .. } | Cmd::Session { .. }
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
        "session" => parse_session(rest),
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
                socket: socket.map(PathBuf::from),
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
            Ok(Cmd::Key {
                socket: socket.map(PathBuf::from),
                cmd: KeyCmd::Create {
                    name,
                    scopes,
                    profile,
                },
            })
        }
        "list" => {
            let mut socket = None;
            collect_flags(rest, &mut [("--socket", &mut socket)])?;
            Ok(Cmd::Key {
                socket: socket.map(PathBuf::from),
                cmd: KeyCmd::List,
            })
        }
        "revoke" => {
            let (key, rest) = rest.split_first().ok_or("key revoke needs a key id")?;
            if key.starts_with('-') {
                return Err("key revoke needs a key id".to_owned());
            }
            let mut socket = None;
            collect_flags(rest, &mut [("--socket", &mut socket)])?;
            Ok(Cmd::Key {
                socket: socket.map(PathBuf::from),
                cmd: KeyCmd::Revoke { key: key.clone() },
            })
        }
        other => Err(format!("unknown key subcommand {other:?}")),
    }
}

fn parse_session(args: &[String]) -> Result<Cmd, String> {
    let (sub, rest) = args.split_first().ok_or("session needs a subcommand")?;
    let session_id = |rest: &[String]| -> Result<(String, Vec<String>), String> {
        match rest.split_first() {
            Some((id, rest)) if !id.starts_with('-') => Ok((id.clone(), rest.to_vec())),
            _ => Err(format!("session {sub} needs a session id")),
        }
    };
    let mut socket = None;
    let cmd = match sub.as_str() {
        "create" => parse_session_create(rest, &mut socket)?,
        "send" => {
            let (session, rest) = session_id(rest)?;
            parse_session_send(session, &rest, &mut socket)?
        }
        "attach" => {
            let (session, mut rest) = session_id(rest)?;
            let before = rest.len();
            rest.retain(|arg| arg != "--bridge");
            let bridge = rest.len() < before;
            let before = rest.len();
            rest.retain(|arg| arg != "--bridge-auto");
            let bridge_auto = rest.len() < before;
            if bridge_auto && !bridge {
                return Err("--bridge-auto requires --bridge".to_owned());
            }
            let mut after_seq = None;
            collect_flags(
                &rest,
                &mut [("--socket", &mut socket), ("--after-seq", &mut after_seq)],
            )?;
            let after_seq = match after_seq {
                Some(raw) => raw
                    .parse()
                    .map_err(|_| format!("bad --after-seq {raw:?}"))?,
                None => 0,
            };
            SessionCmd::Attach {
                session,
                after_seq,
                bridge,
                bridge_auto,
            }
        }
        "list" => {
            collect_flags(rest, &mut [("--socket", &mut socket)])?;
            SessionCmd::List
        }
        "interrupt" => {
            let (session, rest) = session_id(rest)?;
            let mut agent = None;
            collect_flags(
                &rest,
                &mut [("--socket", &mut socket), ("--agent", &mut agent)],
            )?;
            SessionCmd::Interrupt { session, agent }
        }
        "kill" => {
            let (session, rest) = session_id(rest)?;
            collect_flags(&rest, &mut [("--socket", &mut socket)])?;
            SessionCmd::Kill { session }
        }
        "delete" => {
            let (session, rest) = session_id(rest)?;
            collect_flags(&rest, &mut [("--socket", &mut socket)])?;
            SessionCmd::Delete { session }
        }
        other => return Err(format!("unknown session subcommand {other:?}")),
    };
    Ok(Cmd::Session {
        socket: socket.map(PathBuf::from),
        cmd,
    })
}

fn parse_session_create(
    rest: &[String],
    socket: &mut Option<String>,
) -> Result<SessionCmd, String> {
    let mut engine = None;
    let mut model = None;
    let mut effort = None;
    let mut profile = None;
    let mut prompt = None;
    collect_flags(
        rest,
        &mut [
            ("--socket", socket),
            ("--engine", &mut engine),
            ("--model", &mut model),
            ("--effort", &mut effort),
            ("--profile", &mut profile),
            ("--prompt", &mut prompt),
        ],
    )?;
    let engine = engine.ok_or("session create needs --engine")?;
    let profiles = profile
        .map(|name| BTreeMap::from([(engine.clone(), name)]))
        .unwrap_or_default();
    Ok(SessionCmd::Create(Box::new(SessionCreate {
        engine,
        model,
        effort,
        prompt: prompt.ok_or("session create needs --prompt")?,
        profiles,
        ..SessionCreate::default()
    })))
}

fn parse_session_send(
    session: String,
    rest: &[String],
    socket: &mut Option<String>,
) -> Result<SessionCmd, String> {
    let mut text = None;
    let mut agent = None;
    let mut model = None;
    let mut effort = None;
    collect_flags(
        rest,
        &mut [
            ("--socket", socket),
            ("--text", &mut text),
            ("--agent", &mut agent),
            ("--model", &mut model),
            ("--effort", &mut effort),
        ],
    )?;
    Ok(SessionCmd::Send(SessionSend {
        session,
        text: text.ok_or("session send needs --text")?,
        agent,
        model,
        effort,
        engine: None,
        restart: false,
    }))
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
    if remote.is_some() && !cmd.is_client() {
        return Err(if cmd.manages_remotes() {
            "ctx remote manages the remotes file and takes no --remote selection"
        } else {
            "--remote selects a target for client commands only"
        }
        .into());
    }
    let remote = remote.as_deref();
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
            warn_on_guardless_image(&config).await;
            let ctx = Ctx::builder().config(config).build().await?;
            // The same recovery pass serve runs: stored sessions get
            // marked orphaned and their containers bound, so adoption
            // quiesces leftover engine processes instead of racing them.
            let orphans = ctx.recover().await?;
            for sid in &orphans {
                eprintln!("ctx: session {sid} orphaned");
            }
            for sid in ctx.adopt_pending_retries().await? {
                eprintln!("ctx: session {sid} adopted with a pending retry");
            }
            let outcome = Server::with_core(&ctx).serve_stdio().await;
            ctx.shutdown().await;
            outcome?;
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
        } => {
            let mut client = connect_target(remote, socket.as_deref()).await?;
            return engine_status(&mut client, engine, profile).await;
        }
        Cmd::Key { socket, cmd } => {
            let mut client = connect_target(remote, socket.as_deref()).await?;
            return key_command(&mut client, cmd).await;
        }
        Cmd::Session { socket, cmd } => return session_mode(remote, socket.as_deref(), cmd).await,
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
    // Before anything touches the state directory of a daemon that runs.
    Server::check_unix(&socket).await?;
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
    warn_on_guardless_image(&config).await;
    let ctx = Ctx::builder().config(config).build().await?;
    let server = Server::with_core(&ctx).with_max_sessions(max_sessions);
    let manager = ctx.manager();
    let registry = ctx.registry();
    // Recovery runs before the socket accepts callers, so a
    // caller's first session.list already reports orphans. A
    // Docker daemon that cannot be reached fails serve here.
    let orphans = ctx.recover().await?;
    for sid in &orphans {
        eprintln!("ctx: session {sid} orphaned");
    }
    // Sessions holding a pending retry are adopted whatever
    // reattach_all says, so each retry fires at its due time.
    for sid in ctx.adopt_pending_retries().await? {
        eprintln!("ctx: session {sid} adopted with a pending retry");
    }
    if reattach_all {
        for sid in &orphans {
            match ctx.adopt_session(sid).await {
                Ok(()) => eprintln!("ctx: session {sid} adopted"),
                // The failed orphan stays orphaned and remains
                // resolvable later; the daemon still starts.
                Err(e) => tracing::warn!(sid, error = %error_chain(&e), "reattach failed"),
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
    let outcome = match ws_config {
        Some(ws_config) => {
            let listener = server.bind_ws(ws_config).await?;
            tokio::try_join!(server.serve_unix(&socket), listener.run()).map(|_| ())
        }
        None => server.serve_unix(&socket).await,
    };
    reaper.stop().await;
    ctx.shutdown().await;
    Ok(outcome?)
}

/// Warns at daemon start when an engine runs under the command guard but
/// the configured sandbox image is older than [`GUARD_SINCE_VERSION`]. An
/// unreachable Docker endpoint or image lookup failure warns nothing.
async fn warn_on_guardless_image(config: &Config) {
    if !config
        .engines
        .values()
        .any(|engine| engine.dangerous_commands == DangerousCommands::Guard)
    {
        return;
    }
    let builder = if config.sandbox.docker_host.is_empty() {
        ImageBuilder::connect()
    } else {
        ImageBuilder::connect_host(&config.sandbox.docker_host)
    };
    let Ok(builder) = builder else {
        return;
    };
    let Ok(status) = builder.status(&config.sandbox.image).await else {
        return;
    };
    if status.lacks_guard() {
        let state_dir = config.state_dir.clone();
        let resolved = tokio::task::spawn_blocking(move || DeploymentScope::resolve(&state_dir));
        let Ok(scope) = resolved.await else {
            return;
        };
        tracing::warn!(
            image = %config.sandbox.image,
            label = status.label.as_deref().unwrap_or("none"),
            "a sandbox on an image older than label {GUARD_SINCE_VERSION} has no guard, or \
             one that login shells miss, and a session keeps its sandbox when ctx restarts; \
             rebuild the image, stop ctx, remove the containers labeled \
             {STATE_DIR_LABEL}={}, and start ctx: each session gets a new sandbox at its \
             next turn",
            scope.digest
        );
    }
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

/// A client command's resolved dial target, kept past the first
/// connection so the attach stream can redial a dropped one.
struct Redial {
    target: DialTarget,
    /// Capability strings each connection's hello advertises. A
    /// capability holds per connection, so a redial re-advertises them.
    caps: Vec<String>,
}

/// The address a client connection dials.
enum DialTarget {
    Unix(PathBuf),
    Ws {
        url: String,
        key: remotes::RemoteKey,
    },
}

impl Redial {
    /// Opens one wire connection to the target, hello included.
    async fn connect(&self) -> Result<client::Client, client::ClientError> {
        match &self.target {
            DialTarget::Unix(socket) => client::Client::connect_unix(socket, &self.caps).await,
            DialTarget::Ws { url, key } => client::Client::connect_ws(url, key, &self.caps).await,
        }
    }
}

/// Resolves the command's target - the `-r` flag, the env selection,
/// the remotes file's default - to the address a client connection
/// dials: the remote's WS endpoint, or the local unix socket.
fn resolve_redial(
    remote: Option<&str>,
    socket: Option<&Path>,
) -> Result<Redial, Box<dyn std::error::Error>> {
    let path = remotes::config_path()?;
    match remotes::resolve(remote, &remotes::EnvSelection::from_env(), &path)? {
        remotes::Target::Local => {
            let socket = socket.ok_or("no daemon socket: pass --socket or select a remote")?;
            Ok(Redial {
                target: DialTarget::Unix(socket.to_owned()),
                caps: Vec::new(),
            })
        }
        remotes::Target::Remote { url, key } => Ok(Redial {
            target: DialTarget::Ws { url, key },
            caps: Vec::new(),
        }),
    }
}

/// Resolves the command's target and opens the wire connection.
async fn connect_target(
    remote: Option<&str>,
    socket: Option<&Path>,
) -> Result<client::Client, Box<dyn std::error::Error>> {
    Ok(resolve_redial(remote, socket)?.connect().await?)
}

/// The client mode behind `ctx engine status`: one `engine.status`
/// request and the per-profile rows as JSON lines on stdout.
async fn engine_status(
    client: &mut client::Client,
    engine: String,
    profile: Option<String>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let status = Request::EngineStatus(EngineStatus { engine, profile });
    let res = client.round_trip("status", &status).await?;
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

/// Dispatches one `ctx key` subcommand over the connected client.
async fn key_command(
    client: &mut client::Client,
    cmd: KeyCmd,
) -> Result<u8, Box<dyn std::error::Error>> {
    match cmd {
        KeyCmd::Create {
            name,
            scopes,
            profile,
        } => key_create(client, name, scopes, profile).await,
        KeyCmd::List => key_list(client).await,
        KeyCmd::Revoke { key } => key_revoke(client, key).await,
    }
}

/// The client mode behind `ctx key create`: mints a key and prints the
/// response as one JSON line. The token appears in that line and
/// nowhere else, ever; store it now.
async fn key_create(
    client: &mut client::Client,
    name: Option<String>,
    scopes: Vec<String>,
    profile: Option<String>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let create = Request::KeyCreate(KeyCreate {
        name,
        scopes,
        profile,
    });
    let res = client.round_trip("create", &create).await?;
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
async fn key_list(client: &mut client::Client) -> Result<u8, Box<dyn std::error::Error>> {
    let res = client
        .round_trip("list", &Request::KeyList(KeyList {}))
        .await?;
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
async fn key_revoke(
    client: &mut client::Client,
    key: String,
) -> Result<u8, Box<dyn std::error::Error>> {
    let revoke = Request::KeyRevoke(KeyRevoke { key: key.clone() });
    let res = client.round_trip("revoke", &revoke).await?;
    if !res.ok {
        return Err(res_failure("key.revoke", &res).into());
    }
    println!("revoked {key}");
    if let Some(data) = res.data {
        let left: KeyRevokeOk = serde_json::from_value(data)?;
        eprintln!(
            "ctx: not ended: {}; revoke the key again to retry",
            left.failed_sessions.join(", ")
        );
        return Ok(1);
    }
    Ok(0)
}

/// Client mode behind `ctx session`: resolves the dial target,
/// advertises the bridge capability when the attach asks for it, and
/// dispatches the subcommand over a fresh connection.
async fn session_mode(
    remote: Option<&str>,
    socket: Option<&Path>,
    cmd: SessionCmd,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut redial = resolve_redial(remote, socket)?;
    if let SessionCmd::Attach { bridge: true, .. } = &cmd {
        redial.caps.push("bridge".to_owned());
    }
    let mut client = redial.connect().await?;
    session_command(&mut client, cmd, &redial).await
}

/// Dispatches one `ctx session` subcommand over the connected client.
async fn session_command(
    client: &mut client::Client,
    cmd: SessionCmd,
    redial: &Redial,
) -> Result<u8, Box<dyn std::error::Error>> {
    match cmd {
        SessionCmd::Create(create) => session_create(client, create).await,
        SessionCmd::Send(send) => {
            let session = send.session.clone();
            let request = Request::SessionSend(send);
            session_act(client, "session.send", "sent", &session, &request).await
        }
        SessionCmd::Attach {
            session,
            after_seq,
            bridge_auto,
            ..
        } => session_attach(client, redial, session, after_seq, bridge_auto).await,
        SessionCmd::List => session_list(client).await,
        SessionCmd::Interrupt { session, agent } => {
            let request = Request::SessionInterrupt(SessionInterrupt {
                session: session.clone(),
                agent,
            });
            session_act(
                client,
                "session.interrupt",
                "interrupted",
                &session,
                &request,
            )
            .await
        }
        SessionCmd::Kill { session } => {
            let request = Request::SessionKill(SessionKill {
                session: session.clone(),
            });
            session_act(client, "session.kill", "killed", &session, &request).await
        }
        SessionCmd::Delete { session } => {
            let request = Request::SessionDelete(SessionDelete {
                session: session.clone(),
            });
            session_act(client, "session.delete", "deleted", &session, &request).await
        }
    }
}

/// The client mode behind `ctx session create`: creates the session and
/// prints the response - the session id - as one JSON line.
async fn session_create(
    client: &mut client::Client,
    create: Box<SessionCreate>,
) -> Result<u8, Box<dyn std::error::Error>> {
    let res = client
        .round_trip("create", &Request::SessionCreate(create))
        .await?;
    if !res.ok {
        return Err(res_failure("session.create", &res).into());
    }
    let data = res.data.ok_or("session.create answered without data")?;
    println!("{}", serde_json::to_string(&data)?);
    Ok(0)
}

/// One session-addressed request whose success prints the acted-on id.
async fn session_act(
    client: &mut client::Client,
    op: &str,
    done: &str,
    session: &str,
    request: &Request,
) -> Result<u8, Box<dyn std::error::Error>> {
    let res = client.round_trip("act", request).await?;
    if !res.ok {
        return Err(res_failure(op, &res).into());
    }
    println!("{done} {session}");
    Ok(0)
}

/// The first redial delay after a dropped attach stream.
const RECONNECT_BASE: Duration = Duration::from_millis(250);

/// The redial delay cap.
const RECONNECT_CAP: Duration = Duration::from_secs(4);

/// Consecutive failed redials before the attach gives up.
const RECONNECT_ATTEMPTS: u32 = 8;

/// The client mode behind `ctx session attach`: streams the session's
/// events as JSON lines - the backfill after `after_seq`, then live -
/// until the session reaches a terminal state, serving any `bridge.*`
/// frames addressed to this connection along the way. A dropped
/// connection is redialed with backoff and the attach resumes from the
/// last seq printed, so every event is printed exactly once across the
/// gap; protocol and authentication failures stay fatal.
async fn session_attach(
    client: &mut client::Client,
    redial: &Redial,
    session: String,
    after_seq: u64,
    bridge_auto: bool,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut cursor = after_seq;
    let res = client
        .round_trip("attach", &attach_request(&session, cursor))
        .await?;
    if !res.ok {
        return Err(res_failure("session.attach", &res).into());
    }
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel(32);
    let (ctl_tx, mut ctl_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut serve = bridge::BridgeServe::new(bridge_auto, out_tx, ctl_tx);
    let mut next_req = 0u64;
    loop {
        let request = tokio::select! {
            frame = client.next() => match frame {
                Ok(Frame::Event(event)) if event.r#type.starts_with("bridge.") => {
                    serve.handle(event).await;
                    None
                }
                Ok(Frame::Event(event)) => {
                    if !advance_cursor(&mut cursor, &event, &session) {
                        continue;
                    }
                    println!("{}", serde_json::to_string(&event)?);
                    if event.sid == session && attach_done(&event) {
                        return Ok(0);
                    }
                    None
                }
                Ok(Frame::Res(_)) => None,
                Ok(Frame::Req(_)) => return Err("unexpected request frame from the daemon".into()),
                Err(e) if e.is_disconnect() => {
                    eprintln!("ctx: connection lost; reconnecting");
                    serve.reset();
                    *client = reattach(redial, &session, cursor).await?;
                    None
                }
                Err(e) => return Err(e.into()),
            },
            request = ctl_rx.recv() => request,
            request = out_rx.recv() => request,
            verdict = serve.verdict() => {
                serve.resolve(verdict).await;
                None
            }
        };
        let Some(request) = request else { continue };
        next_req += 1;
        let frame = Frame::Req(ReqFrame::new(format!("br{next_req}"), &request)?);
        match client.send(&frame).await {
            Ok(()) => {}
            Err(e) if e.is_disconnect() => {
                eprintln!("ctx: connection lost; reconnecting");
                serve.reset();
                *client = reattach(redial, &session, cursor).await?;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// The `session.attach` request resuming after a seq.
fn attach_request(session: &str, after_seq: u64) -> Request {
    Request::SessionAttach(SessionAttach {
        session: session.to_owned(),
        after_seq,
    })
}

/// Advances the attach resume cursor over one streamed event: the
/// session's events move it forward, and a seq at or below it is a
/// replayed duplicate to drop. Returns whether to print the event.
fn advance_cursor(cursor: &mut u64, event: &EventFrame, session: &str) -> bool {
    if event.sid != session {
        return true;
    }
    if event.seq <= *cursor {
        return false;
    }
    *cursor = event.seq;
    true
}

/// Redials a dropped attach stream: a fresh connection, hello, and
/// re-attach after the cursor, with exponential backoff between
/// attempts. Failed connections burn attempts; a refused hello or
/// attach is fatal, since retrying cannot change the answer.
async fn reattach(
    redial: &Redial,
    session: &str,
    after_seq: u64,
) -> Result<client::Client, Box<dyn std::error::Error>> {
    let mut backoff = client::Backoff::new(RECONNECT_BASE, RECONNECT_CAP);
    for _ in 0..RECONNECT_ATTEMPTS {
        tokio::time::sleep(backoff.next_delay()).await;
        let mut client = match redial.connect().await {
            Ok(client) => client,
            Err(e) if e.is_disconnect() => continue,
            Err(e) => return Err(e.into()),
        };
        match client
            .round_trip("attach", &attach_request(session, after_seq))
            .await
        {
            Ok(res) if res.ok => return Ok(client),
            Ok(res) => return Err(res_failure("session.attach", &res).into()),
            Err(e) if e.is_disconnect() => {}
            Err(e) => return Err(e.into()),
        }
    }
    Err(format!("connection lost; gave up after {RECONNECT_ATTEMPTS} reconnect attempts").into())
}

/// Whether an event ends an attach stream: a terminal session state, or
/// the broken marker on a session whose live stream is gone.
fn attach_done(event: &EventFrame) -> bool {
    match event.r#type.as_str() {
        "session.state" => matches!(
            event.data.get("state").and_then(Value::as_str),
            Some("completed" | "failed" | "killed")
        ),
        "session.broken" => true,
        _ => false,
    }
}

/// The client mode behind `ctx session list`: one row per visible
/// session as JSON lines.
async fn session_list(client: &mut client::Client) -> Result<u8, Box<dyn std::error::Error>> {
    let res = client
        .round_trip("list", &Request::SessionList(SessionList { filter: None }))
        .await?;
    if !res.ok {
        return Err(res_failure("session.list", &res).into());
    }
    let data = res.data.ok_or("session.list answered without data")?;
    let ok: SessionListOk = serde_json::from_value(data)
        .map_err(|_| "session.list answered with an unexpected shape")?;
    for row in ok.sessions {
        println!("{}", serde_json::to_string(&row)?);
    }
    Ok(0)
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
        let Cmd::Key {
            socket,
            cmd:
                KeyCmd::Create {
                    name,
                    scopes,
                    profile,
                },
        } = cmd
        else {
            panic!("expected a key create command");
        };
        assert_eq!(socket, Some(PathBuf::from("/tmp/ctx.sock")));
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
        let Cmd::Key {
            cmd: KeyCmd::Create {
                scopes, profile, ..
            },
            ..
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
            assert!(matches!(
                invocation.cmd,
                Cmd::Key {
                    cmd: KeyCmd::List,
                    ..
                }
            ));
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
        let Cmd::Key {
            socket,
            cmd: KeyCmd::Revoke { key },
        } = cmd
        else {
            panic!("expected a key revoke command");
        };
        assert_eq!(socket, Some(PathBuf::from("/tmp/ctx.sock")));
        assert_eq!(key, "k_0123456789abcdef");

        let Err(missing) = parse(&args(&["key", "revoke", "--socket", "/tmp/ctx.sock"])) else {
            panic!("expected an error");
        };
        assert!(missing.contains("needs a key id"));
    }

    #[test]
    fn session_create_builds_the_spec_and_maps_the_profile() {
        let cmd = parse(&args(&[
            "session",
            "create",
            "--engine",
            "fake",
            "--model",
            "fake-1",
            "--profile",
            "work",
            "--prompt",
            "do it",
        ]))
        .unwrap();
        let Cmd::Session {
            socket,
            cmd: SessionCmd::Create(create),
        } = cmd
        else {
            panic!("expected a session create command");
        };
        assert_eq!(socket, None);
        assert_eq!(create.engine, "fake");
        assert_eq!(create.model.as_deref(), Some("fake-1"));
        assert_eq!(create.prompt, "do it");
        assert_eq!(
            create.profiles,
            BTreeMap::from([("fake".to_owned(), "work".to_owned())])
        );

        let bare = parse(&args(&[
            "session", "create", "--engine", "fake", "--prompt", "go",
        ]))
        .unwrap();
        let Cmd::Session {
            cmd: SessionCmd::Create(create),
            ..
        } = bare
        else {
            panic!("expected a session create command");
        };
        assert!(create.profiles.is_empty());

        assert!(parse(&args(&["session", "create", "--prompt", "go"])).is_err());
        assert!(parse(&args(&["session", "create", "--engine", "fake"])).is_err());
    }

    #[test]
    fn session_attach_defaults_after_seq_to_zero() {
        let cmd = parse(&args(&["session", "attach", "s1"])).unwrap();
        let Cmd::Session {
            cmd:
                SessionCmd::Attach {
                    session,
                    after_seq,
                    bridge,
                    bridge_auto,
                },
            ..
        } = cmd
        else {
            panic!("expected a session attach command");
        };
        assert_eq!(session, "s1");
        assert_eq!(after_seq, 0);
        assert!(!bridge);
        assert!(!bridge_auto);

        let cmd = parse(&args(&[
            "session",
            "attach",
            "s1",
            "--after-seq",
            "17",
            "--bridge",
        ]))
        .unwrap();
        let Cmd::Session {
            cmd: SessionCmd::Attach {
                after_seq, bridge, ..
            },
            ..
        } = cmd
        else {
            panic!("expected a session attach command");
        };
        assert_eq!(after_seq, 17);
        assert!(bridge);

        assert!(parse(&args(&["session", "attach", "s1", "--after-seq", "x"])).is_err());
        assert!(parse(&args(&["session", "attach"])).is_err());
    }

    #[test]
    fn the_resume_cursor_advances_and_drops_replayed_seqs() {
        let frame = |sid: &str, seq| EventFrame {
            v: 1,
            sid: sid.to_owned(),
            seq,
            r#type: "log".to_owned(),
            data: Value::Null,
        };
        let mut cursor = 3;
        // Replays at or below the cursor are duplicates.
        assert!(!advance_cursor(&mut cursor, &frame("s1", 2), "s1"));
        assert!(!advance_cursor(&mut cursor, &frame("s1", 3), "s1"));
        assert_eq!(cursor, 3);
        // New events advance it one by one.
        assert!(advance_cursor(&mut cursor, &frame("s1", 4), "s1"));
        assert_eq!(cursor, 4);
        assert!(advance_cursor(&mut cursor, &frame("s1", 5), "s1"));
        assert_eq!(cursor, 5);
        // Another session's frame passes through without moving it.
        assert!(advance_cursor(&mut cursor, &frame("s2", 1), "s1"));
        assert_eq!(cursor, 5);
    }

    #[test]
    fn session_subcommands_take_positional_ids_and_a_shared_socket() {
        let cmd = parse(&args(&[
            "session",
            "kill",
            "s1",
            "--socket",
            "/tmp/ctx.sock",
        ]))
        .unwrap();
        let Cmd::Session {
            socket,
            cmd: SessionCmd::Kill { session },
        } = cmd
        else {
            panic!("expected a session kill command");
        };
        assert_eq!(socket, Some(PathBuf::from("/tmp/ctx.sock")));
        assert_eq!(session, "s1");

        let cmd = parse(&args(&["session", "send", "s1", "--text", "more"])).unwrap();
        let Cmd::Session {
            cmd: SessionCmd::Send(send),
            ..
        } = cmd
        else {
            panic!("expected a session send command");
        };
        assert_eq!(send.session, "s1");
        assert_eq!(send.text, "more");

        assert!(parse(&args(&["session", "send", "s1"])).is_err());
        assert!(parse(&args(&["session", "kill"])).is_err());
        assert!(parse(&args(&["session", "delete", "--socket", "/x"])).is_err());
        assert!(parse(&args(&["session", "wipe"])).is_err());
    }
}
