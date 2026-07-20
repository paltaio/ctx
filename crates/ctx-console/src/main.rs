#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ctx::Ctx;
use ctx::config::Config;
use ctx::server::Server;
use ctx::wire::error_chain;
use ctx_console::{Kits, LoginPaths, Workspaces};

const USAGE: &str = "usage: ctx-console [--config PATH] [--listen ADDR] [--web-dir DIR] \
[--no-keepalive] [--keepalive-interval SECS]";

const DEFAULT_LISTEN: &str = "127.0.0.1:8787";

/// Default keepalive poll cadence, above the 5-minute usage cache window.
const DEFAULT_KEEPALIVE_INTERVAL_S: u64 = 600;

struct Args {
    config: Option<PathBuf>,
    listen: String,
    web_dir: Option<PathBuf>,
    keepalive: bool,
    keepalive_interval: u64,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("warn,ctx=info,ctx_console=info")
            }),
        )
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&args) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("ctx-console: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ctx-console: {}", error_chain(e.as_ref()));
            ExitCode::FAILURE
        }
    }
}

/// Fills each named slot from `--flag value` or `--flag=value` arguments,
/// rejecting unknown flags and duplicates.
fn parse(args: &[String]) -> Result<Args, String> {
    let mut config = None;
    let mut listen = None;
    let mut web_dir = None;
    let mut keepalive = true;
    let mut keepalive_interval = None;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_owned())),
            None => (arg.as_str(), None),
        };
        if flag == "--no-keepalive" {
            if inline.is_some() {
                return Err("--no-keepalive takes no value".to_owned());
            }
            keepalive = false;
            continue;
        }
        let slot = match flag {
            "--config" => &mut config,
            "--listen" => &mut listen,
            "--web-dir" => &mut web_dir,
            "--keepalive-interval" => &mut keepalive_interval,
            _ => return Err(format!("unknown argument {arg:?}")),
        };
        let value = match inline {
            Some(value) => value,
            None => rest.next().ok_or(format!("{flag} needs a value"))?.clone(),
        };
        if slot.replace(value).is_some() {
            return Err(format!("{flag} given twice"));
        }
    }
    let keepalive_interval = match keepalive_interval {
        Some(value) => value
            .parse()
            .map_err(|_| format!("--keepalive-interval must be seconds, got {value:?}"))?,
        None => DEFAULT_KEEPALIVE_INTERVAL_S,
    };
    Ok(Args {
        config: config.map(PathBuf::from),
        listen: listen.unwrap_or_else(|| DEFAULT_LISTEN.to_owned()),
        web_dir: web_dir.map(PathBuf::from),
        keepalive,
        keepalive_interval,
    })
}

fn default_state_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".local/state/ctx-console"))
        .ok_or_else(|| "HOME is not set; pass --config with a state_dir".to_owned())
}

/// Resolves the effective config: `--config` names a ctx config TOML;
/// without one the defaults apply. An empty `state_dir` either way is
/// filled with `~/.local/state/ctx-console`.
fn load_config(path: Option<&Path>) -> Result<Config, Box<dyn std::error::Error>> {
    let mut config = match path {
        Some(path) => Config::load(path)?,
        None => Config::default(),
    };
    if config.state_dir.as_os_str().is_empty() {
        config.state_dir = default_state_dir()?;
    }
    Ok(config)
}

#[tokio::main]
async fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let config = load_config(args.config.as_deref())?;
    let state_dir = config.state_dir.clone();
    let ctx = Ctx::builder().config(config).build().await?;
    // The same recovery pass `ctx serve` runs before accepting callers:
    // stored sessions without a live task get marked orphaned, so a send
    // adopts them instead of racing leftover engine processes.
    let orphans = ctx.manager().reconcile_orphans(&ctx.registry()).await?;
    for sid in &orphans {
        tracing::info!(sid, "session orphaned");
    }
    if args.keepalive {
        let interval = std::time::Duration::from_secs(args.keepalive_interval);
        tracing::info!(interval_s = args.keepalive_interval, "keepalive enabled");
        ctx_console::keepalive::spawn(ctx.clone(), state_dir.clone(), interval);
    }
    let server = Server::with_core(&ctx);
    let web_dir = args
        .web_dir
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("web/dist"));
    let workspaces = Workspaces::new(ctx.store(), state_dir.clone());
    let kits = Kits::new(state_dir.clone(), ctx.manager().registered_engines());
    let sweeper = kits.clone();
    let swept = tokio::task::spawn_blocking(move || sweeper.sweep_stages()).await?;
    if swept > 0 {
        tracing::info!(swept, "removed orphaned kit stage directories");
    }
    let app = ctx_console::router(
        server,
        LoginPaths::from_env(state_dir),
        workspaces,
        kits,
        &web_dir,
    );
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    tracing::info!(addr = %listener.local_addr()?, "ctx-console listening");
    axum::serve(listener, app).await?;
    Ok(())
}
