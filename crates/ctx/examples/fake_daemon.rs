//! A hermetic daemon over a scripted engine: the wire server assembled
//! on an in-memory sandbox driver and the fake engine, serving the unix
//! socket and a WS listener, so client behavior across daemon death and
//! restart can be exercised without Docker or a real engine.
//!
//! Usage:
//!
//! ```text
//! fake_daemon --state-dir DIR --socket PATH --ws ADDR[:PORT] \
//!             [--adopt SID --container ID]
//! ```
//!
//! The turn script rides the `CTX_FAKE_SCRIPT` environment variable.
//! With `--adopt`, the named container is reported by sandbox discovery
//! for the given session, so startup reconciliation marks the stored
//! session orphaned and adopts it - the pickup `ctx serve
//! --reattach-all` performs after a restart.

use std::path::PathBuf;
use std::sync::{Arc, PoisonError};

use ctx::Ctx;
use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::{DeploymentScope, SandboxDriver, SandboxId, SandboxInfo};
use ctx::server::{Server, WsConfig};

#[path = "../tests/common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
#[expect(clippy::unwrap_used, reason = "test scaffolding unwraps on failure")]
mod common_driver;

use common_driver::FakeDriver;

struct Args {
    state_dir: PathBuf,
    socket: PathBuf,
    ws: String,
    adopt: Option<String>,
    container: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut state_dir = None;
    let mut socket = None;
    let mut ws = None;
    let mut adopt = None;
    let mut container = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--state-dir" => state_dir = Some(PathBuf::from(value("--state-dir")?)),
            "--socket" => socket = Some(PathBuf::from(value("--socket")?)),
            "--ws" => ws = Some(value("--ws")?),
            "--adopt" => adopt = Some(value("--adopt")?),
            "--container" => container = Some(value("--container")?),
            other => return Err(format!("unexpected argument {other:?}")),
        }
    }
    Ok(Args {
        state_dir: state_dir.ok_or("--state-dir is required")?,
        socket: socket.ok_or("--socket is required")?,
        ws: ws.ok_or("--ws is required")?,
        adopt,
        container,
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let script = std::env::var("CTX_FAKE_SCRIPT")
        .map_err(|_| "CTX_FAKE_SCRIPT must carry the turn script")?;
    let driver = Arc::new(FakeDriver::new());
    if let Some(sid) = &args.adopt {
        let container = args
            .container
            .as_deref()
            .ok_or("--adopt needs --container")?;
        let digest = DeploymentScope::resolve(&args.state_dir).digest;
        *driver
            .listing
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = vec![SandboxInfo {
            id: SandboxId::new(container),
            session: Some(sid.clone()),
            state_dir: Some(digest),
            mounts: Vec::new(),
            running: true,
        }];
    }
    let config = Config {
        state_dir: args.state_dir,
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(driver as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(script)))
        .build()
        .await?;
    let server = Server::with_core(&ctx);
    let orphans = ctx.manager().reconcile_orphans(&ctx.registry()).await?;
    for sid in &orphans {
        ctx.adopt_session(sid).await?;
    }
    let listener = server
        .bind_ws(WsConfig {
            bind: args.ws,
            external: false,
            trust_forwarded: false,
        })
        .await?;
    tokio::try_join!(server.serve_unix(&args.socket), listener.run())?;
    Ok(())
}
