//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod base64;
pub mod config;
mod hex;
mod history;
pub mod input;
pub mod internal;
pub mod log;
mod prompt;
pub mod protocol;
pub mod provider;
pub mod store;
pub mod supervisor;
mod tls;
pub mod token;
pub mod tools;
pub mod transport;
pub mod update;
pub mod worker;

pub use tls::ClockBehind;

/// Until it execs, a child forked by a test holds every lock file open in
/// the test process. Tests that fork hold this exclusively while they
/// spawn; tests that expect a lock to be free hold it shared.
#[cfg(test)]
pub(crate) static FORKS: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// This build's version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The target triple this binary was built for.
pub const TARGET: &str = env!("CTX_AGENT_TARGET");

/// The line `ctx-agent version` prints when its version is `version`:
/// `ctx-agent <version> <target>` and a newline.
pub fn version_line(version: impl std::fmt::Display) -> String {
    format!("ctx-agent {version} {TARGET}\n")
}

/// The build string sent in the `hello` response and in `agent.hello`.
pub const BUILD: &str = concat!(
    "ctx-agent ",
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("CTX_AGENT_TARGET"),
    ")"
);
