//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

pub mod config;
pub mod protocol;
pub mod store;
pub mod token;
pub mod transport;

/// The build string sent in the `hello` response and in `agent.hello`.
pub const BUILD: &str = concat!(
    "ctx-agent ",
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("CTX_AGENT_TARGET"),
    ")"
);
