//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

mod base64;
pub mod config;
pub mod input;
pub mod internal;
pub mod log;
pub mod protocol;
pub mod store;
pub mod token;
pub mod tools;
pub mod transport;
pub mod worker;

/// The build string sent in the `hello` response and in `agent.hello`.
pub const BUILD: &str = concat!(
    "ctx-agent ",
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("CTX_AGENT_TARGET"),
    ")"
);
