//! ctx-agent runs coding agents against model provider APIs, driven by
//! clients over a WebSocket or stdio JSONL protocol.

pub mod config;
pub mod protocol;
pub mod store;
pub mod token;
