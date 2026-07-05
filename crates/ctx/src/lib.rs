//! ctx runs coding-agent CLIs as engines inside sandboxes and exposes them
//! behind one normalized session and event API.

pub mod engine;
pub mod server;
pub mod session;
#[doc(hidden)]
pub mod store;
pub mod wire;
