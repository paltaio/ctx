//! ctx runs coding-agent CLIs as engines inside sandboxes and exposes them
//! behind one normalized session and event API.

pub(crate) mod egress;
pub mod engine;
#[doc(hidden)]
pub mod harness;
#[doc(hidden)]
pub mod sandbox;
pub mod server;
#[doc(hidden)]
pub mod session;
#[doc(hidden)]
pub mod store;
pub mod wire;
