//! ctx runs coding-agent CLIs as engines inside sandboxes and exposes them
//! behind one normalized session and event API.

mod api;
#[doc(hidden)]
pub mod carry;
pub mod config;
#[doc(hidden)]
pub mod egress;
pub mod engine;
#[doc(hidden)]
pub mod harness;
#[doc(hidden)]
pub mod image;
#[doc(hidden)]
pub mod kits;
#[doc(hidden)]
pub mod profiles;
#[doc(hidden)]
pub mod sandbox;
pub mod server;
#[doc(hidden)]
pub mod session;
#[doc(hidden)]
pub mod store;
mod waits;
pub mod wire;

pub use api::{Ctx, CtxBuilder, CtxError, EventStream, Session, SessionSpec};
