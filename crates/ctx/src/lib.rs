//! ctx runs coding-agent CLIs as engines inside sandboxes and exposes them
//! behind one normalized session and event API.

mod api;
pub mod server;

pub use ctx_image::config;
#[doc(hidden)]
pub use ctx_wire::base64;
#[doc(hidden)]
pub use ctx_wire::carry;
#[doc(hidden)]
pub mod egress {
    pub use ctx_sandbox::proxy;
    pub use ctx_wire::egress::*;
}
pub mod engine {
    #[doc(hidden)]
    pub use ctx_adapters::fake;
    pub use ctx_adapters::{antigravity, claude, codex, grok, opencode};
    pub use ctx_engine::*;
}
#[doc(hidden)]
pub use ctx_core::{bridge, fork, history, kits, profiles, remote, session, store};
#[doc(hidden)]
pub use ctx_harness as harness;
#[doc(hidden)]
pub use ctx_image as image;
#[doc(hidden)]
pub use ctx_sandbox as sandbox;
pub use ctx_wire::wire;

pub use api::{Ctx, CtxBuilder, CtxError, EventStream, Fork, ForkSpec, Session, SessionSpec};
