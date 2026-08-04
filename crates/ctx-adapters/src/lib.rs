//! The engine adapters ctx ships: claude, codex, opencode, and the
//! fake engine test fixtures.

pub mod claude;
pub mod codex;
#[doc(hidden)]
pub mod fake;
#[cfg(test)]
mod login_rig;
pub mod opencode;
mod plant;
