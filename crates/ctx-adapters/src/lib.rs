//! The engine adapters ctx ships: claude, codex, opencode, grok, and
//! the fake engine test fixtures.

pub mod claude;
pub mod codex;
#[doc(hidden)]
pub mod fake;
pub mod grok;
#[cfg(test)]
mod login_rig;
pub mod opencode;
mod plant;
