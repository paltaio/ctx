//! The engine adapters ctx ships: claude, codex, opencode, grok, and
//! the fake engine test fixtures.

mod acp;
pub mod claude;
pub mod codex;
mod codex_text;
#[doc(hidden)]
pub mod fake;
pub mod grok;
mod helpers;
#[cfg(test)]
mod login_rig;
pub mod opencode;
mod plant;
