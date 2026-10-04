//! The ctx protocol surface: the JSONL wire vocabulary, the egress
//! policy grammar, carry framing, the input consume rule, wait
//! primitives, and the kit and profile types wire payloads embed.

pub mod base64;
pub mod carry;
pub mod consume;
pub mod egress;
pub mod kits;
pub mod profiles;
pub mod waits;
pub mod wire;
