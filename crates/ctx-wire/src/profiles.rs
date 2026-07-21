//! The profile type wire payloads embed.

use serde::{Deserialize, Serialize};

/// How a profile authenticates its engine: `oauth` through credential
/// files in the mounted profile directory, `env` through the profile
/// env map alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileKind {
    #[default]
    Oauth,
    Env,
}
