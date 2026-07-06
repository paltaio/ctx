//! Configuration: the structs a [`Ctx`](crate::Ctx) is built from, and the
//! TOML file the binary reads into the same shape.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::wire::{Caps, Policies};

/// A failure to read or parse a config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {}", path.display())]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid config in {}", path.display())]
    Parse {
        path: PathBuf,
        #[source]
        source: Box<toml::de::Error>,
    },
}

/// Everything a [`Ctx`](crate::Ctx) is assembled from. The binary reads the
/// same shape from TOML (`--config`, default `<state>/config.toml`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// The state directory sessions, profiles, and the image context live
    /// under. Must be set; the binary fills in `~/.local/state/ctx` when
    /// neither flag nor file names one.
    pub state_dir: PathBuf,
    /// Sandbox container settings.
    pub sandbox: SandboxConfig,
    /// Per-engine settings, keyed by engine id.
    pub engines: BTreeMap<String, EngineConfig>,
    /// Session defaults, overridable per create.
    pub defaults: SessionDefaults,
    /// Egress settings.
    pub egress: EgressConfig,
}

impl Config {
    /// Reads a config file. A file that does not exist yields the
    /// defaults; a leading `~` in `state_dir` is expanded against `HOME`.
    ///
    /// # Errors
    ///
    /// Returns an error when the file exists but cannot be read or parsed.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => {
                return Err(ConfigError::Read {
                    path: path.to_owned(),
                    source: e,
                });
            }
        };
        let mut config: Self = toml::from_str(&text).map_err(|e| ConfigError::Parse {
            path: path.to_owned(),
            source: Box::new(e),
        })?;
        config.state_dir = expand_home(config.state_dir);
        Ok(config)
    }
}

/// Sandbox container settings (`[sandbox]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SandboxConfig {
    /// The Docker endpoint; empty means `DOCKER_HOST` or the local
    /// rootless socket.
    pub docker_host: String,
    /// The image session containers run.
    pub image: String,
    /// Container memory limit in MiB.
    pub memory_mb: u32,
    /// Container pid limit.
    pub pids: u32,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            docker_host: String::new(),
            image: crate::image::DEFAULT_TAG.to_owned(),
            memory_mb: 2048,
            pids: 512,
        }
    }
}

/// One engine's settings (`[engines.<id>]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// The model used when a create or spawn names none.
    pub default_model: Option<String>,
    /// The engine binary version, overriding the built-in pin. Resolved
    /// once at session creation and recorded in the session's meta.
    pub version: Option<String>,
    /// Model string to context-window size in tokens, matched exactly;
    /// unmatched names fall back to the engine's built-in rule.
    pub windows: BTreeMap<String, u64>,
}

/// Session defaults (`[defaults]`), applied when a
/// [`SessionSpec`](crate::SessionSpec) leaves caps or policies unset. The
/// cap and policy fields sit flat in the table, as in
/// `max_depth = 3` and `question = { block_s = 120 }`. Unknown keys in
/// `[defaults]` are ignored: the flattened fields preclude
/// `deny_unknown_fields`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionDefaults {
    /// Default session caps.
    #[serde(flatten)]
    pub caps: Caps,
    /// Default session policies.
    #[serde(flatten)]
    pub policies: Policies,
}

/// Egress settings (`[egress]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EgressConfig {
    /// Bare hosts added to every session's egress allowlist, alongside the
    /// engines' provider domains and each session's `egress_extra`.
    pub extra_allow: Vec<String>,
}

/// Expands a leading `~` component against `HOME`; paths without one (or
/// with `HOME` unset) pass through unchanged.
fn expand_home(path: PathBuf) -> PathBuf {
    let Ok(rest) = path.strip_prefix("~") else {
        return path;
    };
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(rest),
        None => path,
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;
    use crate::wire::{ContextBudget, ContextBudgetPolicy, RateLimitAction, RateLimitPolicy};

    #[test]
    fn the_full_config_shape_parses() {
        let config: Config = toml::from_str(
            r#"
            state_dir = "/var/lib/ctx"

            [sandbox]
            docker_host = ""
            image = "ctx-sandbox:latest"
            memory_mb = 4096
            pids = 256

            [engines.claude]
            default_model = "opus"
            version = "2.1.201"
            windows = { "claude-opus-4-6" = 300000 }
            [engines.codex]
            default_model = "gpt-5.5"

            [defaults]
            max_depth = 2
            max_live_agents = 5
            max_total_spawns = 20
            max_budget_usd = 1.5
            question = { block_s = 60 }
            rate_limit = "wait"
            context_budget = { ceiling = 0.4 }

            [egress]
            extra_allow = ["example.com"]
            "#,
        )
        .unwrap();
        assert_eq!(config.state_dir, PathBuf::from("/var/lib/ctx"));
        assert_eq!(config.sandbox.memory_mb, 4096);
        assert_eq!(config.sandbox.pids, 256);
        assert_eq!(
            config.engines["claude"].default_model.as_deref(),
            Some("opus")
        );
        assert_eq!(config.engines["claude"].version.as_deref(), Some("2.1.201"));
        assert_eq!(config.engines["claude"].windows["claude-opus-4-6"], 300_000);
        assert_eq!(config.engines["codex"].version, None);
        assert!(config.engines["codex"].windows.is_empty());
        assert_eq!(config.defaults.caps.max_depth, 2);
        assert_eq!(config.defaults.caps.max_budget_usd, Some(1.5));
        assert_eq!(
            config.defaults.policies.question.as_ref().unwrap().block_s,
            60
        );
        assert_eq!(
            config.defaults.policies.rate_limit,
            Some(RateLimitPolicy::All(RateLimitAction::Wait))
        );
        assert_eq!(
            config.defaults.policies.context_budget,
            Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 0.4,
                ..ContextBudget::default()
            })),
            "a partial map keeps the defaults for unset fields"
        );
        assert_eq!(config.egress.extra_allow, vec!["example.com".to_owned()]);

        let off: Config = toml::from_str("[defaults]\ncontext_budget = \"off\"").unwrap();
        assert_eq!(
            off.defaults.policies.context_budget,
            Some(ContextBudgetPolicy::Off)
        );
    }

    #[test]
    fn an_empty_config_is_all_defaults() {
        let config: Config = toml::from_str("").unwrap();
        assert!(config.state_dir.as_os_str().is_empty());
        assert_eq!(config.sandbox.image, crate::image::DEFAULT_TAG);
        assert_eq!(config.sandbox.memory_mb, 2048);
        assert_eq!(config.defaults.caps.max_depth, 3);
        assert_eq!(config.defaults.policies.tool_timeout_s, 120);
        assert!(config.engines.is_empty());
        assert!(config.egress.extra_allow.is_empty());
    }

    #[test]
    fn an_unknown_key_is_an_error() {
        for text in [
            "state_dri = \"/var/lib/ctx\"",
            "[sandbox]\nimge = \"x\"",
            "[engines.claude]\ndefault_mdoel = \"opus\"",
            "[egress]\nextra_alow = []",
        ] {
            assert!(toml::from_str::<Config>(text).is_err(), "accepted {text:?}");
        }
    }

    #[test]
    fn a_missing_file_loads_as_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::load(&dir.path().join("config.toml")).unwrap();
        assert!(config.state_dir.as_os_str().is_empty());
    }
}
