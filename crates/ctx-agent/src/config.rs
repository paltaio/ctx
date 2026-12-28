//! The configuration file: location, validation, reload, command-line
//! overrides and provider key resolution.
//!
//! A missing default file is valid and yields the defaults; an explicit
//! `--config` must exist. A file error names the file, and a value error
//! names its dotted key path.

mod check;
mod read;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::net::{Ipv4Addr, SocketAddr};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use check::{
    HeaderError, UrlError, WsUrl, check_header, check_header_value, check_headers, check_http_url,
    check_ws_url, is_profile_name,
};

use crate::protocol::{Auth, Capabilities, Dialect, InlineProvider, Secret, header_names};

/// The smallest `limits.thread_stack_bytes`.
pub const MIN_THREAD_STACK_BYTES: u64 = 1 << 16;

/// Why a `listen.addr` or `--listen` value is refused.
pub const SOCKET_ADDR_EXPECTED: &str =
    "expected an IP socket address such as 127.0.0.1:7420 or [::1]:7420";

/// Which command reads the file. The supervisor also checks its
/// permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reader {
    /// `serve` and `stdio`.
    Supervisor,
    Update,
}

/// The config file's location and the command reading it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigFile {
    path: PathBuf,
    reader: Reader,
    pub(crate) explicit: bool,
}

impl ConfigFile {
    /// `--config` resolved against the working directory, else
    /// `/etc/ctx-agent/config.toml` for uid 0, else
    /// `$XDG_CONFIG_HOME/ctx-agent/config.toml` or
    /// `~/.config/ctx-agent/config.toml`.
    pub fn locate(flag: Option<&Path>, reader: Reader) -> Result<Self, ConfigError> {
        let (path, explicit) = match flag {
            Some(path) => (absolute("--config", path)?, true),
            None => (
                default_location(is_root(), |var| std::env::var_os(var), &DEFAULT_CONFIG)?,
                false,
            ),
        };
        Ok(Self {
            path,
            reader,
            explicit,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `<config_dir>`, which also holds the listener token.
    pub fn dir(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new("/"))
    }

    /// Reads and validates the whole file. A missing default file yields
    /// the defaults; a missing explicit `--config` fails.
    pub fn load(&self) -> Result<Config, ConfigError> {
        self.load_inner(!self.explicit)
    }

    /// Reads the file again and replaces `live` with its reload settings.
    /// Start settings in the new file are validated and otherwise ignored.
    /// On error `live` keeps the last good settings and the error is the
    /// warning to log.
    pub fn reload(&self, live: &mut Live) -> Result<(), ConfigError> {
        *live = self.load_inner(true)?.live;
        Ok(())
    }

    fn load_inner(&self, missing_ok: bool) -> Result<Config, ConfigError> {
        let text = match File::open(&self.path) {
            Ok(file) => self.read(file)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound && missing_ok => {
                return Ok(Config::default());
            }
            Err(source) => return Err(self.read_error(source)),
        };
        let table: toml::Table =
            toml::from_str(&text).map_err(|e| syntax_error(&self.path, &text, &e))?;
        read::config(table).map_err(|read::Invalid(e)| ConfigError::Invalid {
            file: self.path.clone(),
            key: e.0,
            reason: e.1,
        })
    }

    fn read(&self, mut file: File) -> Result<String, ConfigError> {
        if self.reader == Reader::Supervisor {
            let meta = file.metadata().map_err(|e| self.read_error(e))?;
            check_private(&self.path, &meta).map_err(ConfigError::Exposed)?;
        }
        let mut text = String::new();
        file.read_to_string(&mut text)
            .map_err(|e| self.read_error(e))?;
        Ok(text)
    }

    fn read_error(&self, source: io::Error) -> ConfigError {
        ConfigError::Read {
            file: self.path.clone(),
            source,
        }
    }
}

/// The whole file, split by when a changed value takes effect.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    pub start: Start,
    pub live: Live,
    pub update: Update,
}

/// Read at start; kept until the next start.
#[derive(Debug, Clone, PartialEq)]
pub struct Start {
    pub state_dir: Option<PathBuf>,
    /// Read by `serve` only.
    pub resume_on_start: bool,
    pub listen: Listen,
    pub connect: Connect,
    pub limits: Limits,
}

impl Default for Start {
    fn default() -> Self {
        Self {
            state_dir: None,
            resume_on_start: true,
            listen: Listen::default(),
            connect: Connect::default(),
            limits: Limits::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listen {
    pub enabled: bool,
    pub addr: SocketAddr,
    pub external: bool,
}

impl Default for Listen {
    fn default() -> Self {
        Self {
            enabled: true,
            addr: SocketAddr::from((Ipv4Addr::LOCALHOST, 7420)),
            external: false,
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
pub struct Connect {
    pub url: Option<WsUrl>,
    /// The hostname when absent.
    pub id: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub allow_http: bool,
}

impl fmt::Debug for Connect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connect")
            .field("url", &self.url)
            .field("id", &self.id)
            .field("headers", &header_names(&self.headers))
            .field("allow_http", &self.allow_http)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_connections: u32,
    pub max_workers: u32,
    pub max_live_workers: u32,
    pub worker_idle_s: u32,
    pub max_outstanding_requests: u32,
    pub max_queued_inputs: u32,
    pub max_frame_bytes: u64,
    pub outbound_queue_bytes: u64,
    pub turn_max_s: u32,
    pub max_steps_per_turn: u32,
    /// Derived from the state directory's filesystem at start when absent.
    pub max_store_bytes: Option<u64>,
    /// Derived from the host and the mode at start when absent.
    pub history_readers: Option<u32>,
    pub max_depth: u32,
    pub max_live_children: u32,
    pub max_tree_spawns: u32,
    /// Per session.
    pub max_event_turns_per_hour: u32,
    pub thread_stack_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_connections: 4,
            max_workers: 4,
            max_live_workers: 8,
            worker_idle_s: 60,
            max_outstanding_requests: 32,
            max_queued_inputs: 16,
            max_frame_bytes: 8 << 20,
            outbound_queue_bytes: 1 << 20,
            turn_max_s: 21_600,
            max_steps_per_turn: 1000,
            max_store_bytes: None,
            history_readers: None,
            max_depth: 3,
            max_live_children: 5,
            max_tree_spawns: 20,
            max_event_turns_per_hour: 12,
            thread_stack_bytes: 256 << 10,
        }
    }
}

/// Replaced by every successful reload.
#[derive(Debug, Clone, PartialEq)]
pub struct Live {
    /// Names a profile in `providers`.
    pub default_provider: Option<String>,
    /// `$HOME` when absent; its existence is checked when a request uses it.
    pub default_cwd: Option<PathBuf>,
    pub show_reasoning: bool,
    pub subagents: bool,
    pub cache_ttl: CacheTtl,
    pub retry: Retry,
    pub compaction: Compaction,
    pub providers: BTreeMap<String, Profile>,
}

impl Default for Live {
    fn default() -> Self {
        Self {
            default_provider: None,
            default_cwd: None,
            show_reasoning: true,
            subagents: false,
            cache_ttl: CacheTtl::FiveMinutes,
            retry: Retry::default(),
            compaction: Compaction::default(),
            providers: BTreeMap::new(),
        }
    }
}

/// The Anthropic prompt cache breakpoint lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retry {
    /// Attempts that reach the provider; 1 means no retry.
    pub max_attempts: u32,
    /// For one request, the time its responses stream aside.
    pub max_total_s: u32,
    /// The longest `retry-after` waited out.
    pub max_wait_s: u32,
}

impl Default for Retry {
    fn default() -> Self {
        Self {
            max_attempts: 10,
            max_total_s: 21_600,
            max_wait_s: 120,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compaction {
    /// 1 to 100.
    pub percent: u32,
    pub keep_recent_tokens: u64,
    #[serde(default = "default_keep_user_tokens")]
    pub keep_user_tokens: u64,
    pub keep_tool_results: u32,
}

fn default_keep_user_tokens() -> u64 {
    20_000
}

impl Default for Compaction {
    fn default() -> Self {
        Self {
            percent: 85,
            keep_recent_tokens: 20_000,
            keep_user_tokens: default_keep_user_tokens(),
            keep_tool_results: 5,
        }
    }
}

/// Read by `update` only. `url` is checked when `update` uses it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Update {
    pub url: Option<String>,
    pub allow_http: bool,
    /// Accepted and not used.
    pub public_key: Option<String>,
}

impl Update {
    /// The line `update` writes to stderr before it continues.
    pub fn public_key_warning(&self) -> Option<&'static str> {
        self.public_key
            .is_some()
            .then_some("warning: update.public_key is set; this version does not verify signatures")
    }
}

/// A provider profile from `[providers.<name>]`.
#[derive(Clone, PartialEq)]
pub struct Profile {
    pub dialect: Dialect,
    pub base_url: String,
    pub allow_http: bool,
    /// No auth header is sent when absent.
    pub key: Option<KeySource>,
    pub auth: Option<Auth>,
    pub headers: BTreeMap<String, String>,
    pub default_model: Option<String>,
    pub capabilities: Option<Capabilities>,
    pub models: BTreeMap<String, Capabilities>,
}

impl fmt::Debug for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Profile")
            .field("dialect", &self.dialect)
            .field("base_url", &self.base_url)
            .field("allow_http", &self.allow_http)
            .field("key", &self.key)
            .field("auth", &self.auth)
            .field("headers", &header_names(&self.headers))
            .field("default_model", &self.default_model)
            .field("capabilities", &self.capabilities)
            .field("models", &self.models)
            .finish()
    }
}

/// Where a profile's API key comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeySource {
    Literal(Secret),
    /// A variable in the supervisor's environment.
    Env(String),
    /// The first line of a file only the process uid can read.
    File(PathBuf),
}

impl Profile {
    /// Resolves the key, reading the environment or the key file now, and
    /// returns the provider with the key in place.
    pub fn resolve(&self, name: &str) -> Result<InlineProvider, KeyError> {
        self.resolve_with(name, |var| std::env::var_os(var))
    }

    fn resolve_with(
        &self,
        name: &str,
        env: impl FnOnce(&str) -> Option<OsString>,
    ) -> Result<InlineProvider, KeyError> {
        let api_key = match &self.key {
            None => None,
            Some(KeySource::Literal(key)) => Some(Ok(key.clone())),
            Some(KeySource::Env(var)) => Some(env_key(var, env(var)).map(Secret::new)),
            Some(KeySource::File(file)) => Some(file_key(file).map(Secret::new)),
        }
        .transpose()
        .map_err(|kind| KeyError {
            profile: name.to_owned(),
            kind,
        })?;
        Ok(InlineProvider {
            dialect: self.dialect,
            base_url: self.base_url.clone(),
            allow_http: self.allow_http,
            api_key,
            auth: self.auth,
            headers: self.headers.clone(),
            default_model: self.default_model.clone(),
            capabilities: self.capabilities.clone(),
            models: self.models.clone(),
        })
    }
}

fn env_key(var: &str, value: Option<OsString>) -> Result<String, KeyErrorKind> {
    let var = || var.to_owned();
    let value = value.ok_or_else(|| KeyErrorKind::EnvUnset { var: var() })?;
    let value = value
        .into_string()
        .map_err(|_| KeyErrorKind::EnvNotUtf8 { var: var() })?;
    if value.is_empty() {
        return Err(KeyErrorKind::EnvEmpty { var: var() });
    }
    Ok(value)
}

/// The text before the first `\n`, without one trailing `\r`.
fn file_key(file: &Path) -> Result<String, KeyErrorKind> {
    let read = |error| KeyErrorKind::FileRead {
        file: file.to_owned(),
        error,
    };
    let mut f = File::open(file).map_err(read)?;
    check_private(file, &f.metadata().map_err(read)?).map_err(KeyErrorKind::FileExposed)?;
    let mut text = String::new();
    f.read_to_string(&mut text).map_err(read)?;
    let line = text
        .split_once('\n')
        .map_or(text.as_str(), |(line, _)| line);
    let key = line.strip_suffix('\r').unwrap_or(line);
    if key.is_empty() {
        return Err(KeyErrorKind::FileEmpty {
            file: file.to_owned(),
        });
    }
    Ok(key.to_owned())
}

/// A profile key that did not resolve. The message never carries the key.
#[derive(Debug)]
pub struct KeyError {
    pub profile: String,
    pub kind: KeyErrorKind,
}

#[derive(Debug)]
pub enum KeyErrorKind {
    EnvUnset { var: String },
    EnvEmpty { var: String },
    EnvNotUtf8 { var: String },
    FileRead { file: PathBuf, error: io::Error },
    FileEmpty { file: PathBuf },
    FileExposed(Exposed),
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "profile {}: ", self.profile)?;
        match &self.kind {
            KeyErrorKind::EnvUnset { var } => write!(f, "environment variable {var} is not set"),
            KeyErrorKind::EnvEmpty { var } => write!(f, "environment variable {var} is empty"),
            KeyErrorKind::EnvNotUtf8 { var } => {
                write!(f, "environment variable {var} is not valid UTF-8")
            }
            KeyErrorKind::FileRead { file, error } => {
                write!(f, "cannot read key file {}: {error}", file.display())
            }
            KeyErrorKind::FileEmpty { file } => {
                write!(f, "key file {} is empty", file.display())
            }
            KeyErrorKind::FileExposed(exposed) => write!(f, "{exposed}"),
        }
    }
}

impl std::error::Error for KeyError {}

/// The `serve` listener flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ListenFlags {
    /// None given: the file decides.
    #[default]
    Keep,
    /// `--listen-external` alone: sets `listen.external`.
    External,
    /// `--no-listen`: turns the listener off.
    Off,
    /// `--listen`: sets the address and turns the listener on, whatever
    /// `listen.enabled` says.
    On { addr: SocketAddr, external: bool },
}

/// The `serve` flags that override the file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ServeFlags<'a> {
    pub listen: ListenFlags,
    pub connect: Option<&'a str>,
}

impl Start {
    /// Applies the `serve` flags over the file, then checks that the
    /// listener address is allowed and that something is served.
    pub fn apply_serve_flags(&mut self, flags: ServeFlags<'_>) -> Result<(), ConfigError> {
        match flags.listen {
            ListenFlags::Keep => {}
            ListenFlags::External => self.listen.external = true,
            ListenFlags::Off => self.listen.enabled = false,
            ListenFlags::On { addr, external } => {
                self.listen.addr = addr;
                self.listen.enabled = true;
                self.listen.external |= external;
            }
        }
        if let Some(url) = flags.connect {
            let url =
                check_ws_url(url, self.connect.allow_http).map_err(|e| ConfigError::Flag {
                    flag: "--connect",
                    reason: e.to_string(),
                })?;
            self.connect.url = Some(url);
        }
        if self.listen.enabled && !self.listen.addr.ip().is_loopback() && !self.listen.external {
            return Err(ConfigError::NotLoopback(self.listen.addr));
        }
        if !self.listen.enabled && self.connect.url.is_none() {
            return Err(ConfigError::NothingToServe);
        }
        Ok(())
    }

    /// `--state-dir` resolved against the working directory, else
    /// `state_dir`, else `/var/lib/ctx-agent` for uid 0, else
    /// `$XDG_STATE_HOME/ctx-agent` or `~/.local/state/ctx-agent`.
    pub fn state_dir(&self, flag: Option<&Path>) -> Result<PathBuf, ConfigError> {
        match (flag, &self.state_dir) {
            (Some(path), _) => absolute("--state-dir", path),
            (None, Some(path)) => Ok(path.clone()),
            (None, None) => {
                default_location(is_root(), |var| std::env::var_os(var), &DEFAULT_STATE)
            }
        }
    }
}

struct Defaults {
    root: &'static str,
    xdg_var: &'static str,
    home_relative: &'static str,
    leaf: &'static str,
    flag: &'static str,
}

const DEFAULT_CONFIG: Defaults = Defaults {
    root: "/etc/ctx-agent/config.toml",
    xdg_var: "XDG_CONFIG_HOME",
    home_relative: ".config",
    leaf: "ctx-agent/config.toml",
    flag: "--config",
};

const DEFAULT_STATE: Defaults = Defaults {
    root: "/var/lib/ctx-agent",
    xdg_var: "XDG_STATE_HOME",
    home_relative: ".local/state",
    leaf: "ctx-agent",
    flag: "--state-dir",
};

/// An XDG base directory that is unset, empty or relative is ignored.
fn default_location(
    root: bool,
    var: impl Fn(&str) -> Option<OsString>,
    defaults: &Defaults,
) -> Result<PathBuf, ConfigError> {
    if root {
        return Ok(PathBuf::from(defaults.root));
    }
    let absolute = |name| var(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = absolute(defaults.xdg_var)
        .or_else(|| absolute("HOME").map(|home| home.join(defaults.home_relative)))
        .ok_or(ConfigError::NoHome {
            flag: defaults.flag,
        })?;
    Ok(base.join(defaults.leaf))
}

fn absolute(flag: &'static str, path: &Path) -> Result<PathBuf, ConfigError> {
    std::path::absolute(path).map_err(|e| ConfigError::Flag {
        flag,
        reason: e.to_string(),
    })
}

fn is_root() -> bool {
    nix::unistd::geteuid().is_root()
}

/// A file with a group or other permission bit set, or owned by a uid other
/// than the process's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exposed {
    pub file: PathBuf,
    pub problem: Exposure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exposure {
    /// The permission bits, with some group or other bit set.
    Mode(u32),
    Owner {
        owner: u32,
        uid: u32,
    },
}

impl fmt::Display for Exposed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let file = self.file.display();
        match self.problem {
            Exposure::Mode(mode) => write!(
                f,
                "{file} has mode {mode:04o}, open to group or other users; run chmod 600 {file}"
            ),
            Exposure::Owner { owner, uid } => write!(
                f,
                "{file} is owned by uid {owner}, not uid {uid} that ctx-agent runs as; \
                 chown it to uid {uid} and run chmod 600 {file}"
            ),
        }
    }
}

impl std::error::Error for Exposed {}

/// Refuses a file with any group or other permission bit, or an owner other
/// than the effective uid.
pub(crate) fn check_private(file: &Path, meta: &fs::Metadata) -> Result<(), Exposed> {
    let uid = nix::unistd::geteuid().as_raw();
    match exposure(meta.mode(), meta.uid(), uid) {
        Some(problem) => Err(Exposed {
            file: file.to_owned(),
            problem,
        }),
        None => Ok(()),
    }
}

fn exposure(mode: u32, owner: u32, uid: u32) -> Option<Exposure> {
    let mode = mode & 0o7777;
    if mode & 0o077 != 0 {
        Some(Exposure::Mode(mode))
    } else if owner != uid {
        Some(Exposure::Owner { owner, uid })
    } else {
        None
    }
}

/// A start failure (exit 2), or on reload the warning to log.
#[derive(Debug)]
pub enum ConfigError {
    Read {
        file: PathBuf,
        source: io::Error,
    },
    Syntax {
        file: PathBuf,
        line: usize,
        column: usize,
        message: String,
    },
    /// A key that is unknown or fails its check, by dotted path.
    Invalid {
        file: PathBuf,
        key: String,
        reason: String,
    },
    Exposed(Exposed),
    /// No `--config` or `--state-dir`, and no usable `HOME`.
    NoHome {
        flag: &'static str,
    },
    Flag {
        flag: &'static str,
        reason: String,
    },
    /// The listener would bind a non-loopback address without
    /// `listen.external`.
    NotLoopback(SocketAddr),
    /// `serve` with the listener off and no connect URL.
    NothingToServe,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { file, source } => write!(f, "cannot read {}: {source}", file.display()),
            Self::Syntax {
                file,
                line,
                column,
                message,
            } => write!(
                f,
                "{}: line {line}, column {column}: {message}",
                file.display()
            ),
            Self::Invalid { file, key, reason } => {
                write!(f, "{}: {key}: {reason}", file.display())
            }
            Self::Exposed(exposed) => write!(f, "{exposed}"),
            Self::NoHome { flag } => write!(f, "HOME is not an absolute path; pass {flag}"),
            Self::Flag { flag, reason } => write!(f, "{flag}: {reason}"),
            Self::NotLoopback(addr) => write!(
                f,
                "listen address {addr} is not loopback; pass --listen-external or set \
                 listen.external = true"
            ),
            Self::NothingToServe => {
                f.write_str("the listener is off and no connect URL is set; enable one of them")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// One line, so a reload warning fits one log line.
fn syntax_error(file: &Path, text: &str, error: &toml::de::Error) -> ConfigError {
    let start = error.span().map_or(0, |span| span.start).min(text.len());
    let before = text.get(..start).unwrap_or(text);
    let line_start = before.rfind('\n').map_or(0, |i| i + 1);
    ConfigError::Syntax {
        file: file.to_owned(),
        line: before.matches('\n').count() + 1,
        column: before[line_start..].chars().count() + 1,
        message: error.message().trim_end().replace('\n', "; "),
    }
}

#[cfg(test)]
mod tests;
