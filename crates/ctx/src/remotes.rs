//! Named remotes: the client-side file at
//! `$XDG_CONFIG_HOME/ctx/remotes.toml` mapping names to daemon WS urls
//! and keys, and the resolver that turns a selection (flag, env, or
//! the file's default) into the target a client command talks to.
//!
//! The file is the only place a key secret may land. Everything this
//! module returns for display - list rows, errors, Debug output -
//! carries at most the hint, `ctx_` plus the secret's first 8 hex
//! characters.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const REMOTES_FILE: &str = "remotes.toml";

/// The token prefix, shared by the secret and its hint.
const TOKEN_PREFIX: &str = "ctx_";

/// Secret hex characters in a full token.
const TOKEN_HEX: usize = 64;

/// Secret hex characters a hint reveals.
const HINT_HEX: usize = 8;

/// A failure in a remotes-file operation or in target resolution. No
/// variant carries key material.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RemotesError {
    #[error("no config directory: set XDG_CONFIG_HOME or HOME")]
    NoConfigDir,
    #[error("{} is group- or world-readable (mode {mode:03o}); chmod 600 it", path.display())]
    Insecure { path: PathBuf, mode: u32 },
    #[error("invalid remote name {name:?}")]
    InvalidName { name: String },
    #[error("invalid remote url {url:?}: expected ws:// or wss://")]
    InvalidUrl { url: String },
    #[error("the key is not a ctx token (ctx_ plus 64 lowercase hex characters)")]
    InvalidKey,
    #[error("unknown remote {name:?}")]
    Unknown { name: String },
    #[error("default remote {name:?} is not configured")]
    UnknownDefault { name: String },
    #[error("CTX_REMOTE_URL and CTX_REMOTE_KEY must be set together")]
    EnvPairIncomplete,
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid toml in {}: {detail}", path.display())]
    Parse { path: PathBuf, detail: String },
    #[error("cannot render {}", path.display())]
    Render {
        path: PathBuf,
        #[source]
        source: toml::ser::Error,
    },
}

fn io_err(path: &Path, source: io::Error) -> RemotesError {
    RemotesError::Io {
        path: path.to_owned(),
        source,
    }
}

/// A remote's secret token. It serializes into the remotes file and
/// travels to the wire hello; Debug prints a stand-in so the secret
/// can never ride a log line or a panic message.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct RemoteKey(String);

impl RemoteKey {
    /// Accepts the token shape only - `ctx_` plus 64 lowercase hex
    /// characters - so hints are always well-formed and a rejection
    /// never needs to echo the value.
    pub(crate) fn parse(raw: &str) -> Result<Self, RemotesError> {
        let hex = raw
            .strip_prefix(TOKEN_PREFIX)
            .ok_or(RemotesError::InvalidKey)?;
        let lower_hex = |c: char| c.is_ascii_hexdigit() && !c.is_ascii_uppercase();
        if hex.len() != TOKEN_HEX || !hex.chars().all(lower_hex) {
            return Err(RemotesError::InvalidKey);
        }
        Ok(Self(raw.to_owned()))
    }

    /// `ctx_` plus the secret's first 8 hex characters. A hand-edited
    /// file may hold a shorter value; the hint is then what exists.
    pub(crate) fn hint(&self) -> String {
        self.0.chars().take(TOKEN_PREFIX.len() + HINT_HEX).collect()
    }

    /// The raw token. It rides the wire hello and must reach nothing
    /// else.
    pub(crate) fn secret(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RemoteKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RemoteKey").field(&"<secret>").finish()
    }
}

/// The file shape: a top-level `default` naming a remote, and one
/// `[remotes.<name>]` table per remote.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RemotesFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default: Option<String>,
    #[serde(default)]
    remotes: BTreeMap<String, RemoteEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoteEntry {
    url: String,
    key: RemoteKey,
}

/// One remote as `remote list` shows it: the hint stands in for the
/// key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListRow {
    pub(crate) name: String,
    pub(crate) url: String,
    pub(crate) hint: String,
    pub(crate) is_default: bool,
}

/// What a client command talks to: the local unix socket, or a remote
/// daemon's WS endpoint with its key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Target {
    Local,
    Remote { url: String, key: RemoteKey },
}

/// The remote-selection environment: `CTX_REMOTE_URL` and
/// `CTX_REMOTE_KEY` form an ad-hoc remote needing no file, and
/// `CTX_REMOTE` names a configured one. Deliberately without a Debug
/// impl: the key value has nowhere to leak from.
#[derive(Default)]
pub(crate) struct EnvSelection {
    pub(crate) url: Option<String>,
    pub(crate) key: Option<String>,
    pub(crate) name: Option<String>,
}

impl EnvSelection {
    pub(crate) fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        Self {
            url: var("CTX_REMOTE_URL"),
            key: var("CTX_REMOTE_KEY"),
            name: var("CTX_REMOTE"),
        }
    }
}

/// The remotes file's place: `$XDG_CONFIG_HOME/ctx/remotes.toml`, with
/// the usual `~/.config` stand-in when `XDG_CONFIG_HOME` is unset or
/// empty.
pub(crate) fn config_path() -> Result<PathBuf, RemotesError> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("XDG_CONFIG_HOME") {
        return Ok(PathBuf::from(dir).join("ctx").join(REMOTES_FILE));
    }
    var("HOME")
        .map(|home| PathBuf::from(home).join(".config/ctx").join(REMOTES_FILE))
        .ok_or(RemotesError::NoConfigDir)
}

/// Adds or updates a remote, last write wins on an existing name.
pub(crate) fn add(path: &Path, name: &str, url: &str, key: &str) -> Result<(), RemotesError> {
    if !ctx::sandbox::valid_name(name) {
        return Err(RemotesError::InvalidName {
            name: name.to_owned(),
        });
    }
    check_url(url)?;
    let key = RemoteKey::parse(key)?;
    let mut file = load(path)?;
    file.remotes.insert(
        name.to_owned(),
        RemoteEntry {
            url: url.to_owned(),
            key,
        },
    );
    save(path, &file)
}

/// Every remote in name order, the default marked.
pub(crate) fn list(path: &Path) -> Result<Vec<ListRow>, RemotesError> {
    let file = load(path)?;
    Ok(file
        .remotes
        .iter()
        .map(|(name, entry)| ListRow {
            name: name.clone(),
            url: entry.url.clone(),
            hint: entry.key.hint(),
            is_default: file.default.as_deref() == Some(name),
        })
        .collect())
}

/// Removes a remote; removing the default clears it.
pub(crate) fn remove(path: &Path, name: &str) -> Result<(), RemotesError> {
    let mut file = load(path)?;
    if file.remotes.remove(name).is_none() {
        return Err(RemotesError::Unknown {
            name: name.to_owned(),
        });
    }
    if file.default.as_deref() == Some(name) {
        file.default = None;
    }
    save(path, &file)
}

/// Marks a configured remote as the default.
pub(crate) fn set_default(path: &Path, name: &str) -> Result<(), RemotesError> {
    let mut file = load(path)?;
    if !file.remotes.contains_key(name) {
        return Err(RemotesError::Unknown {
            name: name.to_owned(),
        });
    }
    file.default = Some(name.to_owned());
    save(path, &file)
}

/// Resolves the target a client command talks to. Precedence, highest
/// first: the `-r`/`--remote` flag; the `CTX_REMOTE_URL` +
/// `CTX_REMOTE_KEY` pair; `CTX_REMOTE` naming a configured remote; the
/// file's `default`. With none of these the target is the local unix
/// socket.
pub(crate) fn resolve(
    flag: Option<&str>,
    env: &EnvSelection,
    path: &Path,
) -> Result<Target, RemotesError> {
    if let Some(name) = flag {
        let file = load(path)?;
        return named(&file, name);
    }
    if env.url.is_some() || env.key.is_some() {
        let (Some(url), Some(key)) = (&env.url, &env.key) else {
            return Err(RemotesError::EnvPairIncomplete);
        };
        check_url(url)?;
        return Ok(Target::Remote {
            url: url.clone(),
            key: RemoteKey::parse(key)?,
        });
    }
    if let Some(name) = &env.name {
        let file = load(path)?;
        return named(&file, name);
    }
    let file = load(path)?;
    match &file.default {
        Some(name) => match file.remotes.get(name) {
            Some(entry) => Ok(Target::Remote {
                url: entry.url.clone(),
                key: entry.key.clone(),
            }),
            None => Err(RemotesError::UnknownDefault { name: name.clone() }),
        },
        None => Ok(Target::Local),
    }
}

fn named(file: &RemotesFile, name: &str) -> Result<Target, RemotesError> {
    match file.remotes.get(name) {
        Some(entry) => Ok(Target::Remote {
            url: entry.url.clone(),
            key: entry.key.clone(),
        }),
        None => Err(RemotesError::Unknown {
            name: name.to_owned(),
        }),
    }
}

fn check_url(url: &str) -> Result<(), RemotesError> {
    let rest = url
        .strip_prefix("ws://")
        .or_else(|| url.strip_prefix("wss://"));
    if rest.is_none_or(str::is_empty) {
        return Err(RemotesError::InvalidUrl {
            url: url.to_owned(),
        });
    }
    Ok(())
}

/// Loads the file; a missing file is an empty set. The permission
/// check runs before the read: a file another user can read has
/// already leaked, and every operation must refuse it by name.
fn load(path: &Path) -> Result<RemotesFile, RemotesError> {
    let mode = match fs::metadata(path) {
        Ok(meta) => meta.permissions().mode() & 0o777,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(RemotesFile::default()),
        Err(e) => return Err(io_err(path, e)),
    };
    if mode & 0o077 != 0 {
        return Err(RemotesError::Insecure {
            path: path.to_owned(),
            mode,
        });
    }
    let text = fs::read_to_string(path).map_err(|e| io_err(path, e))?;
    toml::from_str(&text).map_err(|e| RemotesError::Parse {
        path: path.to_owned(),
        detail: parse_detail(&text, &e),
    })
}

/// Rewrites the whole file, mode 0600, published by atomic rename so a
/// crash never leaves a partial file under its name.
fn save(path: &Path, file: &RemotesFile) -> Result<(), RemotesError> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(dir).map_err(|e| io_err(dir, e))?;
    let text = toml::to_string_pretty(file).map_err(|e| RemotesError::Render {
        path: path.to_owned(),
        source: e,
    })?;
    let tmp = tmp_path(path);
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| io_err(&tmp, e))?;
    // The open mode applies only on creation; a tmp file left by a
    // crashed write keeps its old permissions, so clamp before the
    // keys land.
    out.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|e| io_err(&tmp, e))?;
    out.write_all(text.as_bytes())
        .map_err(|e| io_err(&tmp, e))?;
    // Synced before the rename so the rename can never publish a
    // partial file under the remotes name.
    out.sync_data().map_err(|e| io_err(&tmp, e))?;
    drop(out);
    fs::rename(&tmp, path).map_err(|e| io_err(path, e))
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map_or_else(
        || std::ffi::OsString::from(REMOTES_FILE),
        std::ffi::OsStr::to_os_string,
    );
    name.push(".tmp");
    path.with_file_name(name)
}

/// Renders a toml failure without quoting the source text (the error's
/// own `Display` embeds the offending line, and this file holds key
/// secrets): the parser's message with any datum stripped, positioned
/// by line and column when it reports a span.
fn parse_detail(text: &str, e: &toml::de::Error) -> String {
    let message = sanitize_toml_message(e.message());
    let Some(span) = e.span() else {
        return message;
    };
    let mut start = span.start.min(text.len());
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let prefix = &text[..start];
    let line = prefix.matches('\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    format!("{message} at line {line}, column {column}")
}

/// Drops the quoted datum from serde's invalid-type and invalid-value
/// messages, keeping the type word and the expectation: file values
/// may not appear in the detail.
fn sanitize_toml_message(message: &str) -> String {
    for prefix in ["invalid type: ", "invalid value: "] {
        if let Some(rest) = message.strip_prefix(prefix) {
            // The datum itself may contain ", expected "; the real
            // expectation clause is the last one.
            let (datum, expected) = match rest.rsplit_once(", expected ") {
                Some((datum, expected)) => (datum, Some(expected)),
                None => (rest, None),
            };
            let kind = datum
                .find(['`', '"'])
                .map_or(datum, |at| &datum[..at])
                .trim_end();
            return match expected {
                Some(expected) => format!("{prefix}{kind}, expected {expected}"),
                None => format!("{prefix}{kind}"),
            };
        }
    }
    message.to_owned()
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
mod tests {
    use super::*;

    fn token(fill: char) -> String {
        format!("ctx_{}", fill.to_string().repeat(64))
    }

    fn file_in(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join(REMOTES_FILE)
    }

    #[test]
    fn add_list_remove_default_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        add(&path, "home", "wss://home.example/ws", &token('a')).unwrap();
        add(&path, "lab", "ws://10.0.0.2:7433/ws", &token('b')).unwrap();
        set_default(&path, "home").unwrap();

        let rows = list(&path).unwrap();
        assert_eq!(rows.len(), 2);
        let home = rows.iter().find(|r| r.name == "home").unwrap();
        assert_eq!(home.url, "wss://home.example/ws");
        assert_eq!(home.hint, "ctx_aaaaaaaa");
        assert!(home.is_default);
        let lab = rows.iter().find(|r| r.name == "lab").unwrap();
        assert!(!lab.is_default);

        // Re-adding a name updates it in place.
        add(&path, "lab", "wss://lab.example/ws", &token('c')).unwrap();
        let rows = list(&path).unwrap();
        assert_eq!(rows.len(), 2);
        let lab = rows.iter().find(|r| r.name == "lab").unwrap();
        assert_eq!(lab.url, "wss://lab.example/ws");
        assert_eq!(lab.hint, "ctx_cccccccc");

        // Removing the default clears it.
        remove(&path, "home").unwrap();
        let rows = list(&path).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows.iter().all(|r| !r.is_default));

        assert!(matches!(
            remove(&path, "home"),
            Err(RemotesError::Unknown { .. })
        ));
        assert!(matches!(
            set_default(&path, "gone"),
            Err(RemotesError::Unknown { .. })
        ));
    }

    #[test]
    fn the_file_is_created_0600_and_the_tmp_is_renamed_away() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let tmp = tmp_path(&path);
        std::fs::write(&tmp, b"stale junk").unwrap();
        std::fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644)).unwrap();

        add(&path, "home", "wss://home.example/ws", &token('a')).unwrap();

        assert!(!tmp.exists(), "the tmp file is renamed away");
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn a_readable_file_is_refused_by_name_and_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        add(&path, "home", "wss://home.example/ws", &token('a')).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();

        let err = list(&path).unwrap_err();
        assert!(matches!(err, RemotesError::Insecure { mode: 0o640, .. }));
        let message = err.to_string();
        assert!(message.contains(path.to_str().unwrap()), "{message}");
        assert!(message.contains("640"), "{message}");

        // Every operation refuses, not just list.
        assert!(matches!(
            add(&path, "b", "ws://x/", &token('b')),
            Err(RemotesError::Insecure { .. })
        ));
        assert!(matches!(
            resolve(None, &EnvSelection::default(), &path),
            Err(RemotesError::Insecure { .. })
        ));
    }

    #[test]
    fn urls_outside_ws_and_wss_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        for url in ["https://x/ws", "http://x/ws", "wsss://x", "x", "ws://", ""] {
            assert!(
                matches!(
                    add(&path, "home", url, &token('a')),
                    Err(RemotesError::InvalidUrl { .. })
                ),
                "{url:?} should be rejected"
            );
        }
        add(&path, "a", "ws://host:7433/ws", &token('a')).unwrap();
        add(&path, "b", "wss://host/ws", &token('a')).unwrap();
    }

    #[test]
    fn names_outside_the_grammar_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        for name in ["", ".", "..", "a/b", "a\\b", "a:b"] {
            assert!(
                matches!(
                    add(&path, name, "ws://x/", &token('a')),
                    Err(RemotesError::InvalidName { .. })
                ),
                "{name:?} should be rejected"
            );
        }
    }

    #[test]
    fn malformed_keys_are_rejected_without_echoing_the_value() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let short = "ctx_abc123";
        let upper = format!("ctx_{}", "A".repeat(64));
        let bare = "0".repeat(68);
        for key in [short, upper.as_str(), bare.as_str(), ""] {
            let err = add(&path, "home", "ws://x/", key).unwrap_err();
            assert!(matches!(err, RemotesError::InvalidKey), "{key:?}");
            if !key.is_empty() {
                assert!(!err.to_string().contains(key));
            }
        }
    }

    #[test]
    fn the_secret_lands_in_the_file_and_nowhere_else() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let secret = token('a');
        add(&path, "home", "wss://home.example/ws", &secret).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains(&secret), "the file is the secret's place");

        let rows = list(&path).unwrap();
        let shown = format!("{rows:?}");
        assert!(!shown.contains(&secret));
        assert!(shown.contains("ctx_aaaaaaaa"));

        let target = resolve(Some("home"), &EnvSelection::default(), &path).unwrap();
        let debug = format!("{target:?}");
        assert!(!debug.contains(&secret));
        assert!(debug.contains("<secret>"));
        let Target::Remote { key, .. } = target else {
            panic!("expected a remote target");
        };
        assert_eq!(key, RemoteKey::parse(&secret).unwrap());
    }

    #[test]
    fn resolution_precedence_runs_flag_env_pair_name_default_local() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        add(&path, "flagged", "wss://flagged.example/ws", &token('1')).unwrap();
        add(&path, "named", "wss://named.example/ws", &token('2')).unwrap();
        add(&path, "fallback", "wss://fallback.example/ws", &token('3')).unwrap();
        set_default(&path, "fallback").unwrap();
        let env = EnvSelection {
            url: Some("ws://adhoc.example/ws".to_owned()),
            key: Some(token('4')),
            name: Some("named".to_owned()),
        };

        let url_of = |target: Target| match target {
            Target::Remote { url, .. } => url,
            Target::Local => panic!("expected a remote target"),
        };

        // The flag beats everything.
        let target = resolve(Some("flagged"), &env, &path).unwrap();
        assert_eq!(url_of(target), "wss://flagged.example/ws");

        // The env pair beats CTX_REMOTE and the default.
        let target = resolve(None, &env, &path).unwrap();
        assert_eq!(url_of(target), "ws://adhoc.example/ws");

        // CTX_REMOTE beats the default.
        let env = EnvSelection {
            url: None,
            key: None,
            ..env
        };
        let target = resolve(None, &env, &path).unwrap();
        assert_eq!(url_of(target), "wss://named.example/ws");

        // The default is last before local.
        let target = resolve(None, &EnvSelection::default(), &path).unwrap();
        assert_eq!(url_of(target), "wss://fallback.example/ws");
    }

    #[test]
    fn no_selection_and_no_file_resolves_local() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let target = resolve(None, &EnvSelection::default(), &path).unwrap();
        assert_eq!(target, Target::Local);

        // A file with remotes but no default also resolves local.
        add(&path, "home", "ws://x/", &token('a')).unwrap();
        let target = resolve(None, &EnvSelection::default(), &path).unwrap();
        assert_eq!(target, Target::Local);
    }

    #[test]
    fn the_env_pair_needs_no_file_and_both_halves() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let env = EnvSelection {
            url: Some("wss://ci.example/ws".to_owned()),
            key: Some(token('9')),
            name: None,
        };
        let target = resolve(None, &env, &path).unwrap();
        assert!(matches!(target, Target::Remote { url, .. } if url == "wss://ci.example/ws"));

        for env in [
            EnvSelection {
                url: Some("wss://ci.example/ws".to_owned()),
                key: None,
                name: None,
            },
            EnvSelection {
                url: None,
                key: Some(token('9')),
                name: None,
            },
        ] {
            assert!(matches!(
                resolve(None, &env, &path),
                Err(RemotesError::EnvPairIncomplete)
            ));
        }

        let env = EnvSelection {
            url: Some("https://ci.example/ws".to_owned()),
            key: Some(token('9')),
            name: None,
        };
        assert!(matches!(
            resolve(None, &env, &path),
            Err(RemotesError::InvalidUrl { .. })
        ));
    }

    #[test]
    fn unknown_selections_fail_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);

        match resolve(Some("nosuch"), &EnvSelection::default(), &path) {
            Err(RemotesError::Unknown { name }) => assert_eq!(name, "nosuch"),
            other => panic!("expected unknown, got {other:?}"),
        }

        let env = EnvSelection {
            url: None,
            key: None,
            name: Some("nosuch".to_owned()),
        };
        assert!(matches!(
            resolve(None, &env, &path),
            Err(RemotesError::Unknown { .. })
        ));

        // A default naming a removed remote is its own failure. The
        // file is hand-edited into that state; the CLI clears the
        // default on remove.
        add(&path, "home", "ws://x/", &token('a')).unwrap();
        set_default(&path, "home").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let text = text.replace("[remotes.home]", "[remotes.other]");
        fs::write(&path, text).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        match resolve(None, &EnvSelection::default(), &path) {
            Err(RemotesError::UnknownDefault { name }) => assert_eq!(name, "home"),
            other => panic!("expected unknown default, got {other:?}"),
        }
    }

    #[test]
    fn a_parse_failure_names_a_position_and_quotes_no_source_text() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let secretish = format!("ctx_{}", "e".repeat(63));
        fs::write(
            &path,
            format!("[remotes.home]\nurl = \"ws://x/\"\nkey = {secretish}\n"),
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

        let err = list(&path).unwrap_err();
        let message = err.to_string();
        assert!(matches!(err, RemotesError::Parse { .. }), "{message}");
        assert!(!message.contains(&secretish), "{message}");
        assert!(message.contains("line 3"), "{message}");
    }

    #[test]
    fn an_unknown_key_is_rejected_without_quoting_its_value() {
        let dir = tempfile::tempdir().unwrap();
        let path = file_in(&dir);
        let secretish = format!("ctx_{}", "e".repeat(64));
        fs::write(&path, format!("bogus = \"{secretish}\"\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

        let err = list(&path).unwrap_err();
        let message = err.to_string();
        assert!(matches!(err, RemotesError::Parse { .. }), "{message}");
        assert!(!message.contains(&secretish), "{message}");
    }
}
