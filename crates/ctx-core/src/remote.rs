//! Remote-access API keys, account ownership, and profile bindings over
//! the registry at `<state>/remote.json`.
//!
//! A key's secret is `ctx_` plus 64 lowercase hex characters from the OS
//! CSPRNG. It exists only in the [`MintedKey`] returned by
//! [`Registry::create`]; the registry stores its SHA-256 and a short
//! hint, so the file never contains secret material.
//!
//! Accounts are the credential directories under `profiles/<engine>/`;
//! the registry stores only metadata beside them: an ownership row per
//! account that is not pool-owned (absence means pool), and a profile
//! map binding each profile name to one account per engine.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

pub use ctx_wire::profiles::AccountOwner;

const REMOTE_FILE: &str = "remote.json";
const REMOTE_TMP: &str = "remote.json.tmp";

/// The token prefix, shared by the secret and its hint.
const TOKEN_PREFIX: &str = "ctx_";

/// Secret hex characters a hint reveals.
const HINT_HEX: usize = 8;

/// The key-id prefix; the id is public and stable across revocation.
const ID_PREFIX: &str = "k_";

/// A failure in a registry operation.
#[derive(Debug, thiserror::Error)]
pub enum RemoteError {
    #[error("unknown scope {scope:?}")]
    UnknownScope { scope: String },
    #[error("empty scope list")]
    EmptyScopes,
    #[error("invalid profile name {name:?}")]
    InvalidProfile { name: String },
    #[error("invalid engine name {name:?}")]
    InvalidEngine { name: String },
    #[error("invalid account name {name:?}")]
    InvalidAccount { name: String },
    #[error("account {engine}/{name} is private to profile {owner}")]
    ForeignAccount {
        engine: String,
        name: String,
        owner: String,
    },
    #[error("key {id} not found")]
    NotFound { id: String },
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid json in {}", path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("corrupt registry in {}: {detail}", path.display())]
    Corrupt { path: PathBuf, detail: String },
}

fn io_err(path: &Path, source: io::Error) -> RemoteError {
    RemoteError::Io {
        path: path.to_owned(),
        source,
    }
}

/// The closed set of scopes a key can carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    Read,
    Sessions,
    Accounts,
    Admin,
}

impl Scope {
    /// Parses one scope string; anything outside the closed set is
    /// `None`.
    pub fn parse(scope: &str) -> Option<Self> {
        match scope {
            "read" => Some(Self::Read),
            "sessions" => Some(Self::Sessions),
            "accounts" => Some(Self::Accounts),
            "admin" => Some(Self::Admin),
            _ => None,
        }
    }

    /// The scope's wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Sessions => "sessions",
            Self::Accounts => "accounts",
            Self::Admin => "admin",
        }
    }
}

/// One key's registry row. The row never carries the secret: `hash` is
/// the SHA-256 of the full token string and `hint` its leading
/// characters, useless as secret material. Rows are never deleted;
/// revocation stamps `revoked` and the row stays as history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRow {
    /// `k_` plus 16 random hex chars; the stable public identifier.
    pub id: String,
    /// An optional operator label.
    #[serde(default)]
    pub name: Option<String>,
    /// `ctx_` plus the secret's first 8 hex chars.
    pub hint: String,
    /// SHA-256 of the full token string, lowercase hex.
    pub hash: String,
    pub scopes: Vec<Scope>,
    /// The bound profile's name; a key without one authenticates but
    /// cannot create sessions or add accounts.
    #[serde(default)]
    pub profile: Option<String>,
    /// RFC 3339 mint instant.
    pub created: String,
    /// RFC 3339 revocation instant once revoked, else `None`.
    #[serde(default)]
    pub revoked: Option<String>,
}

impl KeyRow {
    pub fn is_revoked(&self) -> bool {
        self.revoked.is_some()
    }
}

/// A freshly minted key: the registry row plus the secret token, which
/// appears here and never again.
pub struct MintedKey {
    pub key: KeyRow,
    pub token: String,
}

// Hand-written so the secret can never ride a debug log; the hint on
// the row is the printable stand-in.
impl fmt::Debug for MintedKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MintedKey")
            .field("key", &self.key)
            .field("token", &"<secret>")
            .finish()
    }
}

/// The outcome of checking a presented token against the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verification {
    /// The token matches a live key.
    Valid(KeyRow),
    /// The token matches a revoked row. It never authenticates; the row
    /// lets the caller name the key in its failure log.
    Revoked(KeyRow),
    /// The token matches nothing.
    Unknown,
}

/// One account's ownership row. An account with no row is pool-owned,
/// which is the migration stance in full: every pre-existing credential
/// directory is a pool account with no rewrite of existing state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AccountRow {
    owner: AccountOwner,
}

/// The registry file: the key rows, the account ownership rows keyed
/// `<engine>/<name>`, and the profile map (profile name to its
/// engine -> account bindings). Unknown fields are ignored on load, so
/// the shape extends without a format break.
#[derive(Debug, Default, Serialize, Deserialize)]
struct RegistryFile {
    #[serde(default)]
    keys: Vec<KeyRow>,
    #[serde(default)]
    accounts: BTreeMap<String, AccountRow>,
    #[serde(default)]
    profiles: BTreeMap<String, BTreeMap<String, String>>,
}

/// The key registry: `<state>/remote.json` loaded once and held in
/// memory, with an O(1) digest index sized for thousands of keys. Every
/// mutation persists the whole file by atomic rename before it becomes
/// observable in memory, so a crash never leaves memory ahead of disk.
#[derive(Debug)]
pub struct Registry {
    dir: PathBuf,
    inner: Mutex<Inner>,
}

#[derive(Debug)]
struct Inner {
    keys: Vec<KeyRow>,
    by_digest: HashMap<[u8; 32], usize>,
    accounts: BTreeMap<String, AccountRow>,
    profiles: BTreeMap<String, BTreeMap<String, String>>,
}

impl Registry {
    /// Loads the registry from the state directory; a missing file is an
    /// empty registry.
    ///
    /// # Errors
    ///
    /// Returns an error for an unreadable file, invalid json, or a row
    /// whose hash is malformed or duplicated.
    pub fn open(state_dir: impl AsRef<Path>) -> Result<Self, RemoteError> {
        let dir = state_dir.as_ref().to_owned();
        let path = dir.join(REMOTE_FILE);
        let file: RegistryFile = match fs::read(&path) {
            Ok(data) => serde_json::from_slice(&data).map_err(|e| RemoteError::Json {
                path: path.clone(),
                source: e,
            })?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => RegistryFile::default(),
            Err(e) => return Err(io_err(&path, e)),
        };
        let by_digest = index(&path, &file.keys)?;
        Ok(Self {
            dir,
            inner: Mutex::new(Inner {
                keys: file.keys,
                by_digest,
                accounts: file.accounts,
                profiles: file.profiles,
            }),
        })
    }

    /// Mints a key: validates the scopes against the closed set and the
    /// profile name against the profile grammar, persists the new row,
    /// and returns it with the token - the only time the token exists
    /// outside the caller's hands.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::EmptyScopes`], [`RemoteError::UnknownScope`],
    /// or [`RemoteError::InvalidProfile`] for bad input, and an io error
    /// when the registry cannot be persisted (the key then does not
    /// exist).
    pub fn create(
        &self,
        name: Option<&str>,
        scopes: &[String],
        profile: Option<&str>,
    ) -> Result<MintedKey, RemoteError> {
        if scopes.is_empty() {
            return Err(RemoteError::EmptyScopes);
        }
        let mut parsed = Vec::with_capacity(scopes.len());
        for scope in scopes {
            match Scope::parse(scope) {
                Some(scope) if !parsed.contains(&scope) => parsed.push(scope),
                Some(_) => {}
                None => {
                    return Err(RemoteError::UnknownScope {
                        scope: scope.clone(),
                    });
                }
            }
        }
        if let Some(profile) = profile
            && !crate::profiles::valid_profile_name(profile)
        {
            return Err(RemoteError::InvalidProfile {
                name: profile.to_owned(),
            });
        }
        let token = format!("{TOKEN_PREFIX}{}", hex(&random_bytes::<32>()));
        let digest = token_digest(&token);
        let row = KeyRow {
            id: format!("{ID_PREFIX}{}", hex(&random_bytes::<8>())),
            name: name.map(str::to_owned),
            hint: token[..TOKEN_PREFIX.len() + HINT_HEX].to_owned(),
            hash: hex(&digest),
            scopes: parsed,
            profile: profile.map(str::to_owned),
            created: now_rfc3339(),
            revoked: None,
        };
        let mut inner = self.lock();
        let slot = inner.keys.len();
        inner.keys.push(row.clone());
        // A profile springs into existence when first referenced; the
        // bound name lands in the profile map, empty until an
        // assignment or login binds an account.
        let fresh_profile = profile.filter(|name| !inner.profiles.contains_key(*name));
        if let Some(name) = fresh_profile {
            inner.profiles.insert(name.to_owned(), BTreeMap::new());
        }
        if let Err(e) = self.persist(&inner) {
            inner.keys.pop();
            if let Some(name) = fresh_profile {
                inner.profiles.remove(name);
            }
            return Err(e);
        }
        inner.by_digest.insert(digest, slot);
        Ok(MintedKey { key: row, token })
    }

    /// Checks a presented token. The digest index narrows to one
    /// candidate row; the verdict is a constant-time comparison against
    /// its stored digest.
    pub fn verify(&self, token: &str) -> Verification {
        let digest = token_digest(token);
        let inner = self.lock();
        let Some(&slot) = inner.by_digest.get(&digest) else {
            return Verification::Unknown;
        };
        // The index always points into the row table; fail closed if it
        // ever does not.
        let Some(row) = inner.keys.get(slot) else {
            return Verification::Unknown;
        };
        match decode_hash(&row.hash) {
            Some(stored) if digests_equal(&digest, &stored) => {
                if row.is_revoked() {
                    Verification::Revoked(row.clone())
                } else {
                    Verification::Valid(row.clone())
                }
            }
            _ => Verification::Unknown,
        }
    }

    /// Revokes a key by id. The revoked row is on disk when this
    /// returns - persistence precedes every other effect, so a crash
    /// mid-revoke never resurrects the key - and the token stops
    /// verifying the moment the row lands. The returned row is what
    /// enforcement needs: closing the key's connections and killing its
    /// sessions is the caller's step. Revoking an already-revoked key is
    /// a no-op returning the row with its original timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::NotFound`] for an unknown id, and an io
    /// error when the registry cannot be persisted (the key then remains
    /// live).
    pub fn revoke(&self, id: &str) -> Result<KeyRow, RemoteError> {
        let mut inner = self.lock();
        let Some(slot) = inner.keys.iter().position(|k| k.id == id) else {
            return Err(RemoteError::NotFound { id: id.to_owned() });
        };
        if inner.keys[slot].is_revoked() {
            return Ok(inner.keys[slot].clone());
        }
        // The flip happens under the lock and rolls back if the write
        // fails, so no reader ever observes a revocation disk does not
        // hold.
        inner.keys[slot].revoked = Some(now_rfc3339());
        if let Err(e) = self.persist(&inner) {
            inner.keys[slot].revoked = None;
            return Err(e);
        }
        Ok(inner.keys[slot].clone())
    }

    /// Binds an account as the profile's account for the engine, last
    /// write wins; `None` clears the binding. The profile springs into
    /// existence when first referenced. Whether the account exists on
    /// disk is the caller's check; ownership is checked here, and
    /// another profile's private account is refused.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::InvalidProfile`], [`RemoteError::InvalidEngine`],
    /// or [`RemoteError::InvalidAccount`] for a name outside the
    /// grammar, [`RemoteError::ForeignAccount`] for another profile's
    /// private account, and an io error when the registry cannot be
    /// persisted (the binding then does not change).
    pub fn assign(
        &self,
        profile: &str,
        engine: &str,
        account: Option<&str>,
    ) -> Result<(), RemoteError> {
        if !crate::profiles::valid_profile_name(profile) {
            return Err(RemoteError::InvalidProfile {
                name: profile.to_owned(),
            });
        }
        if !crate::profiles::valid_profile_name(engine) {
            return Err(RemoteError::InvalidEngine {
                name: engine.to_owned(),
            });
        }
        if let Some(account) = account
            && !crate::profiles::valid_profile_name(account)
        {
            return Err(RemoteError::InvalidAccount {
                name: account.to_owned(),
            });
        }
        let mut inner = self.lock();
        if let Some(account) = account
            && let Some(row) = inner.accounts.get(&account_key(engine, account))
            && let AccountOwner::Profile(owner) = &row.owner
            && owner != profile
        {
            return Err(RemoteError::ForeignAccount {
                engine: engine.to_owned(),
                name: account.to_owned(),
                owner: owner.clone(),
            });
        }
        let previous = inner.profiles.get(profile).cloned();
        let bindings = inner.profiles.entry(profile.to_owned()).or_default();
        match account {
            Some(account) => {
                bindings.insert(engine.to_owned(), account.to_owned());
            }
            None => {
                bindings.remove(engine);
            }
        }
        if let Err(e) = self.persist(&inner) {
            match previous {
                Some(bindings) => {
                    inner.profiles.insert(profile.to_owned(), bindings);
                }
                None => {
                    inner.profiles.remove(profile);
                }
            }
            return Err(e);
        }
        Ok(())
    }

    /// Drops an account's ownership row and clears every profile
    /// binding naming it, in one persisted write. Returns whether the
    /// registry referenced the account at all, so a repeated
    /// `profile.delete` can tell a completed cleanup from a no-op.
    ///
    /// # Errors
    ///
    /// Returns an io error when the registry cannot be persisted (the
    /// references then remain).
    pub fn forget_account(&self, engine: &str, name: &str) -> Result<bool, RemoteError> {
        let key = account_key(engine, name);
        let mut inner = self.lock();
        let removed_row = inner.accounts.remove(&key);
        let mut cleared = Vec::new();
        for (profile, bindings) in &mut inner.profiles {
            if bindings.get(engine).is_some_and(|bound| bound == name) {
                bindings.remove(engine);
                cleared.push(profile.clone());
            }
        }
        if removed_row.is_none() && cleared.is_empty() {
            return Ok(false);
        }
        if let Err(e) = self.persist(&inner) {
            if let Some(row) = removed_row {
                inner.accounts.insert(key, row);
            }
            for profile in cleared {
                if let Some(bindings) = inner.profiles.get_mut(&profile) {
                    bindings.insert(engine.to_owned(), name.to_owned());
                }
            }
            return Err(e);
        }
        Ok(true)
    }

    /// Records a landed login: the account's ownership row and, when
    /// the owner is a profile, that profile's binding for the engine,
    /// in one persisted write. Last write wins on both; a pool owner
    /// binds nothing.
    ///
    /// # Errors
    ///
    /// Returns [`RemoteError::InvalidEngine`], [`RemoteError::InvalidAccount`],
    /// or [`RemoteError::InvalidProfile`] for a name outside the
    /// grammar, and an io error when the registry cannot be persisted
    /// (nothing then changes).
    pub fn record_account(
        &self,
        engine: &str,
        name: &str,
        owner: &AccountOwner,
    ) -> Result<(), RemoteError> {
        if !crate::profiles::valid_profile_name(engine) {
            return Err(RemoteError::InvalidEngine {
                name: engine.to_owned(),
            });
        }
        if !crate::profiles::valid_profile_name(name) {
            return Err(RemoteError::InvalidAccount {
                name: name.to_owned(),
            });
        }
        if let AccountOwner::Profile(profile) = owner
            && !crate::profiles::valid_profile_name(profile)
        {
            return Err(RemoteError::InvalidProfile {
                name: profile.clone(),
            });
        }
        let key = account_key(engine, name);
        let mut inner = self.lock();
        let previous_row = inner.accounts.insert(
            key.clone(),
            AccountRow {
                owner: owner.clone(),
            },
        );
        let previous_bindings = if let AccountOwner::Profile(profile) = owner {
            let previous = inner.profiles.get(profile).cloned();
            inner
                .profiles
                .entry(profile.clone())
                .or_default()
                .insert(engine.to_owned(), name.to_owned());
            Some((profile.clone(), previous))
        } else {
            None
        };
        if let Err(e) = self.persist(&inner) {
            match previous_row {
                Some(row) => {
                    inner.accounts.insert(key, row);
                }
                None => {
                    inner.accounts.remove(&key);
                }
            }
            if let Some((profile, previous)) = previous_bindings {
                match previous {
                    Some(bindings) => {
                        inner.profiles.insert(profile, bindings);
                    }
                    None => {
                        inner.profiles.remove(&profile);
                    }
                }
            }
            return Err(e);
        }
        Ok(())
    }

    /// The account's owner; an account with no ownership row is
    /// pool-owned.
    pub fn account_owner(&self, engine: &str, name: &str) -> AccountOwner {
        self.lock()
            .accounts
            .get(&account_key(engine, name))
            .map_or(AccountOwner::Pool, |row| row.owner.clone())
    }

    /// Snapshots the whole profile map: every profile's engine ->
    /// account bindings.
    pub fn profiles(&self) -> BTreeMap<String, BTreeMap<String, String>> {
        self.lock().profiles.clone()
    }

    /// One profile's engine -> account bindings; a profile the registry
    /// does not hold has none.
    pub fn profile_bindings(&self, profile: &str) -> BTreeMap<String, String> {
        self.lock()
            .profiles
            .get(profile)
            .cloned()
            .unwrap_or_default()
    }

    /// Snapshots every row, revoked included, in creation order.
    pub fn keys(&self) -> Vec<KeyRow> {
        self.lock().keys.clone()
    }

    /// Whether the key with this id no longer authenticates. Rows are
    /// never deleted, so an absent row means the registry does not
    /// vouch for the id; the check fails closed.
    pub fn is_revoked(&self, id: &str) -> bool {
        self.lock()
            .keys
            .iter()
            .find(|k| k.id == id)
            .is_none_or(KeyRow::is_revoked)
    }

    /// Whether the registry holds a row for this id and it is revoked. An
    /// absent row is no revocation: nothing says that its sessions are to
    /// end.
    pub fn holds_revoked(&self, id: &str) -> bool {
        self.lock()
            .keys
            .iter()
            .any(|key| key.id == id && key.is_revoked())
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Rewrites the whole file, mode 0600, published by atomic rename so
    /// a crash never leaves a partial registry under its name.
    fn persist(&self, inner: &Inner) -> Result<(), RemoteError> {
        let path = self.dir.join(REMOTE_FILE);
        let tmp = self.dir.join(REMOTE_TMP);
        fs::create_dir_all(&self.dir).map_err(|e| io_err(&self.dir, e))?;
        let file = RegistryFile {
            keys: inner.keys.clone(),
            accounts: inner.accounts.clone(),
            profiles: inner.profiles.clone(),
        };
        let mut data = serde_json::to_vec_pretty(&file).map_err(|e| RemoteError::Json {
            path: path.clone(),
            source: e,
        })?;
        data.push(b'\n');
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|e| io_err(&tmp, e))?;
        // The open mode applies only on creation; a tmp file left by a
        // crashed write keeps its old permissions, so clamp before the
        // rows land.
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| io_err(&tmp, e))?;
        file.write_all(&data).map_err(|e| io_err(&tmp, e))?;
        // Synced before the rename so the rename can never publish a
        // partial file under the registry name.
        file.sync_data().map_err(|e| io_err(&tmp, e))?;
        drop(file);
        fs::rename(&tmp, &path).map_err(|e| io_err(&path, e))
    }
}

/// The reason on the killed transition of a session that its key's
/// revocation ends.
pub fn revocation_reason(key: &str) -> String {
    format!("key {key} revoked")
}

/// The ownership-map key for one account.
fn account_key(engine: &str, name: &str) -> String {
    format!("{engine}/{name}")
}

/// A candidate name for a minted account: the engine id, a dash, and
/// six random hex characters. Uniqueness within the engine is the
/// caller's check.
pub fn mint_account_name(engine: &str) -> String {
    format!("{engine}-{}", hex(&random_bytes::<3>()))
}

/// Builds the digest index, rejecting malformed and duplicate hashes:
/// the file is daemon-written, so either means tampering or corruption.
fn index(path: &Path, keys: &[KeyRow]) -> Result<HashMap<[u8; 32], usize>, RemoteError> {
    let mut map = HashMap::with_capacity(keys.len());
    for (slot, key) in keys.iter().enumerate() {
        let Some(digest) = decode_hash(&key.hash) else {
            return Err(RemoteError::Corrupt {
                path: path.to_owned(),
                detail: format!("key {} has a malformed hash", key.id),
            });
        };
        if map.insert(digest, slot).is_some() {
            return Err(RemoteError::Corrupt {
                path: path.to_owned(),
                detail: format!("key {} duplicates another key's hash", key.id),
            });
        }
    }
    Ok(map)
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut bytes = [0u8; N];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    bytes
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// SHA-256 of the full token string, prefix included.
fn token_digest(token: &str) -> [u8; 32] {
    let digest = ring::digest::digest(&ring::digest::SHA256, token.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

fn decode_hash(hash: &str) -> Option<[u8; 32]> {
    if hash.len() != 2 * 32 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hash.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// Constant-time digest equality: the fold visits every byte with no
/// data-dependent branch, so a mismatch costs the same wherever it sits.
fn digests_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    ctx_engine::rfc3339_utc(i64::try_from(secs).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

    use super::*;

    fn open_registry() -> (tempfile::TempDir, Registry) {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::open(dir.path()).unwrap();
        (dir, registry)
    }

    fn scopes(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn is_lower_hex(s: &str) -> bool {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    }

    #[test]
    fn minted_token_and_row_have_the_expected_formats() {
        let (_dir, registry) = open_registry();
        let minted = registry
            .create(
                Some("laptop"),
                &scopes(&["sessions", "read"]),
                Some("default"),
            )
            .unwrap();

        let secret = minted.token.strip_prefix("ctx_").unwrap();
        assert_eq!(secret.len(), 64);
        assert!(is_lower_hex(secret));

        let key = &minted.key;
        let id = key.id.strip_prefix("k_").unwrap();
        assert_eq!(id.len(), 16);
        assert!(is_lower_hex(id));
        assert_eq!(key.hint, minted.token[..12]);
        assert_eq!(key.hash, hex(&token_digest(&minted.token)));
        assert_eq!(key.name.as_deref(), Some("laptop"));
        assert_eq!(key.scopes, [Scope::Sessions, Scope::Read]);
        assert_eq!(key.profile.as_deref(), Some("default"));
        assert!(key.created.ends_with('Z'));
        assert!(!key.is_revoked());
    }

    #[test]
    fn the_token_never_lands_in_the_registry_file() {
        let (dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();

        let bytes = std::fs::read_to_string(dir.path().join(REMOTE_FILE)).unwrap();
        let secret = minted.token.strip_prefix("ctx_").unwrap();
        assert!(!bytes.contains(&minted.token));
        assert!(!bytes.contains(secret));
        assert!(bytes.contains(&minted.key.hash));
        assert!(bytes.contains(&minted.key.hint));
    }

    #[test]
    fn debug_output_redacts_the_token() {
        let (_dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();
        let debug = format!("{minted:?}");
        assert!(!debug.contains(&minted.token));
        assert!(debug.contains("<secret>"));
    }

    #[test]
    fn verify_accepts_the_minted_token_and_rejects_others() {
        let (_dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();

        match registry.verify(&minted.token) {
            Verification::Valid(row) => assert_eq!(row.id, minted.key.id),
            other => panic!("expected valid, got {other:?}"),
        }

        // Tamper with the last character.
        let mut tampered = minted.token.clone();
        let last = tampered.pop().unwrap();
        tampered.push(if last == '0' { '1' } else { '0' });
        assert_eq!(registry.verify(&tampered), Verification::Unknown);

        let wrong = format!("ctx_{}", "0".repeat(64));
        assert_eq!(registry.verify(&wrong), Verification::Unknown);
        assert_eq!(registry.verify("not a token"), Verification::Unknown);
        assert_eq!(registry.verify(""), Verification::Unknown);
    }

    #[test]
    fn create_validates_scopes_and_profile() {
        let (_dir, registry) = open_registry();

        assert!(matches!(
            registry.create(None, &[], None),
            Err(RemoteError::EmptyScopes)
        ));
        match registry.create(None, &scopes(&["read", "write"]), None) {
            Err(RemoteError::UnknownScope { scope }) => assert_eq!(scope, "write"),
            other => panic!("expected unknown scope, got {other:?}"),
        }
        match registry.create(None, &scopes(&["read"]), Some("../escape")) {
            Err(RemoteError::InvalidProfile { name }) => assert_eq!(name, "../escape"),
            other => panic!("expected invalid profile, got {other:?}"),
        }
        assert!(
            registry.keys().is_empty(),
            "rejected creates persist nothing"
        );
    }

    #[test]
    fn revoke_persists_before_returning_and_stops_verification() {
        let (dir, registry) = open_registry();
        let kept = registry.create(None, &scopes(&["read"]), None).unwrap();
        let doomed = registry.create(None, &scopes(&["admin"]), None).unwrap();

        let revoked = registry.revoke(&doomed.key.id).unwrap();
        assert!(revoked.is_revoked());

        // A fresh load from disk already holds the revoked row.
        let reloaded = Registry::open(dir.path()).unwrap();
        match reloaded.verify(&doomed.token) {
            Verification::Revoked(row) => assert_eq!(row.revoked, revoked.revoked),
            other => panic!("expected revoked, got {other:?}"),
        }
        assert!(matches!(
            reloaded.verify(&kept.token),
            Verification::Valid(_)
        ));
        assert!(matches!(
            registry.verify(&doomed.token),
            Verification::Revoked(_)
        ));
    }

    #[test]
    fn revoke_of_unknown_or_revoked_ids() {
        let (_dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();

        match registry.revoke("k_0000000000000000") {
            Err(RemoteError::NotFound { id }) => assert_eq!(id, "k_0000000000000000"),
            other => panic!("expected not found, got {other:?}"),
        }

        let first = registry.revoke(&minted.key.id).unwrap();
        let second = registry.revoke(&minted.key.id).unwrap();
        assert_eq!(second.revoked, first.revoked, "re-revoke keeps the stamp");
    }

    #[test]
    fn is_revoked_tracks_the_row_and_fails_closed_on_absence() {
        let (_dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();

        assert!(!registry.is_revoked(&minted.key.id));
        registry.revoke(&minted.key.id).unwrap();
        assert!(registry.is_revoked(&minted.key.id));
        assert!(registry.is_revoked("k_0000000000000000"));
    }

    #[test]
    fn the_registry_file_is_mode_0600() {
        let (dir, registry) = open_registry();
        registry.create(None, &scopes(&["read"]), None).unwrap();

        let mode = std::fs::metadata(dir.path().join(REMOTE_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn a_write_leaves_no_partial_file_and_clamps_a_stale_tmp() {
        let (dir, registry) = open_registry();
        let tmp = dir.path().join(REMOTE_TMP);
        std::fs::write(&tmp, b"stale junk").unwrap();
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644)).unwrap();

        registry.create(None, &scopes(&["read"]), None).unwrap();

        assert!(!tmp.exists(), "the tmp file is renamed away");
        let data = std::fs::read(dir.path().join(REMOTE_FILE)).unwrap();
        let file: RegistryFile = serde_json::from_slice(&data).unwrap();
        assert_eq!(file.keys.len(), 1);
        let mode = std::fs::metadata(dir.path().join(REMOTE_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn a_fresh_load_round_trips_all_rows() {
        let (dir, registry) = open_registry();
        registry
            .create(Some("one"), &scopes(&["read"]), Some("alpha"))
            .unwrap();
        let second = registry
            .create(None, &scopes(&["sessions", "accounts"]), None)
            .unwrap();
        registry
            .create(Some("three"), &scopes(&["admin"]), None)
            .unwrap();
        registry.revoke(&second.key.id).unwrap();

        let reloaded = Registry::open(dir.path()).unwrap();
        assert_eq!(reloaded.keys(), registry.keys());
        assert_eq!(reloaded.keys().len(), 3);
    }

    #[test]
    fn unknown_registry_file_fields_are_ignored() {
        let (dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();
        drop(registry);

        // A newer daemon may write sibling maps beside the rows; this
        // version must load such a file untroubled.
        let path = dir.path().join(REMOTE_FILE);
        let mut file: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        file["quotas"] = serde_json::json!({"k_0": {"sessions": 3}});
        std::fs::write(&path, serde_json::to_vec(&file).unwrap()).unwrap();

        let reloaded = Registry::open(dir.path()).unwrap();
        assert!(matches!(
            reloaded.verify(&minted.token),
            Verification::Valid(_)
        ));
    }

    #[test]
    fn assign_binds_pool_and_own_private_accounts_and_refuses_foreign() {
        let (dir, registry) = open_registry();

        // A pool account (no ownership row) binds to any profile.
        registry.assign("alpha", "claude", Some("work")).unwrap();
        registry.assign("beta", "claude", Some("work")).unwrap();
        assert_eq!(
            registry.profile_bindings("alpha"),
            BTreeMap::from([("claude".to_owned(), "work".to_owned())])
        );
        assert_eq!(
            registry.profile_bindings("beta"),
            BTreeMap::from([("claude".to_owned(), "work".to_owned())])
        );

        // A private account binds only to its owning profile.
        {
            let mut inner = registry.lock();
            inner.accounts.insert(
                account_key("claude", "secret"),
                AccountRow {
                    owner: AccountOwner::Profile("alpha".to_owned()),
                },
            );
        }
        registry.assign("alpha", "claude", Some("secret")).unwrap();
        match registry.assign("beta", "claude", Some("secret")) {
            Err(RemoteError::ForeignAccount {
                engine,
                name,
                owner,
            }) => {
                assert_eq!(engine, "claude");
                assert_eq!(name, "secret");
                assert_eq!(owner, "alpha");
            }
            other => panic!("expected foreign account, got {other:?}"),
        }

        // Bindings survive a reload.
        drop(registry);
        let reloaded = Registry::open(dir.path()).unwrap();
        assert_eq!(
            reloaded.profile_bindings("alpha"),
            BTreeMap::from([("claude".to_owned(), "secret".to_owned())])
        );
        assert_eq!(
            reloaded.account_owner("claude", "secret"),
            AccountOwner::Profile("alpha".to_owned())
        );
        assert_eq!(reloaded.account_owner("claude", "work"), AccountOwner::Pool);
    }

    #[test]
    fn assign_validates_names_last_write_wins_and_none_clears() {
        let (_dir, registry) = open_registry();

        assert!(matches!(
            registry.assign("../up", "claude", Some("work")),
            Err(RemoteError::InvalidProfile { .. })
        ));
        assert!(matches!(
            registry.assign("alpha", "../up", Some("work")),
            Err(RemoteError::InvalidEngine { .. })
        ));
        assert!(matches!(
            registry.assign("alpha", "claude", Some("../up")),
            Err(RemoteError::InvalidAccount { .. })
        ));

        registry.assign("alpha", "claude", Some("one")).unwrap();
        registry.assign("alpha", "claude", Some("two")).unwrap();
        assert_eq!(
            registry.profile_bindings("alpha"),
            BTreeMap::from([("claude".to_owned(), "two".to_owned())])
        );

        registry.assign("alpha", "claude", None).unwrap();
        assert!(registry.profile_bindings("alpha").is_empty());
        // The cleared profile still exists in the map.
        assert!(registry.profiles().contains_key("alpha"));
    }

    #[test]
    fn record_account_lands_the_row_and_binding_in_one_write() {
        let (dir, registry) = open_registry();

        // A profile owner lands the ownership row plus the binding.
        let owner = AccountOwner::Profile("alpha".to_owned());
        registry
            .record_account("fake", "fake-a1b2c3", &owner)
            .unwrap();
        assert_eq!(registry.account_owner("fake", "fake-a1b2c3"), owner);
        assert_eq!(
            registry.profile_bindings("alpha"),
            BTreeMap::from([("fake".to_owned(), "fake-a1b2c3".to_owned())])
        );

        // A later login into the same profile rebinds, last write wins.
        registry
            .record_account("fake", "fake-d4e5f6", &owner)
            .unwrap();
        assert_eq!(
            registry.profile_bindings("alpha"),
            BTreeMap::from([("fake".to_owned(), "fake-d4e5f6".to_owned())])
        );

        // A pool owner lands the row and binds nothing.
        registry
            .record_account("fake", "shared", &AccountOwner::Pool)
            .unwrap();
        assert_eq!(registry.account_owner("fake", "shared"), AccountOwner::Pool);
        assert_eq!(
            registry.profile_bindings("alpha"),
            BTreeMap::from([("fake".to_owned(), "fake-d4e5f6".to_owned())])
        );

        // Everything survives a reload, the pool row spelled out.
        drop(registry);
        let bytes = std::fs::read_to_string(dir.path().join(REMOTE_FILE)).unwrap();
        assert!(bytes.contains("fake/shared"), "{bytes}");
        let reloaded = Registry::open(dir.path()).unwrap();
        assert_eq!(reloaded.account_owner("fake", "fake-a1b2c3"), owner);
        assert_eq!(
            reloaded.profile_bindings("alpha"),
            BTreeMap::from([("fake".to_owned(), "fake-d4e5f6".to_owned())])
        );
    }

    #[test]
    fn record_account_validates_every_name() {
        let (_dir, registry) = open_registry();
        assert!(matches!(
            registry.record_account("../up", "a", &AccountOwner::Pool),
            Err(RemoteError::InvalidEngine { .. })
        ));
        assert!(matches!(
            registry.record_account("fake", "../up", &AccountOwner::Pool),
            Err(RemoteError::InvalidAccount { .. })
        ));
        assert!(matches!(
            registry.record_account("fake", "a", &AccountOwner::Profile("../up".to_owned())),
            Err(RemoteError::InvalidProfile { .. })
        ));
    }

    #[test]
    fn minted_account_names_carry_the_engine_and_six_hex_chars() {
        let name = mint_account_name("fake");
        let suffix = name.strip_prefix("fake-").unwrap();
        assert_eq!(suffix.len(), 6);
        assert!(is_lower_hex(suffix));
    }

    #[test]
    fn forget_account_drops_the_row_and_every_binding_once() {
        let (dir, registry) = open_registry();
        registry.assign("alpha", "claude", Some("work")).unwrap();
        registry.assign("beta", "claude", Some("work")).unwrap();
        registry.assign("beta", "codex", Some("other")).unwrap();
        {
            let mut inner = registry.lock();
            inner.accounts.insert(
                account_key("claude", "work"),
                AccountRow {
                    owner: AccountOwner::Profile("alpha".to_owned()),
                },
            );
        }

        assert!(registry.forget_account("claude", "work").unwrap());
        assert!(registry.profile_bindings("alpha").is_empty());
        assert_eq!(
            registry.profile_bindings("beta"),
            BTreeMap::from([("codex".to_owned(), "other".to_owned())])
        );
        assert_eq!(registry.account_owner("claude", "work"), AccountOwner::Pool);

        // Nothing left to forget: the second call reports a no-op, and
        // the cleanup survived on disk.
        assert!(!registry.forget_account("claude", "work").unwrap());
        let reloaded = Registry::open(dir.path()).unwrap();
        assert!(reloaded.profile_bindings("alpha").is_empty());
    }

    #[test]
    fn a_key_create_materializes_its_profile() {
        let (dir, registry) = open_registry();
        registry
            .create(None, &scopes(&["sessions"]), Some("tenant"))
            .unwrap();

        assert_eq!(registry.profile_bindings("tenant"), BTreeMap::new());
        assert!(registry.profiles().contains_key("tenant"));
        let reloaded = Registry::open(dir.path()).unwrap();
        assert!(reloaded.profiles().contains_key("tenant"));
    }

    #[test]
    fn account_owner_rows_round_trip_through_the_file() {
        let (dir, registry) = open_registry();
        {
            let mut inner = registry.lock();
            inner.accounts.insert(
                account_key("claude", "priv"),
                AccountRow {
                    owner: AccountOwner::Profile("alpha".to_owned()),
                },
            );
            inner.accounts.insert(
                account_key("codex", "shared"),
                AccountRow {
                    owner: AccountOwner::Pool,
                },
            );
            registry.persist(&inner).unwrap();
        }

        let bytes = std::fs::read_to_string(dir.path().join(REMOTE_FILE)).unwrap();
        assert!(bytes.contains("\"pool\""), "{bytes}");
        assert!(bytes.contains("\"profile\": \"alpha\""), "{bytes}");
        let reloaded = Registry::open(dir.path()).unwrap();
        assert_eq!(
            reloaded.account_owner("claude", "priv"),
            AccountOwner::Profile("alpha".to_owned())
        );
        assert_eq!(
            reloaded.account_owner("codex", "shared"),
            AccountOwner::Pool
        );
    }

    #[test]
    fn a_corrupt_hash_fails_the_load_by_name() {
        let (dir, registry) = open_registry();
        let minted = registry.create(None, &scopes(&["read"]), None).unwrap();
        drop(registry);

        let path = dir.path().join(REMOTE_FILE);
        let mut file: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        file["keys"][0]["hash"] = serde_json::json!("not hex");
        std::fs::write(&path, serde_json::to_vec(&file).unwrap()).unwrap();

        match Registry::open(dir.path()) {
            Err(RemoteError::Corrupt { detail, .. }) => {
                assert!(detail.contains(&minted.key.id));
            }
            other => panic!("expected corrupt, got {other:?}"),
        }
    }
}
