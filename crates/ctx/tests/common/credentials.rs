//! Credential seeding for live tests: copies a host login's or a
//! dedicated file's credential artifact into a profile directory, and
//! copies a rotated artifact back over its dedicated source. Their
//! contents are never read. A leased login stays in one fixed profile,
//! and only the expiry of its token is ever shown.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write as _};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;

/// Where an engine's host login lives: the env var overriding the
/// config dir, the default config dir under `$HOME`, and the credential
/// artifact inside it (which doubles as the profile's file name).
pub(crate) struct HostLogin {
    pub(crate) dir_var: &'static str,
    pub(crate) default_dir: &'static str,
    pub(crate) file: &'static str,
}

/// Copies the host login's credential artifact into the profile
/// directory with mode 0600, panicking with instructions when no host
/// login exists.
pub(crate) fn seed_credentials(login: &HostLogin, profile_dir: &Path) {
    let config_dir = std::env::var_os(login.dir_var).map_or_else(
        || {
            let home = std::env::var_os("HOME").expect("HOME should be set");
            PathBuf::from(home).join(login.default_dir)
        },
        PathBuf::from,
    );
    let source = config_dir.join(login.file);
    assert!(
        source.is_file(),
        "no credentials at {}; log in with the engine's CLI first or point {} at a logged-in config dir",
        source.display(),
        login.dir_var
    );
    install_credential(&source, &profile_dir.join(login.file));
}

/// Where a dedicated live credential file lives: a ctx-owned artifact
/// at the path a process env var names, never a user's own login. The
/// engine's refresh rotates both tokens, so a copy of a user credential
/// forks a live token family; this file is its own lineage, seeded into
/// the profile before a run and written back after it.
pub(crate) struct FileLogin {
    /// The env var whose value is the source file's path.
    pub(crate) path_var: &'static str,
    /// The credential artifact's name inside the profile.
    pub(crate) file: &'static str,
}

/// Copies the env-named credential file into the profile directory with
/// mode 0600, panicking with instructions when the var is unset or
/// names no file.
pub(crate) fn seed_credential_file(login: &FileLogin, profile_dir: &Path) {
    let source = std::env::var_os(login.path_var);
    assert!(
        source.is_some(),
        "{} must name the dedicated live credential file for this engine; \
         export it before a live run",
        login.path_var
    );
    let source = PathBuf::from(source.unwrap());
    assert!(
        source.is_file(),
        "no credential file at {}; check {}",
        source.display(),
        login.path_var
    );
    install_credential(&source, &profile_dir.join(login.file));
}

/// Copies the profile's credential artifact back over the env-named
/// source when the run left it newer: an engine refresh rewrites the
/// profile copy with rotated tokens, superseding the source's refresh
/// token, so the newest copy is the lineage. A missing profile copy or
/// an already-newer source is a no-op. Returns the copy error so the
/// caller decides what a failed write-back costs; the bytes are moved
/// opaquely, never read.
pub(crate) fn write_back_credential_file(
    login: &FileLogin,
    profile_dir: &Path,
) -> Result<(), io::Error> {
    let Some(source) = std::env::var_os(login.path_var) else {
        return Ok(());
    };
    let source = PathBuf::from(source);
    let rotated = profile_dir.join(login.file);
    let Some(rotated_mtime) = mtime(&rotated) else {
        return Ok(());
    };
    if mtime(&source).is_some_and(|source_mtime| source_mtime >= rotated_mtime) {
        return Ok(());
    }
    fs::copy(&rotated, &source)?;
    fs::set_permissions(&source, fs::Permissions::from_mode(0o600))
}

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

/// Installs a credential file copy with mode 0600.
fn install_credential(source: &Path, target: &Path) {
    fs::copy(source, target).expect("the credential file should copy");
    fs::set_permissions(target, fs::Permissions::from_mode(0o600))
        .expect("the credential file mode should set");
    // A sandboxed login writes this artifact as the sandbox user; match
    // that ownership so the engine can read it under a root daemon.
    let _ = std::os::unix::fs::chown(target, Some(ctx::sandbox::SANDBOX_UID), None);
}

/// How long a run waits for another one to give a leased login back.
const LEASE_WAIT: Duration = Duration::from_mins(30);

/// The extension of the temporary file beside a token file.
const SYNC_EXTENSION: &str = "sync";

/// A login that exists once and is renewed in place, so live runs use it
/// in one fixed profile directory, one run at a time. The directory of the
/// sign-in holds a second copy of its token file. Both copies get the one
/// that expires later when the lease starts and when it ends, a panic
/// included; a run that was killed is made up for by the next one.
pub(crate) struct LoginLease {
    /// The profile the runs share.
    pub(crate) profile: PathBuf,
    /// The two token files: that of the sign-in and that of the profile.
    copies: [PathBuf; 2],
    /// Locked while the lease lasts.
    _lock: File,
}

impl LoginLease {
    /// Takes the login of `home` and `profile`, whose token is at `file` in
    /// both. The lock is the file beside the profile with `.lock` behind its
    /// name.
    pub(crate) fn take(home: &Path, profile: &Path, file: &str) -> Self {
        let mut lock = profile.as_os_str().to_owned();
        lock.push(".lock");
        let lock = lock_within(&PathBuf::from(lock), LEASE_WAIT)
            .expect("the login should be free to lease");
        let copies = [home.join(file), profile.join(file)];
        for copy in &copies {
            let _ = fs::remove_file(copy.with_extension(SYNC_EXTENSION));
        }
        sync_copies(&copies).expect("the two copies of the login should sync");
        let lease = Self {
            profile: profile.to_owned(),
            copies,
            _lock: lock,
        };
        eprintln!("login leased; its token expires at {:?}", lease.expiry());
        lease
    }

    /// When the token of the profile expires, as the file has it.
    pub(crate) fn expiry(&self) -> Option<String> {
        let token = Token::read(&self.copies[1]).expect("the token file should read")?;
        Some(token.expiry)
    }

    /// How long the token of the profile is still good; nothing for one that
    /// has expired.
    pub(crate) fn time_left(&self) -> Duration {
        let expiry = self.expiry().and_then(|expiry| unix_time(&expiry));
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        expiry.unwrap_or_default().saturating_sub(now)
    }
}

/// The unix time of an RFC 3339 UTC instant from 1970 on, in whole seconds.
fn unix_time(expiry: &str) -> Option<Duration> {
    let order = utc_order(expiry)?;
    let part = |from: usize, to: usize| order[from..to].parse::<u64>().ok();
    let (year, month, day) = (part(0, 4)?, part(5, 7)?, part(8, 10)?);
    // Years that begin in March, so that a leap day is the last of its year.
    let (y, m) = if month > 2 {
        (year, month - 3)
    } else {
        (year.checked_sub(1)?, month + 9)
    };
    let days = y * 365 + y / 4 - y / 100 + y / 400 + (m * 153 + 2) / 5 + day.checked_sub(1)?;
    let seconds = part(11, 13)? * 3600 + part(14, 16)? * 60 + part(17, 19)?;
    // 719,468 days from the first of March of the year 0 to 1970.
    Some(Duration::from_secs(
        days.checked_sub(719_468)? * 86_400 + seconds,
    ))
}

impl Drop for LoginLease {
    fn drop(&mut self) {
        let synced = sync_copies(&self.copies);
        eprintln!("login given back; its copies synced: {synced:?}");
        if !std::thread::panicking() {
            synced.expect("the two copies of the login should sync");
        }
    }
}

/// Opens and locks a file, with a limit on the wait for another holder.
fn lock_within(path: &Path, limit: Duration) -> io::Result<File> {
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)?;
    let start = Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(TryLockError::WouldBlock) if start.elapsed() < limit => {
                std::thread::sleep(Duration::from_millis(200));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// A token file that can still log in: it has a refresh token.
struct Token {
    bytes: Vec<u8>,
    expiry: String,
    /// The expiry in a form that sorts by time.
    order: String,
}

impl Token {
    /// `None` for a file that is missing, broken off or without a refresh
    /// token. An expiry in another form than UTC is an error: the two copies
    /// could not be told apart by age then.
    fn read(path: &Path) -> io::Result<Option<Self>> {
        let bytes = match fs::read(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            read => read?,
        };
        let login: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let field = |name: &str| {
            login["token"][name]
                .as_str()
                .filter(|text| !text.is_empty())
        };
        if field("refresh_token").is_none() {
            return Ok(None);
        }
        let expiry = field("expiry").unwrap_or_default().to_owned();
        let order = utc_order(&expiry).ok_or_else(|| {
            io::Error::other(format!("no UTC token expiry in {}", path.display()))
        })?;
        Ok(Some(Self {
            bytes,
            expiry,
            order,
        }))
    }
}

/// An RFC 3339 UTC instant with its fraction filled up to nanoseconds, so
/// that later ones sort behind earlier ones.
fn utc_order(expiry: &str) -> Option<String> {
    let instant = expiry.strip_suffix('Z')?;
    let (seconds, fraction) = instant.split_once('.').unwrap_or((instant, ""));
    let shape: String = seconds
        .chars()
        .map(|c| if c.is_ascii_digit() { '0' } else { c })
        .collect();
    let digits = fraction.len() <= 9 && fraction.bytes().all(|b| b.is_ascii_digit());
    (shape == "0000-00-00T00:00:00" && digits).then(|| format!("{seconds}.{fraction:0<9}"))
}

/// Replaces the copy that expires earlier, or that cannot log in, by the
/// other one. Fails and changes nothing when neither can log in.
fn sync_copies(copies: &[PathBuf; 2]) -> io::Result<()> {
    let [a, b] = [Token::read(&copies[0])?, Token::read(&copies[1])?];
    let (token, older) = match (a, b) {
        (None, None) => return Err(io::Error::other("no copy of the login can log in")),
        (Some(a), Some(b)) if a.order == b.order => return Ok(()),
        (Some(a), Some(b)) if a.order < b.order => (b, &copies[0]),
        (Some(a), _) => (a, &copies[1]),
        (None, Some(b)) => (b, &copies[0]),
    };
    replace_file(older, &token.bytes)
}

/// Writes a file of mode 0600 whole or not at all.
fn replace_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().expect("a token file has a parent");
    fs::create_dir_all(dir)?;
    let temp = path.with_extension(SYNC_EXTENSION);
    let written = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&temp)
        .and_then(|mut file| {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, path));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written?;
    File::open(dir)?.sync_all()
}
