//! The listener token at `<config_dir>/token`: `cta_` and 64 lowercase hex
//! digits on one line. `serve` creates it when it is absent and refuses to
//! start when it is malformed or readable by anyone but the process uid.

use std::fmt;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::config::{Exposed, check_private};

const PREFIX: &str = "cta_";
const RANDOM_BYTES: usize = 32;
const TMP_RANDOM_BYTES: usize = 8;
const FILE_LEN: usize = PREFIX.len() + 2 * RANDOM_BYTES + 1;

pub struct Token(String);

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(..)")
    }
}

impl Token {
    pub fn path(config_dir: &Path) -> PathBuf {
        config_dir.join("token")
    }

    /// Reads the token, first creating the directory (mode 0700) and the
    /// file (mode 0600) when they are absent. A new token is written to
    /// `token.tmp.<16 random hex digits>` and hard-linked to `token`, so
    /// `token` never exists without its contents; when another process links
    /// first, its token is read.
    pub fn load_or_create(config_dir: &Path) -> Result<Self, TokenError> {
        let path = Self::path(config_dir);
        match Self::load(&path) {
            Err(TokenError::Read { source, .. }) if source.kind() == io::ErrorKind::NotFound => {}
            loaded => return loaded,
        }
        match Self::create(config_dir, &path) {
            Err(TokenError::Create { source, .. })
                if source.kind() == io::ErrorKind::AlreadyExists =>
            {
                Self::load(&path)
            }
            created => created,
        }
    }

    /// Reads an existing token file.
    pub fn load(path: &Path) -> Result<Self, TokenError> {
        let read = |source| TokenError::Read {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(read)?;
        check_private(path, &file.metadata().map_err(read)?).map_err(TokenError::Exposed)?;
        let mut bytes = Vec::with_capacity(FILE_LEN);
        file.take(FILE_LEN as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(read)?;
        let well_formed = bytes.len() == FILE_LEN
            && bytes.starts_with(PREFIX.as_bytes())
            && bytes[PREFIX.len()..FILE_LEN - 1]
                .iter()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            && bytes[FILE_LEN - 1] == b'\n';
        if !well_formed {
            return Err(TokenError::Malformed {
                path: path.to_owned(),
            });
        }
        let text = String::from_utf8_lossy(&bytes[..FILE_LEN - 1]).into_owned();
        Ok(Self(text))
    }

    fn create(config_dir: &Path, path: &Path) -> Result<Self, TokenError> {
        let token = generate().map_err(TokenError::Random)?;
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(config_dir)
            .map_err(|source| create_error(config_dir, source))?;
        let mut tmp_name = String::from("token.tmp.");
        push_random_hex::<TMP_RANDOM_BYTES>(&mut tmp_name).map_err(TokenError::Random)?;
        let tmp = config_dir.join(tmp_name);
        let linked = write_new(&tmp, format!("{token}\n").as_bytes())
            .map_err(|source| create_error(&tmp, source))
            .and_then(|()| fs::hard_link(&tmp, path).map_err(|source| create_error(path, source)));
        let _ = fs::remove_file(&tmp);
        linked?;
        File::open(config_dir)
            .and_then(|dir| dir.sync_all())
            .map_err(|source| create_error(config_dir, source))?;
        Ok(Self(token))
    }

    /// Compares a presented token in time that depends only on its length.
    pub fn matches(&self, presented: &str) -> bool {
        let (ours, theirs) = (self.0.as_bytes(), presented.as_bytes());
        if ours.len() != theirs.len() {
            return false;
        }
        let diff = ours
            .iter()
            .zip(theirs)
            .fold(0u8, |acc, (a, b)| std::hint::black_box(acc | (a ^ b)));
        diff == 0
    }
}

/// Writes and syncs a new file with mode 0600.
fn write_new(path: &Path, contents: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(contents)?;
    file.sync_all()
}

fn create_error(path: &Path, source: io::Error) -> TokenError {
    TokenError::Create {
        path: path.to_owned(),
        source,
    }
}

fn generate() -> Result<String, getrandom::Error> {
    let mut token = String::with_capacity(FILE_LEN - 1);
    token.push_str(PREFIX);
    push_random_hex::<RANDOM_BYTES>(&mut token)?;
    Ok(token)
}

/// Appends `N` random bytes as `2 * N` lowercase hex digits.
fn push_random_hex<const N: usize>(out: &mut String) -> Result<(), getrandom::Error> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; N];
    getrandom::fill(&mut bytes)?;
    for b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0xf)]));
    }
    Ok(())
}

/// A token that cannot be read or created; every variant is a start
/// failure (exit 2).
#[derive(Debug)]
pub enum TokenError {
    Random(getrandom::Error),
    Create { path: PathBuf, source: io::Error },
    Read { path: PathBuf, source: io::Error },
    Exposed(Exposed),
    Malformed { path: PathBuf },
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Random(e) => write!(f, "cannot generate a token: {e}"),
            Self::Create { path, source } => {
                write!(f, "cannot create {}: {source}", path.display())
            }
            Self::Read { path, source } => write!(f, "cannot read {}: {source}", path.display()),
            Self::Exposed(exposed) => write!(f, "{exposed}"),
            Self::Malformed { path } => write!(
                f,
                "{} is not cta_ and 64 lowercase hex digits on one line; delete it and start \
                 again to make a new token",
                path.display()
            ),
        }
    }
}

impl std::error::Error for TokenError {}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    use super::*;
    use crate::config::Exposure;

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).expect("path exists").mode() & 0o7777
    }

    #[test]
    fn first_start_creates_the_directory_and_a_private_token() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path().join("etc/ctx-agent");
        let token = Token::load_or_create(&dir).expect("token is created");
        assert_eq!(mode(&dir), 0o700);
        let path = Token::path(&dir);
        assert_eq!(mode(&path), 0o600);
        let text = fs::read_to_string(&path).expect("token file");
        assert_eq!(text.len(), 69);
        assert!(text.starts_with("cta_") && text.ends_with('\n'));
        assert!(
            text[4..68]
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        );
        assert!(token.matches(text.trim_end()));

        let again = Token::load_or_create(&dir).expect("existing token loads");
        assert!(again.matches(text.trim_end()));
        assert_eq!(fs::read_to_string(&path).expect("token file"), text);
    }

    #[test]
    fn stale_temporary_file_does_not_block_creation() {
        let tmp = tempfile::tempdir().expect("temp dir");
        fs::write(tmp.path().join("token.tmp.0123456789abcdef"), "cta_").expect("write stale file");
        let token = Token::load_or_create(tmp.path()).expect("token is created");
        let path = Token::path(tmp.path());
        let text = fs::read_to_string(&path).expect("token file");
        assert!(token.matches(text.trim_end()));
        assert_eq!(mode(&path), 0o600);
        let mut names: Vec<_> = fs::read_dir(tmp.path())
            .expect("list dir")
            .map(|entry| entry.expect("dir entry").file_name())
            .collect();
        names.sort();
        assert_eq!(names, ["token", "token.tmp.0123456789abcdef"]);
    }

    #[test]
    fn generated_tokens_differ() {
        let a = generate().expect("randomness");
        let b = generate().expect("randomness");
        assert_ne!(a, b);
    }

    #[test]
    fn malformed_token_is_refused() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let path = Token::path(tmp.path());
        let good = format!("cta_{}\n", "0a".repeat(32));
        for text in [
            String::new(),
            good.trim_end().to_owned(),
            good.to_uppercase().replace("CTA_", "cta_"),
            good.replace("cta_", "ctb_"),
            format!("{good}\n"),
            format!("cta_{}\n", "0a".repeat(31)),
        ] {
            fs::write(&path, &text).expect("write token");
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("chmod");
            assert_matches!(
                Token::load_or_create(tmp.path()),
                Err(TokenError::Malformed { .. }),
                "{text:?}"
            );
        }
        fs::write(&path, &good).expect("write token");
        assert!(
            Token::load(&path)
                .expect("good token")
                .matches(good.trim_end())
        );
    }

    #[test]
    fn token_open_to_group_or_others_is_refused() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let path = Token::path(tmp.path());
        fs::write(&path, format!("cta_{}\n", "f".repeat(64))).expect("write token");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("chmod");
        let err = Token::load_or_create(tmp.path()).expect_err("exposed token is refused");
        assert_matches!(
            &err,
            TokenError::Exposed(Exposed {
                problem: Exposure::Mode(0o644),
                ..
            })
        );
        let message = err.to_string();
        assert!(message.contains("chmod 600") && message.contains(&*path.to_string_lossy()));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).expect("chmod");
        assert!(Token::load(&path).is_ok());
    }

    #[test]
    fn comparison_needs_the_exact_token() {
        let token = Token(format!("cta_{}", "ab".repeat(32)));
        assert!(token.matches(&format!("cta_{}", "ab".repeat(32))));
        assert!(!token.matches(&format!("cta_{}", "ab".repeat(31) + "ac")));
        assert!(!token.matches(&format!("cta_{}", "ab".repeat(31))));
        assert!(!token.matches(""));
        assert_eq!(format!("{token:?}"), "Token(..)");
    }
}
