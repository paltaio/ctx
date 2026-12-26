//! `ctx-agent update`: fetches the release manifest and replaces the
//! running binary with the artifact for its target.
//!
//! The new binary is staged in the running binary's directory, checked
//! against the manifest's size and SHA-256, run once with `version`, and
//! renamed over the old one. Every failure leaves the old binary in place
//! and removes the staged file.

mod download;
mod manifest;
mod replace;

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

pub use manifest::{ManifestError, Version};
pub use replace::TestRunError;

use crate::config::{ConfigError, ConfigFile, Reader, UrlError, check_http_url};
use crate::{TARGET, VERSION, version_line};
use manifest::Manifest;
use replace::Staged;

/// What the command line asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Install when the manifest version is newer.
    Install,
    /// Report both versions and install nothing.
    Check,
    /// Install whatever the manifest version.
    Force,
}

#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub config: Option<&'a Path>,
    pub url: Option<&'a str>,
    pub mode: Mode,
}

/// A run that ended well. `Display` gives the line for stdout.
#[derive(Debug)]
pub enum Report {
    Available {
        current: Version,
        available: Version,
    },
    UpToDate(Version),
    Updated {
        old: Version,
        new: Version,
        /// The binary's directory, when syncing it after the rename failed.
        unsynced: Option<(PathBuf, io::Error)>,
    },
}

impl Report {
    /// The line for stderr after the result line, when there is one.
    pub fn warning(&self) -> Option<String> {
        match self {
            Self::Updated {
                unsynced: Some((dir, e)),
                ..
            } => Some(format!("warning: fsync of {} failed: {e}", dir.display())),
            _ => None,
        }
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Available { current, available } => {
                write!(f, "current {current}, available {available}")
            }
            Self::UpToDate(version) => write!(f, "up to date ({version})"),
            Self::Updated { old, new, .. } => {
                write!(f, "updated {old} -> {new}; restart ctx-agent to run it")
            }
        }
    }
}

/// A failed run. Nothing was replaced.
#[derive(Debug)]
pub enum UpdateError {
    Config(ConfigError),
    NoUrl,
    /// The manifest URL from `source` (`--url` or `update.url`) is neither
    /// `https` nor `http` to a loopback host or with `update.allow_http`.
    ManifestUrl {
        source: &'static str,
        url: String,
        reason: UrlError,
    },
    Exe(io::Error),
    /// `current_exe` names a file that is no longer linked.
    Replaced,
    Fetch {
        url: String,
        reason: String,
    },
    Status {
        url: String,
        status: u16,
        location: Option<String>,
    },
    ManifestTooLarge,
    Manifest(ManifestError),
    /// Authority-relative, or relative with a dot segment.
    ArtifactUrl(String),
    /// The resolved artifact URL is neither `https` nor `http` to a
    /// loopback host or with `update.allow_http`.
    ArtifactUrlRefused {
        url: String,
        reason: UrlError,
    },
    ReadOnly(PathBuf),
    NoSpace {
        dir: PathBuf,
        free: u64,
        needed: u64,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
    TooLarge {
        size: u64,
    },
    Size {
        got: u64,
        expected: u64,
    },
    Hash {
        got: String,
        expected: String,
    },
    TestRun(TestRunError),
    Rename {
        path: PathBuf,
        source: io::Error,
    },
}

impl UpdateError {
    /// Usage and configuration errors exit 2; the rest exit 1.
    pub fn is_usage(&self) -> bool {
        matches!(
            self,
            Self::Config(_) | Self::NoUrl | Self::ManifestUrl { .. }
        )
    }
}

impl From<ConfigError> for UpdateError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<ManifestError> for UpdateError {
    fn from(e: ManifestError) -> Self {
        Self::Manifest(e)
    }
}

impl fmt::Display for UpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "{e}"),
            Self::NoUrl => f.write_str("no update URL configured"),
            Self::ManifestUrl {
                source,
                url,
                reason,
            } => write!(f, "{source} {url}: {reason}"),
            Self::Exe(e) => write!(f, "cannot find the running binary: {e}"),
            Self::Replaced => f.write_str("the running binary was replaced; run update again"),
            Self::Fetch { url, reason } => write!(f, "{url}: {reason}"),
            Self::Status {
                url,
                status,
                location,
            } => {
                write!(f, "{url}: HTTP {status}")?;
                match location {
                    Some(location) => write!(f, ", redirects to {location}"),
                    None => Ok(()),
                }
            }
            Self::ManifestTooLarge => write!(
                f,
                "manifest is larger than {} MiB",
                download::MANIFEST_MAX >> 20
            ),
            Self::Manifest(e) => write!(f, "{e}"),
            Self::ArtifactUrl(url) => write!(f, "unsupported artifact url {url}"),
            Self::ArtifactUrlRefused { url, reason } => write!(f, "artifact url {url}: {reason}"),
            Self::ReadOnly(dir) => write!(f, "{}: read-only filesystem (EROFS)", dir.display()),
            Self::NoSpace { dir, free, needed } => {
                write!(f, "{}: {free} bytes free, {needed} needed", dir.display())
            }
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::TooLarge { size } => write!(f, "artifact is larger than {size} bytes"),
            Self::Size { got, expected } => {
                write!(f, "artifact is {got} bytes, expected {expected}")
            }
            Self::Hash { got, expected } => {
                write!(f, "artifact sha256 is {got}, expected {expected}")
            }
            Self::TestRun(e) => write!(f, "new binary failed its test run: {e}"),
            Self::Rename { path, source } => {
                write!(f, "cannot replace {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for UpdateError {}

/// Runs `update`. `warn` takes each stderr line written before the result.
///
/// # Panics
///
/// If the crate's own version does not follow the release version rule,
/// which a unit test rules out.
pub fn run(request: &Request<'_>, warn: &mut dyn FnMut(&str)) -> Result<Report, UpdateError> {
    let file = ConfigFile::locate(request.config, Reader::Update)?;
    let config = file.load()?.update;
    if let Some(warning) = config.public_key_warning() {
        warn(warning);
    }
    let (source, url) = match (request.url, config.url.as_deref()) {
        (Some(url), _) => ("--url", url),
        (None, Some(url)) => ("update.url", url),
        (None, None) => return Err(UpdateError::NoUrl),
    };
    check_http_url(url, config.allow_http).map_err(|reason| UpdateError::ManifestUrl {
        source,
        url: url.to_owned(),
        reason,
    })?;
    let binary = replace::binary_path(std::env::current_exe())?;
    let manifest = Manifest::parse(&download::manifest(url)?)?;
    let current =
        Version::parse(VERSION).expect("the crate version follows the release version rule");
    let artifact = manifest.select(TARGET)?;
    let artifact_url = download::resolve(url, &artifact.url)?;
    check_http_url(&artifact_url, config.allow_http).map_err(|reason| {
        UpdateError::ArtifactUrlRefused {
            url: artifact_url.clone(),
            reason,
        }
    })?;
    let available = manifest.version;
    match request.mode {
        Mode::Check => return Ok(Report::Available { current, available }),
        Mode::Install if available <= current => {
            return Ok(Report::UpToDate(current));
        }
        Mode::Install | Mode::Force => {}
    }
    let dir = replace::directory(&binary);
    replace::remove_stale(dir);
    replace::check_space(dir, artifact.size)?;
    let body = download::artifact(&artifact_url)?;
    let staged = Staged::write(dir, body, &artifact_url, artifact.size, &artifact.sha256)?;
    let expected = version_line(available);
    replace::test_run(staged.path(), &expected, replace::TEST_RUN).map_err(UpdateError::TestRun)?;
    let unsynced = staged.replace(&binary)?.map(|e| (dir.to_owned(), e));
    Ok(Report::Updated {
        old: current,
        new: available,
        unsynced,
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn version(text: &str) -> Version {
        Version::parse(text).expect("valid version")
    }

    #[test]
    fn result_lines() {
        let available = Report::Available {
            current: version("0.1.0"),
            available: version("0.2.0"),
        };
        assert_eq!(available.to_string(), "current 0.1.0, available 0.2.0");
        assert_eq!(available.warning(), None);
        assert_eq!(
            Report::UpToDate(version("0.1.0")).to_string(),
            "up to date (0.1.0)"
        );
        let updated = Report::Updated {
            old: version("0.1.0"),
            new: version("0.2.0"),
            unsynced: Some(("/usr/bin".into(), io::Error::from_raw_os_error(5))),
        };
        assert_eq!(
            updated.to_string(),
            "updated 0.1.0 -> 0.2.0; restart ctx-agent to run it"
        );
        let warning = updated.warning().expect("warning");
        assert!(
            warning.starts_with("warning: fsync of /usr/bin failed: "),
            "{warning}"
        );
    }

    #[test]
    fn a_redirect_names_its_location() {
        let status = |status, location: Option<&str>| UpdateError::Status {
            url: "https://h/m.json".into(),
            status,
            location: location.map(str::to_owned),
        };
        assert_eq!(status(404, None).to_string(), "https://h/m.json: HTTP 404");
        assert_eq!(
            status(302, Some("https://cdn/m.json")).to_string(),
            "https://h/m.json: HTTP 302, redirects to https://cdn/m.json"
        );
    }

    #[test]
    fn usage_errors_are_the_config_and_the_manifest_url() {
        let dir = tempfile::tempdir().expect("temp dir");
        let empty = dir.path().join("empty.toml");
        std::fs::write(&empty, "").expect("write");
        let request = |url| Request {
            config: Some(&empty),
            url,
            mode: Mode::Check,
        };
        let mut warnings = Vec::new();
        let mut warn = |w: &str| warnings.push(w.to_owned());
        let err = run(
            &Request {
                config: Some(Path::new("/nonexistent/ctx-agent/config.toml")),
                url: Some("https://example.com/m.json"),
                mode: Mode::Check,
            },
            &mut warn,
        )
        .expect_err("missing explicit config");
        assert_matches!(err, UpdateError::Config(ConfigError::Read { .. }));
        assert!(err.is_usage());
        let err = run(&request(None), &mut warn).expect_err("no URL");
        assert_eq!(err.to_string(), "no update URL configured");
        assert!(err.is_usage());
        let err =
            run(&request(Some("http://example.com/m.json")), &mut warn).expect_err("plain http");
        assert!(err.is_usage());
        assert!(
            err.to_string()
                .starts_with("--url http://example.com/m.json: "),
            "{err}"
        );
        let err = run(&request(Some("http://127.0.0.1:1/m.json")), &mut warn)
            .expect_err("nothing listens");
        assert!(!err.is_usage(), "{err}");
        assert!(
            err.to_string().starts_with("http://127.0.0.1:1/m.json: "),
            "{err}"
        );

        let config = dir.path().join("config.toml");
        std::fs::write(&config, "[update\nurl = 1\n").expect("write");
        let request = Request {
            config: Some(&config),
            url: Some("https://example.com/m.json"),
            mode: Mode::Check,
        };
        let err = run(&request, &mut warn).expect_err("malformed config");
        assert_matches!(err, UpdateError::Config(ConfigError::Syntax { .. }));
        assert!(err.is_usage());
        assert!(warnings.is_empty());
    }

    #[test]
    fn a_public_key_warns_before_anything_else() {
        let dir = tempfile::tempdir().expect("temp dir");
        let config = dir.path().join("config.toml");
        std::fs::write(&config, "[update]\npublic_key = \"AAAA\"\n").expect("write");
        let mut warnings = Vec::new();
        let err = run(
            &Request {
                config: Some(&config),
                url: None,
                mode: Mode::Install,
            },
            &mut |w| warnings.push(w.to_owned()),
        )
        .expect_err("no URL");
        assert_matches!(err, UpdateError::NoUrl);
        assert_eq!(
            warnings,
            ["warning: update.public_key is set; this version does not verify signatures"]
        );
    }
}
