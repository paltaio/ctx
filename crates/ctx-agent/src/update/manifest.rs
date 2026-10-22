//! The release manifest: its fields, its version rule and the artifact for
//! the running target.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Deserializer};

/// The only manifest format this version reads.
const FORMAT: u64 = 1;
const NAME: &str = "ctx-agent";

/// A release version: three decimal integers, compared left to right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    major: u64,
    minor: u64,
    patch: u64,
}

impl Version {
    /// Reads `MAJOR.MINOR.PATCH`, each part within u64 and without a
    /// leading zero. Anything else, a pre-release or build part included,
    /// is refused.
    pub fn parse(text: &str) -> Result<Self, ManifestError> {
        let invalid = || ManifestError::Version(text.to_owned());
        let mut parts = text.split('.').map(|part| {
            let digits = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
            let leading_zero = part.len() > 1 && part.starts_with('0');
            if !digits || leading_zero {
                return None;
            }
            part.parse::<u64>().ok()
        });
        let (Some(Some(major)), Some(Some(minor)), Some(Some(patch)), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(invalid());
        };
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Why a manifest is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestError {
    /// A missing required field, a wrong JSON type, or a body that is not
    /// JSON.
    Invalid(String),
    Format(u64),
    Name(String),
    Version(String),
    Duplicate(String),
    NoArtifact(String),
    Size(String),
    Sha256(String),
    Compression(String),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid manifest: {reason}"),
            Self::Format(format) => write!(f, "unsupported manifest format {format}"),
            Self::Name(name) => write!(f, "invalid manifest: name is {name:?}, not \"{NAME}\""),
            Self::Version(version) => write!(f, "invalid manifest version {version}"),
            Self::Duplicate(target) => write!(f, "duplicate artifact for {target}"),
            Self::NoArtifact(target) => write!(f, "no artifact for {target}"),
            Self::Size(target) => write!(f, "invalid size for {target}: 0"),
            Self::Sha256(target) => write!(f, "invalid sha256 for {target}"),
            Self::Compression(value) => write!(f, "unsupported compression {value}"),
        }
    }
}

impl std::error::Error for ManifestError {}

#[derive(Deserialize)]
struct Header {
    format: u64,
}

#[derive(Deserialize)]
struct Body {
    name: String,
    version: String,
    artifacts: Vec<RawArtifact>,
}

#[derive(Debug, Deserialize)]
struct RawArtifact {
    target: String,
    url: String,
    size: u64,
    sha256: String,
    #[serde(default, deserialize_with = "present")]
    compression: Option<String>,
}

/// An optional field that, when present, must be a string.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

/// A manifest whose fields have the right types, its version parsed.
#[derive(Debug)]
pub(super) struct Manifest {
    pub(super) version: Version,
    artifacts: Vec<RawArtifact>,
}

/// The artifact for the running target, its values checked. `url` is as
/// the manifest wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Artifact {
    pub(super) url: String,
    pub(super) size: u64,
    pub(super) sha256: String,
}

impl Manifest {
    /// Reads the format first, so a later format is named as such whatever
    /// its other fields hold. Unknown fields are ignored.
    pub(super) fn parse(bytes: &[u8]) -> Result<Self, ManifestError> {
        let invalid = |e: serde_json::Error| ManifestError::Invalid(e.to_string());
        let header: Header = serde_json::from_slice(bytes).map_err(invalid)?;
        if header.format != FORMAT {
            return Err(ManifestError::Format(header.format));
        }
        let body: Body = serde_json::from_slice(bytes).map_err(invalid)?;
        if body.name != NAME {
            return Err(ManifestError::Name(body.name));
        }
        let version = Version::parse(&body.version)?;
        let mut targets = HashSet::new();
        if let Some(twice) = body
            .artifacts
            .iter()
            .find(|artifact| !targets.insert(artifact.target.as_str()))
        {
            return Err(ManifestError::Duplicate(twice.target.clone()));
        }
        Ok(Self {
            version,
            artifacts: body.artifacts,
        })
    }

    /// The artifact whose target is exactly `target`, with its size, hash
    /// and compression checked.
    pub(super) fn select(&self, target: &str) -> Result<Artifact, ManifestError> {
        let Some(found) = self.artifacts.iter().find(|a| a.target == target) else {
            return Err(ManifestError::NoArtifact(target.to_owned()));
        };
        if found.size == 0 {
            return Err(ManifestError::Size(target.to_owned()));
        }
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if found.sha256.len() != 64 || !found.sha256.bytes().all(hex) {
            return Err(ManifestError::Sha256(target.to_owned()));
        }
        match found.compression.as_deref() {
            None | Some("none") => {}
            Some(other) => return Err(ManifestError::Compression(other.to_owned())),
        }
        Ok(Artifact {
            url: found.url.clone(),
            size: found.size,
            sha256: found.sha256.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const TARGET: &str = "mipsel-unknown-linux-musl";
    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn manifest() -> Value {
        json!({
            "format": 1,
            "name": "ctx-agent",
            "version": "0.2.0",
            "released": "2026-11-02T10:00:00Z",
            "artifacts": [
                {"target": TARGET, "url": "ctx-agent-mipsel", "size": 1_432_640,
                 "sha256": SHA, "compression": "none"},
                {"target": "mips-unknown-linux-musl", "url": "ctx-agent-mips",
                 "size": 0, "sha256": "not hex", "compression": "xz"}
            ]
        })
    }

    fn parse(value: &Value) -> Result<Manifest, ManifestError> {
        Manifest::parse(value.to_string().as_bytes())
    }

    fn edited(edit: impl FnOnce(&mut Value)) -> Result<Manifest, ManifestError> {
        let mut value = manifest();
        edit(&mut value);
        parse(&value)
    }

    fn version(text: &str) -> Version {
        Version::parse(text).expect("valid version")
    }

    #[test]
    fn the_crate_version_follows_the_version_rule() {
        Version::parse(env!("CARGO_PKG_VERSION")).expect("the crate version parses");
    }

    #[test]
    fn versions_are_three_plain_integers() {
        assert_eq!(version("0.2.0").to_string(), "0.2.0");
        assert_eq!(
            version("18446744073709551615.0.10").to_string(),
            "18446744073709551615.0.10"
        );
        for bad in [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-rc.1",
            "1.2.3+b5",
            "v1.2.3",
            "1..3",
            "1.2.",
            " 1.2.3",
            "1.+2.3",
            "18446744073709551616.0.0",
        ] {
            assert_eq!(
                Version::parse(bad),
                Err(ManifestError::Version(bad.to_owned())),
                "{bad:?}"
            );
        }
        assert_eq!(
            ManifestError::Version("1.2".into()).to_string(),
            "invalid manifest version 1.2"
        );
    }

    #[test]
    fn newer_means_a_greater_tuple_left_to_right() {
        assert!(version("0.2.0") > version("0.1.9"));
        assert!(version("1.0.0") > version("0.99.99"));
        assert!(version("0.1.10") > version("0.1.9"));
        assert!(version("0.1.0") <= version("0.1.0"));
        assert!(version("0.1.0") <= version("0.2.0"));
    }

    #[test]
    fn the_running_target_selects_its_artifact() {
        let manifest = parse(&manifest()).expect("valid manifest");
        assert_eq!(manifest.version, version("0.2.0"));
        assert_eq!(
            manifest.select(TARGET),
            Ok(Artifact {
                url: "ctx-agent-mipsel".into(),
                size: 1_432_640,
                sha256: SHA.into(),
            })
        );
        assert_eq!(
            manifest.select("mipsel-unknown-linux-gnu"),
            Err(ManifestError::NoArtifact("mipsel-unknown-linux-gnu".into()))
        );
        assert_eq!(
            ManifestError::NoArtifact("x".into()).to_string(),
            "no artifact for x"
        );
    }

    fn remove(value: &mut Value, key: &str) {
        if let Some(object) = value.as_object_mut() {
            object.remove(key);
        }
    }

    #[test]
    fn compression_may_be_absent() {
        let manifest =
            edited(|m| remove(&mut m["artifacts"][0], "compression")).expect("valid manifest");
        assert!(manifest.select(TARGET).is_ok());
    }

    #[test]
    fn only_the_selected_artifact_gets_value_checks() {
        let manifest = parse(&manifest()).expect("valid manifest");
        let other = "mips-unknown-linux-musl";
        assert_eq!(
            manifest.select(other),
            Err(ManifestError::Size(other.into()))
        );
        let check = |field: &str, value: Value| {
            edited(|m| m["artifacts"][0][field] = value)
                .expect("types are right")
                .select(TARGET)
        };
        assert_eq!(
            check("size", json!(0)),
            Err(ManifestError::Size(TARGET.into()))
        );
        for sha in [&SHA[1..], &SHA.to_uppercase(), &format!("{}g", &SHA[1..])] {
            assert_eq!(
                check("sha256", json!(sha)),
                Err(ManifestError::Sha256(TARGET.into())),
                "{sha}"
            );
        }
        assert_eq!(
            check("compression", json!("gzip")),
            Err(ManifestError::Compression("gzip".into()))
        );
        assert_eq!(
            ManifestError::Compression("gzip".into()).to_string(),
            "unsupported compression gzip"
        );
        assert_eq!(
            ManifestError::Sha256(TARGET.into()).to_string(),
            format!("invalid sha256 for {TARGET}")
        );
    }

    #[test]
    fn a_later_format_is_named_whatever_else_it_holds() {
        assert_eq!(
            parse(&json!({"format": 2, "artifacts": "elsewhere"})).map(drop),
            Err(ManifestError::Format(2))
        );
        assert_eq!(
            ManifestError::Format(2).to_string(),
            "unsupported manifest format 2"
        );
    }

    #[test]
    fn missing_fields_and_wrong_types_are_invalid() {
        let invalid = |result: Result<Manifest, ManifestError>| match result {
            Err(ManifestError::Invalid(reason)) => reason,
            other => unreachable!("expected an invalid manifest, got {other:?}"),
        };
        for field in ["format", "name", "version", "artifacts"] {
            let reason = invalid(edited(|m| remove(m, field)));
            assert!(
                reason.contains(&format!("missing field `{field}`")),
                "{reason}"
            );
        }
        for field in ["target", "url", "size", "sha256"] {
            let reason = invalid(edited(|m| remove(&mut m["artifacts"][1], field)));
            assert!(
                reason.contains(&format!("missing field `{field}`")),
                "{reason}"
            );
        }
        for (field, value) in [
            ("size", json!("1432640")),
            ("size", json!(-1)),
            ("size", json!(1.5)),
            ("url", json!(7)),
            ("compression", json!(null)),
        ] {
            invalid(edited(|m| m["artifacts"][1][field] = value));
        }
        invalid(edited(|m| m["format"] = json!("1")));
        invalid(edited(|m| m["artifacts"] = json!({})));
        invalid(Manifest::parse(b"not json"));
        assert!(
            ManifestError::Invalid("x".into())
                .to_string()
                .starts_with("invalid manifest: ")
        );
    }

    #[test]
    fn released_and_unknown_fields_are_not_read() {
        edited(|m| {
            m["released"] = json!(5);
            m["signature"] = json!({"alg": "ed25519"});
            m["artifacts"][0]["extra"] = json!([1]);
        })
        .expect("valid manifest");
    }

    #[test]
    fn name_version_and_duplicates() {
        assert_eq!(
            edited(|m| m["name"] = json!("ctx")).map(drop),
            Err(ManifestError::Name("ctx".into()))
        );
        assert_eq!(
            edited(|m| m["version"] = json!("0.2.0-beta")).map(drop),
            Err(ManifestError::Version("0.2.0-beta".into()))
        );
        assert_eq!(
            edited(|m| m["artifacts"][1]["target"] = json!(TARGET)).map(drop),
            Err(ManifestError::Duplicate(TARGET.into()))
        );
        assert_eq!(
            ManifestError::Duplicate(TARGET.into()).to_string(),
            format!("duplicate artifact for {TARGET}")
        );
    }
}
