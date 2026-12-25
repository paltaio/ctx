//! `credentials.json`: the inline providers a session's records reference,
//! keys included, mode 0600.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize, Serializer};

use super::{
    CREDENTIALS, CREDENTIALS_TMP, StoreError, StoreErrorKind, io_error, remove_if_present, sync_dir,
};
use crate::protocol::InlineProvider;

/// A per-session credentials entry id: a decimal string from 1, in the
/// file's keys and in the records that reference an entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CredId(u64);

impl CredId {
    pub fn new(id: u64) -> Self {
        Self(id)
    }

    pub fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for CredId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Serialize for CredId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for CredId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CredVisitor;

        impl Visitor<'_> for CredVisitor {
            type Value = CredId;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a decimal credentials id")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<CredId, E> {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(E::invalid_value(de::Unexpected::Str(v), &self));
                }
                v.parse()
                    .map(CredId)
                    .map_err(|_| E::invalid_value(de::Unexpected::Str(v), &self))
            }
        }

        deserializer.deserialize_str(CredVisitor)
    }
}

/// The entries of `credentials.json`.
pub type Credentials = BTreeMap<CredId, InlineProvider>;

/// Reads the file; `None` when it does not exist.
pub(super) fn read(dir: &Path) -> Result<Option<Credentials>, StoreError> {
    let path = dir.join(CREDENTIALS);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(&path)(e)),
    };
    serde_json::from_slice(&bytes)
        .and_then(serde_json::from_value)
        .map(Some)
        .map_err(|e| io_error(&path)(io::Error::new(io::ErrorKind::InvalidData, e)))
}

/// Replaces the file: a new temp file with mode 0600, written and synced,
/// renamed over the file, then the directory synced.
pub(super) fn write(dir: &Path, entries: &Credentials) -> Result<(), StoreError> {
    let tmp = dir.join(CREDENTIALS_TMP);
    let path = dir.join(CREDENTIALS);
    let mut text = serde_json::to_vec(entries).map_err(StoreErrorKind::Encode)?;
    text.push(b'\n');
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut file| {
            file.write_all(&text)?;
            file.sync_all()
        })
        .map_err(io_error(&tmp))
        .and_then(|()| fs::rename(&tmp, &path).map_err(io_error(&path)));
    if let Err(err) = written {
        let _ = remove_if_present(&tmp);
        return Err(err);
    }
    sync_dir(dir)
}
