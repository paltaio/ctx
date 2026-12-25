//! The TLS client configuration of the process, shared by the connect-out
//! link and provider requests. It is built at its first use, which logs
//! the trust roots in use.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use rustls::crypto::{CryptoProvider, KeyProvider};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::sign::SigningKey;
use rustls::{CertificateError, ClientConfig, RootCertStore};

use crate::log;

/// A handshake that failed because the certificate is not valid yet by the
/// system clock, which read `now`. A device whose clock reads earlier than
/// this binary's build date sees this until its clock is set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClockBehind {
    pub now: String,
}

impl ClockBehind {
    /// `Some` when `e` is a `NotValidYet` certificate error.
    pub(crate) fn of(e: &rustls::Error) -> Option<Self> {
        match e {
            rustls::Error::InvalidCertificate(
                CertificateError::NotValidYet | CertificateError::NotValidYetContext { .. },
            ) => Some(Self {
                now: crate::store::now(),
            }),
            _ => None,
        }
    }
}

impl fmt::Display for ClockBehind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TLS certificate not yet valid: the system clock reads {}; set the clock or wait \
             for NTP",
            self.now
        )
    }
}

impl std::error::Error for ClockBehind {}

/// Read when `SSL_CERT_FILE` is unset or unreadable.
const SYSTEM_BUNDLE: &str = "/etc/ssl/certs/ca-certificates.crt";

static CONFIG: OnceLock<Result<Arc<ClientConfig>, rustls::Error>> = OnceLock::new();

/// A client configuration on the ring provider, trusting the roots of
/// [`roots`]; the same one for every caller in the process.
pub(crate) fn client_config() -> Result<Arc<ClientConfig>, rustls::Error> {
    CONFIG.get_or_init(build).clone()
}

fn build() -> Result<Arc<ClientConfig>, rustls::Error> {
    let file = std::env::var_os("SSL_CERT_FILE").map(PathBuf::from);
    let provider = Arc::new(CryptoProvider {
        key_provider: &NoClientKeys,
        ..rustls::crypto::ring::default_provider()
    });
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots(file.as_deref(), Path::new(SYSTEM_BUNDLE)))
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// Refuses every private key: no connection presents a client certificate,
/// and the ring loader would link the whole signing side of ring.
#[derive(Debug)]
struct NoClientKeys;

impl KeyProvider for NoClientKeys {
    fn load_private_key(
        &self,
        _: PrivateKeyDer<'static>,
    ) -> Result<Arc<dyn SigningKey>, rustls::Error> {
        Err(rustls::Error::General(
            "client keys are not supported".to_owned(),
        ))
    }
}

/// The first source that is readable and holds at least one certificate:
/// `file` (`SSL_CERT_FILE`), then `system`, then the roots built into the
/// binary. Without built-in roots the store is empty and every handshake
/// fails. The source used is logged.
fn roots(file: Option<&Path>, system: &Path) -> RootCertStore {
    if let Some(file) = file {
        match bundle(file) {
            Ok(store) => return store,
            Err(problem) => log::warn(format_args!(
                "SSL_CERT_FILE {}: {problem}; trying {}",
                file.display(),
                system.display()
            )),
        }
    }
    if let Ok(store) = bundle(system) {
        return store;
    }
    embedded_roots()
}

/// The certificates of a PEM file, when it has any.
fn bundle(path: &Path) -> Result<RootCertStore, String> {
    let pem = fs::read(path).map_err(|e| format!("cannot read it: {e}"))?;
    let mut store = RootCertStore::empty();
    let (added, _) = store
        .add_parsable_certificates(CertificateDer::pem_slice_iter(&pem).filter_map(Result::ok));
    if added == 0 {
        return Err("it holds no certificate".to_owned());
    }
    log::info(format_args!(
        "TLS roots: {}, certificates: {added}",
        path.display()
    ));
    Ok(store)
}

#[cfg(feature = "embedded-roots")]
fn embedded_roots() -> RootCertStore {
    log::info("TLS roots: built-in roots");
    RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    }
}

#[cfg(not(feature = "embedded-roots"))]
fn embedded_roots() -> RootCertStore {
    log::warn("TLS roots: none found; every TLS connection will fail");
    RootCertStore::empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ca() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/test-ca.pem")
    }

    #[test]
    fn the_first_bundle_with_a_certificate_is_used() {
        let dir = tempfile::tempdir().expect("temp dir");
        let empty = dir.path().join("empty.pem");
        fs::write(&empty, "not a certificate").expect("write");
        let missing = dir.path().join("missing.pem");
        assert_eq!(roots(Some(&ca()), &missing).len(), 1);
        assert_eq!(roots(Some(&empty), &ca()).len(), 1);
        assert_eq!(roots(Some(&missing), &ca()).len(), 1);
        assert_eq!(roots(None, &ca()).len(), 1);
        assert_eq!(roots(Some(&empty), &missing).len(), embedded_roots().len());
    }

    #[test]
    fn only_a_not_yet_valid_certificate_names_the_clock() {
        let early = ClockBehind::of(&rustls::Error::InvalidCertificate(
            CertificateError::NotValidYet,
        ))
        .expect("not valid yet");
        let text = early.to_string();
        assert!(
            text.starts_with(&format!(
                "TLS certificate not yet valid: the system clock reads {}",
                early.now
            )),
            "{text}"
        );
        assert!(text.ends_with("; set the clock or wait for NTP"), "{text}");
        let expired = rustls::Error::InvalidCertificate(CertificateError::Expired);
        assert_eq!(ClockBehind::of(&expired), None);
    }

    #[cfg(feature = "embedded-roots")]
    #[test]
    fn the_built_in_roots_are_loaded() {
        assert!(embedded_roots().len() > 100);
    }
}
