//! The TLS client configuration of the process, shared by the connect-out
//! link and provider requests. It is built at its first use, which logs
//! the trust roots in use.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use rustls::pki_types::CertificateDer;
use rustls::pki_types::pem::PemObject;
use rustls::{ClientConfig, RootCertStore};

use crate::log;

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
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots(file.as_deref(), Path::new(SYSTEM_BUNDLE)))
        .with_no_client_auth();
    Ok(Arc::new(config))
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

    #[cfg(feature = "embedded-roots")]
    #[test]
    fn the_built_in_roots_are_loaded() {
        assert!(embedded_roots().len() > 100);
    }
}
