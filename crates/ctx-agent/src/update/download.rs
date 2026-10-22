//! The two GET requests of an update and the artifact URL they dial.

use std::io::Read;
use std::time::Duration;

use ureq::Body;

use super::UpdateError;
use crate::provider::http;

/// The whole manifest exchange, connect included.
const MANIFEST_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const MANIFEST_MAX: u64 = 1 << 20;
const ARTIFACT_CONNECT: Duration = Duration::from_secs(15);
const ARTIFACT_HEAD: Duration = Duration::from_secs(30);
const ARTIFACT_BODY: Duration = Duration::from_mins(10);

/// The manifest's bytes.
pub(super) fn manifest(url: &str) -> Result<Vec<u8>, UpdateError> {
    let agent = http::agent(|c| c.timeout_global(Some(MANIFEST_TIMEOUT)));
    let body = get(&agent, url)?;
    let mut bytes = Vec::new();
    body.into_reader()
        .take(MANIFEST_MAX + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| UpdateError::Fetch {
            url: url.to_owned(),
            reason: e.to_string(),
        })?;
    if bytes.len() as u64 > MANIFEST_MAX {
        return Err(UpdateError::ManifestTooLarge);
    }
    Ok(bytes)
}

/// The artifact's body, read as the caller reads it.
pub(super) fn artifact(url: &str) -> Result<impl Read, UpdateError> {
    let agent = http::agent(|c| {
        c.timeout_connect(Some(ARTIFACT_CONNECT))
            .timeout_recv_response(Some(ARTIFACT_HEAD))
            .timeout_recv_body(Some(ARTIFACT_BODY))
    });
    Ok(get(&agent, url)?.into_reader())
}

/// A GET with no body whose answer must be 200.
fn get(agent: &ureq::Agent, url: &str) -> Result<Body, UpdateError> {
    let response = agent.get(url).call().map_err(|e| UpdateError::Fetch {
        url: url.to_owned(),
        reason: http::error_text(&e),
    })?;
    let (parts, body) = response.into_parts();
    let status = parts.status.as_u16();
    if status == 200 {
        return Ok(body);
    }
    let location = parts
        .status
        .is_redirection()
        .then(|| parts.headers.get("location"))
        .flatten()
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    Err(UpdateError::Status {
        url: url.to_owned(),
        status,
        location,
    })
}

/// Resolves an artifact URL against the manifest URL: a value with a `:`
/// before its first `/`, `?` or `#` is absolute, one starting with `/`
/// replaces the
/// manifest URL's path, query and fragment, and any other replaces what
/// follows the last `/` of the manifest URL's path. Authority-relative
/// values and relative values with `.` or `..` segments are refused.
pub(super) fn resolve(manifest: &str, artifact: &str) -> Result<String, UpdateError> {
    let unsupported = || UpdateError::ArtifactUrl(artifact.to_owned());
    let scheme_end = artifact.find(['/', '?', '#']).unwrap_or(artifact.len());
    if artifact[..scheme_end].contains(':') {
        return Ok(artifact.to_owned());
    }
    if artifact.starts_with("//") {
        return Err(unsupported());
    }
    let path_end = artifact.find(['?', '#']).unwrap_or(artifact.len());
    if artifact[..path_end]
        .split('/')
        .any(|segment| segment == "." || segment == "..")
    {
        return Err(unsupported());
    }
    // The manifest URL passed the outbound URL check, so it has a scheme
    // and an authority.
    let authority_start = manifest.find("://").map_or(0, |i| i + 3);
    let authority_end = manifest[authority_start..]
        .find(['/', '?', '#'])
        .map_or(manifest.len(), |i| authority_start + i);
    let origin = &manifest[..authority_end];
    if artifact.starts_with('/') {
        return Ok(format!("{origin}{artifact}"));
    }
    let rest = &manifest[authority_end..];
    let path = &rest[..rest.find(['?', '#']).unwrap_or(rest.len())];
    let directory = path.rfind('/').map_or("/", |i| &path[..=i]);
    Ok(format!("{origin}{directory}{artifact}"))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::config::{UrlError, check_http_url};

    const MANIFEST: &str = "https://dl.example/ctx-agent/0.2.0/manifest.json?token=1#top";

    fn resolved(artifact: &str) -> String {
        resolve(MANIFEST, artifact).expect("resolves")
    }

    #[test]
    fn an_absolute_url_is_used_as_written() {
        for url in [
            "https://cdn.example/a/../b",
            "http://10.0.0.1/x",
            "ftp://h/x",
            "urn:x",
        ] {
            assert_eq!(resolved(url), url);
        }
    }

    #[test]
    fn a_colon_after_the_path_starts_is_relative() {
        assert_eq!(
            resolved("ctx-agent?t=10:00"),
            "https://dl.example/ctx-agent/0.2.0/ctx-agent?t=10:00"
        );
        assert_eq!(
            resolved("ctx-agent#at:1"),
            "https://dl.example/ctx-agent/0.2.0/ctx-agent#at:1"
        );
        assert_matches!(
            check_http_url(&resolved("urn:x"), true),
            Err(UrlError::Malformed | UrlError::Scheme { .. })
        );
    }

    #[test]
    fn a_rooted_path_replaces_path_query_and_fragment() {
        assert_eq!(
            resolved("/bin/ctx-agent"),
            "https://dl.example/bin/ctx-agent"
        );
        assert_eq!(resolved("/bin/a:b?x=1"), "https://dl.example/bin/a:b?x=1");
        assert_eq!(
            resolve("http://127.0.0.1:8080?q", "/a").expect("resolves"),
            "http://127.0.0.1:8080/a"
        );
    }

    #[test]
    fn a_relative_path_replaces_the_last_segment() {
        assert_eq!(
            resolved("ctx-agent-mipsel-unknown-linux-musl"),
            "https://dl.example/ctx-agent/0.2.0/ctx-agent-mipsel-unknown-linux-musl"
        );
        assert_eq!(
            resolved("bin/ctx-agent?sig=2"),
            "https://dl.example/ctx-agent/0.2.0/bin/ctx-agent?sig=2"
        );
        assert_eq!(
            resolve("https://dl.example/releases/", "a").expect("resolves"),
            "https://dl.example/releases/a"
        );
        assert_eq!(
            resolve("https://dl.example", "a").expect("resolves"),
            "https://dl.example/a"
        );
        assert_eq!(
            resolve("https://dl.example?x#y", "a").expect("resolves"),
            "https://dl.example/a"
        );
    }

    #[test]
    fn authority_relative_and_dot_segments_are_refused() {
        for url in [
            "//cdn.example/a",
            "./a",
            "../a",
            "a/./b",
            "a/..",
            "/a/../b",
            ".",
        ] {
            let err = resolve(MANIFEST, url).expect_err(url);
            assert_eq!(err.to_string(), format!("unsupported artifact url {url}"));
        }
        assert_eq!(
            resolved("a/b?x=..&y=."),
            "https://dl.example/ctx-agent/0.2.0/a/b?x=..&y=."
        );
        assert_eq!(resolved("..a"), "https://dl.example/ctx-agent/0.2.0/..a");
    }
}
