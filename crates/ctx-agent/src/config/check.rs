//! Checks shared by the config file and inline providers: outbound URLs,
//! request headers and profile names.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};

use ureq::http::Uri;

/// Why an outbound URL is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlError {
    /// Not an absolute URL with a host.
    Malformed,
    /// Neither the secure nor the plain-text scheme.
    Scheme {
        secure: &'static str,
        plain: &'static str,
    },
    /// A plain-text URL to a host that is not loopback.
    PlainText { scheme: &'static str },
}

impl fmt::Display for UrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed => f.write_str("not an absolute URL with a host"),
            Self::Scheme { secure, plain } => write!(f, "the scheme must be {secure} or {plain}"),
            Self::PlainText { scheme } => {
                write!(f, "{scheme} needs a loopback host or allow_http = true")
            }
        }
    }
}

impl std::error::Error for UrlError {}

/// Checks a provider `base_url` or an update URL: `https` passes, `http`
/// passes for a loopback host or when `allow_http` is set.
pub fn check_http_url(url: &str, allow_http: bool) -> Result<(), UrlError> {
    check_url(url, "https", "http", allow_http)
}

/// Checks a connect-out URL: `wss` passes, `ws` passes for a loopback host
/// or when `allow_http` is set.
pub fn check_ws_url(url: &str, allow_http: bool) -> Result<(), UrlError> {
    check_url(url, "wss", "ws", allow_http)
}

fn check_url(
    url: &str,
    secure: &'static str,
    plain: &'static str,
    allow_http: bool,
) -> Result<(), UrlError> {
    let uri: Uri = url.parse().map_err(|_| UrlError::Malformed)?;
    let (Some(scheme), Some(host)) = (uri.scheme_str(), uri.host()) else {
        return Err(UrlError::Malformed);
    };
    if host.is_empty() {
        return Err(UrlError::Malformed);
    }
    if scheme.eq_ignore_ascii_case(secure) {
        return Ok(());
    }
    if !scheme.eq_ignore_ascii_case(plain) {
        return Err(UrlError::Scheme { secure, plain });
    }
    if allow_http || is_loopback_host(host) {
        Ok(())
    } else {
        Err(UrlError::PlainText { scheme: plain })
    }
}

/// `localhost` in any ASCII case, an address in 127.0.0.0/8, or `[::1]`,
/// read from the URL text alone.
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
        || host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .and_then(|h| h.parse::<Ipv6Addr>().ok())
            == Some(Ipv6Addr::LOCALHOST)
}

/// Why a request header is refused. The value is never part of the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderError {
    Name,
    Reserved,
    Value,
    Duplicate,
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Name => "a header name is one or more of A-Z, a-z, 0-9 and !#$%&'*+-.^_`|~",
            Self::Reserved => "this header belongs to the HTTP or WebSocket layer",
            Self::Value => "the value contains CR, LF or NUL",
            Self::Duplicate => "another header in this table has the same name in a different case",
        })
    }
}

impl std::error::Error for HeaderError {}

const WEBSOCKET_PREFIX: &str = "sec-websocket-";

const RESERVED_HEADERS: [&str; 5] = [
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "upgrade",
];

/// Checks an extra request header from the config file or an inline
/// provider.
pub fn check_header(name: &str, value: &str) -> Result<(), HeaderError> {
    let token = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
    if name.is_empty() || !name.bytes().all(token) {
        return Err(HeaderError::Name);
    }
    let reserved = RESERVED_HEADERS
        .iter()
        .any(|r| name.eq_ignore_ascii_case(r))
        || name
            .get(..WEBSOCKET_PREFIX.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(WEBSOCKET_PREFIX));
    if reserved {
        return Err(HeaderError::Reserved);
    }
    check_header_value(value)
}

/// Checks one headers table, such as `connect.headers`, a profile's
/// `headers` or an inline provider's `headers`: every entry passes
/// [`check_header`], and no two names are equal ignoring ASCII case. The
/// error carries the name of the first entry that fails.
pub fn check_headers(headers: &BTreeMap<String, String>) -> Result<(), (&str, HeaderError)> {
    let mut seen = HashSet::new();
    for (name, value) in headers {
        check_header(name, value).map_err(|e| (name.as_str(), e))?;
        if !seen.insert(name.to_ascii_lowercase()) {
            return Err((name, HeaderError::Duplicate));
        }
    }
    Ok(())
}

/// Checks a value sent in a header, which must not break request framing.
pub fn check_header_value(value: &str) -> Result<(), HeaderError> {
    if value.contains(['\r', '\n', '\0']) {
        Err(HeaderError::Value)
    } else {
        Ok(())
    }
}

/// Matches `^[a-z0-9_-]{1,64}$`. `inline` matches too; callers reject it
/// where a configured profile is meant.
pub fn is_profile_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secure_schemes_always_pass() {
        assert_eq!(check_http_url("https://api.anthropic.com", false), Ok(()));
        assert_eq!(check_http_url("HTTPS://api.openai.com/v1", false), Ok(()));
        assert_eq!(
            check_ws_url("wss://fleet.example/agents/connect", false),
            Ok(())
        );
    }

    #[test]
    fn plain_text_needs_loopback_or_allow_http() {
        for url in [
            "http://localhost:11434/v1",
            "http://LocalHost/v1",
            "http://127.0.0.1:8080",
            "http://127.200.3.4/",
            "http://[::1]:11434/v1",
        ] {
            assert_eq!(check_http_url(url, false), Ok(()), "{url}");
        }
        for url in [
            "http://10.0.0.5:11434/v1",
            "http://localhost.example/v1",
            "http://[::2]/",
            "http://128.0.0.1/",
        ] {
            assert_eq!(
                check_http_url(url, false),
                Err(UrlError::PlainText { scheme: "http" }),
                "{url}"
            );
            assert_eq!(check_http_url(url, true), Ok(()), "{url}");
        }
        assert_eq!(
            check_ws_url("ws://fleet.example/connect", false),
            Err(UrlError::PlainText { scheme: "ws" })
        );
        assert_eq!(check_ws_url("ws://127.0.0.1:9000/connect", false), Ok(()));
    }

    #[test]
    fn other_schemes_and_relative_urls_fail() {
        assert_eq!(
            check_http_url("ftp://example.com", true),
            Err(UrlError::Scheme {
                secure: "https",
                plain: "http"
            })
        );
        assert_eq!(
            check_ws_url("https://fleet.example", true),
            Err(UrlError::Scheme {
                secure: "wss",
                plain: "ws"
            })
        );
        for url in ["api.anthropic.com", "/v1", "", "https://"] {
            assert_eq!(
                check_http_url(url, true),
                Err(UrlError::Malformed),
                "{url:?}"
            );
        }
    }

    #[test]
    fn header_names_are_tokens_and_values_have_no_framing_bytes() {
        assert_eq!(check_header("X-OpenRouter-Title", "glkvm"), Ok(()));
        assert_eq!(check_header("Authorization", "Bearer a b"), Ok(()));
        for name in ["", "X Title", "X:Title", "Ünï"] {
            assert_eq!(check_header(name, "v"), Err(HeaderError::Name), "{name:?}");
        }
        for value in ["a\rb", "a\nb", "a\0b"] {
            assert_eq!(check_header("X-A", value), Err(HeaderError::Value));
            assert_eq!(check_header_value(value), Err(HeaderError::Value));
        }
        for name in [
            "Host",
            "content-length",
            "Transfer-Encoding",
            "CONNECTION",
            "Upgrade",
            "Sec-WebSocket-Key",
            "sec-websocket-protocol",
        ] {
            assert_eq!(
                check_header(name, "v"),
                Err(HeaderError::Reserved),
                "{name}"
            );
        }
    }

    #[test]
    fn header_names_in_one_table_differ_ignoring_case() {
        let table = |names: &[&str]| -> BTreeMap<String, String> {
            names
                .iter()
                .map(|n| ((*n).to_owned(), "v".to_owned()))
                .collect()
        };
        assert_eq!(check_headers(&table(&["X-A", "X-B"])), Ok(()));
        assert_eq!(
            check_headers(&table(&["X-A", "X-B", "x-a"])),
            Err(("x-a", HeaderError::Duplicate))
        );
        assert_eq!(
            check_headers(&table(&["X-A", "X B"])),
            Err(("X B", HeaderError::Name))
        );
    }

    #[test]
    fn profile_names() {
        assert!(is_profile_name("open-router_2"));
        assert!(is_profile_name(&"a".repeat(64)));
        for name in ["", "OpenAI", "a.b", "a b", &"a".repeat(65)] {
            assert!(!is_profile_name(name), "{name:?}");
        }
    }
}
