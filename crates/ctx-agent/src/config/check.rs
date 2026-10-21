//! Checks shared by the config file and inline providers: outbound URLs,
//! request headers and profile names.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};

use rustls::pki_types::ServerName;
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
    /// A port that is not a number from 0 to 65535.
    Port,
    /// A user name or password in the URL.
    UserInfo,
    /// A `wss` host that a certificate cannot name.
    ServerName,
}

impl fmt::Display for UrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed => f.write_str("not an absolute URL with a host"),
            Self::Scheme { secure, plain } => write!(f, "the scheme must be {secure} or {plain}"),
            Self::PlainText { scheme } => {
                write!(f, "{scheme} needs a loopback host or allow_http = true")
            }
            Self::Port => f.write_str("the port is not a number from 0 to 65535"),
            Self::UserInfo => f.write_str(
                "the URL carries a user name or password; put credentials in connect.headers",
            ),
            Self::ServerName => f.write_str("the host is not a valid TLS server name"),
        }
    }
}

impl std::error::Error for UrlError {}

/// Checks a provider `base_url` or an update URL: `https` passes, `http`
/// passes for a loopback host or when `allow_http` is set.
pub fn check_http_url(url: &str, allow_http: bool) -> Result<(), UrlError> {
    check_url(url, "https", "http", allow_http).map(drop)
}

/// Checks a connect-out URL and returns what a dial needs from it: `wss`
/// passes when its host can be named by a certificate, `ws` passes for a
/// loopback host or when `allow_http` is set. The URL carries no user info,
/// and a port is a number from 0 to 65535.
pub fn check_ws_url(url: &str, allow_http: bool) -> Result<WsUrl, UrlError> {
    let (uri, secure) = check_url(url, "wss", "ws", allow_http)?;
    let authority = uri.authority().map_or("", |a| a.as_str());
    if authority.contains('@') {
        return Err(UrlError::UserInfo);
    }
    if has_bad_port(&uri, authority) {
        return Err(UrlError::Port);
    }
    let host = uri.host().unwrap_or_default().to_owned();
    let server_name = if secure {
        Some(ServerName::try_from(bare(&host).to_owned()).map_err(|_| UrlError::ServerName)?)
    } else {
        None
    };
    let (port, authority) = match uri.port() {
        Some(port) => (port.as_u16(), format!("{host}:{}", port.as_str())),
        None => (if secure { 443 } else { 80 }, host.clone()),
    };
    let path = match uri.path() {
        "" => "/",
        path => path,
    };
    let path = match uri.query() {
        Some(query) => format!("{path}?{query}"),
        None => path.to_owned(),
    };
    Ok(WsUrl {
        text: url.to_owned(),
        server_name,
        host,
        port,
        authority,
        path,
    })
}

/// A connect-out URL that passed [`check_ws_url`], read from its text as
/// written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsUrl {
    text: String,
    /// The name the certificate must carry; `None` for `ws`.
    server_name: Option<ServerName<'static>>,
    /// As in the URL: an IPv6 address keeps its brackets.
    host: String,
    port: u16,
    /// The `Host` header: the host, and the port when the URL has one.
    authority: String,
    /// The request target: the path, `/` when empty, and the query.
    path: String,
}

impl WsUrl {
    /// The URL as configured.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn server_name(&self) -> Option<&ServerName<'static>> {
        self.server_name.as_ref()
    }

    /// The host without the brackets of an IPv6 address.
    pub fn host(&self) -> &str {
        bare(&self.host)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn authority(&self) -> &str {
        &self.authority
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

/// The scheme, host and port: never the path or query, which may carry
/// credentials.
impl fmt::Display for WsUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scheme = if self.server_name.is_some() {
            "wss"
        } else {
            "ws"
        };
        write!(f, "{scheme}://{}:{}", self.host, self.port)
    }
}

/// Whether the authority names a port that the parse dropped because it is
/// not a `u16`. An empty port, as in `ws://h:/`, is the default one.
fn has_bad_port(uri: &Uri, authority: &str) -> bool {
    let port_text = match authority.rsplit_once(']') {
        Some((_, after)) => after.strip_prefix(':'),
        None => authority.rsplit_once(':').map(|(_, port)| port),
    };
    port_text.is_some_and(|text| !text.is_empty()) && uri.port().is_none()
}

fn bare(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host)
}

/// The parsed URL, and whether its scheme is the secure one.
fn check_url(
    url: &str,
    secure: &'static str,
    plain: &'static str,
    allow_http: bool,
) -> Result<(Uri, bool), UrlError> {
    let uri: Uri = url.parse().map_err(|_| UrlError::Malformed)?;
    let (Some(scheme), Some(host)) = (uri.scheme_str(), uri.host()) else {
        return Err(UrlError::Malformed);
    };
    if host.is_empty() {
        return Err(UrlError::Malformed);
    }
    if scheme.eq_ignore_ascii_case(secure) {
        return Ok((uri, true));
    }
    if !scheme.eq_ignore_ascii_case(plain) {
        return Err(UrlError::Scheme { secure, plain });
    }
    if allow_http || is_loopback_host(host) {
        Ok((uri, false))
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
        assert!(check_ws_url("wss://fleet.example/agents/connect", false).is_ok());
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
        assert!(check_ws_url("ws://127.0.0.1:9000/connect", false).is_ok());
    }

    fn ws(url: &str) -> WsUrl {
        check_ws_url(url, true).expect("a connect-out URL")
    }

    #[test]
    fn connect_out_urls_keep_their_text_as_written() {
        let u = ws("wss://fleet.example/agents/connect?site=7");
        assert!(u.server_name().is_some());
        assert_eq!(u.port(), 443);
        assert_eq!(u.authority(), "fleet.example");
        assert_eq!(u.path(), "/agents/connect?site=7");
        assert_eq!(u.to_string(), "wss://fleet.example:443");
        assert_eq!(u.as_str(), "wss://fleet.example/agents/connect?site=7");

        let u = ws("WS://127.0.0.1:7000");
        assert!(u.server_name().is_none());
        assert_eq!((u.host(), u.port()), ("127.0.0.1", 7000));
        assert_eq!(u.authority(), "127.0.0.1:7000");
        assert_eq!(u.path(), "/");

        let u = ws("ws://[::1]:80/a/../b?x");
        assert_eq!(u.host(), "::1");
        assert_eq!(u.authority(), "[::1]:80");
        assert_eq!(u.path(), "/a/../b?x");
        assert_eq!(ws("ws://h").port(), 80);
        assert_eq!(ws("ws://h:/").port(), 80);
        assert!(ws("wss://[::1]/").server_name().is_some());
    }

    #[test]
    fn connect_out_ports_are_numbers_that_fit_16_bits() {
        for url in [
            "ws://127.0.0.1:70000/",
            "wss://h:4430x/",
            "ws://h:8x/",
            "ws://[::1]:65536/",
        ] {
            assert_eq!(check_ws_url(url, true), Err(UrlError::Port), "{url}");
        }
        assert_eq!(ws("ws://h:65535/").port(), 65535);
        assert_eq!(ws("ws://h:0/").port(), 0);
    }

    #[test]
    fn connect_out_urls_carry_no_user_info() {
        for url in [
            "wss://user:secret@fleet.example/c",
            "ws://user@127.0.0.1:9/",
        ] {
            assert_eq!(check_ws_url(url, true), Err(UrlError::UserInfo), "{url}");
        }
    }

    #[test]
    fn wss_hosts_must_be_tls_server_names() {
        assert_eq!(
            check_ws_url("wss://bad_name!/", false),
            Err(UrlError::ServerName)
        );
        assert!(check_ws_url("ws://bad_name/", true).is_ok());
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
