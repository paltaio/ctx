//! The egress policy: which hosts and ports sandbox-originated traffic
//! may reach. One session's policy is composed from the provider domains
//! of the engines it can run, a mode, an allow list, and a deny list;
//! both the `ctx fetch` helper and the egress proxy consult the same
//! type, so the two enforcement points cannot diverge.
//!
//! Evaluation order for any target, in every mode: provider domains
//! (always allowed, immune to deny), then deny, then the mode - `open`
//! allows any host on any port, `allowlist` requires an allow entry.
//! Allow entries are bare hosts (CONNECT pinned to 443), `host:port`
//! (CONNECT to exactly that port; 443 needs its own entry), or
//! `*.wildcards` matching the apex and subdomains at any depth; a bare
//! `*` flips the effective mode to `open`. Deny entries share the
//! grammar minus `*`: a bare deny blocks every port on both proxy
//! paths, a ported deny blocks exactly that `host:port` pair on both.
//! Allow-entry ports constrain CONNECT only; plain-HTTP forwards accept
//! any port of an allowed host.
//!
//! Base-URL env values declared by adapters extend a session's allow
//! surface as [`EnvAdmission`]s: an https URL admits CONNECT to its
//! host and port, an http URL admits only the plain-HTTP forward path
//! to its host. Deny still wins over both.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The two egress modes: `allowlist` admits only allow-entry matches,
/// `open` admits any host the deny list does not name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EgressMode {
    #[default]
    Allowlist,
    Open,
}

/// Why the policy refused a target. `Display` is the contract wording
/// both the proxy's 403 bodies and the fetch helper's denials carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgressRefusal {
    /// The host matches no allow entry in allowlist mode.
    NotAllowlisted { host: String },
    /// A deny entry names the target; `target` is the host, or
    /// `host:port` when the matching entry carried a port.
    Denied { target: String },
    /// The host is allowed but no entry admits this CONNECT port.
    PortRefused { host: String, port: u16 },
}

impl fmt::Display for EgressRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAllowlisted { host } => {
                write!(f, "domain {host} is not in the egress allowlist")
            }
            Self::Denied { target } => {
                write!(f, "domain {target} is denied by the egress policy")
            }
            Self::PortRefused { host, port } => {
                write!(f, "port {port} on {host} is not in the egress allowlist")
            }
        }
    }
}

/// One parsed allow or deny entry.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HostEntry {
    /// Lowercase host; for a wildcard, the suffix after `*.`.
    host: String,
    /// Whether the entry matches the apex and subdomains at any depth.
    wildcard: bool,
    /// An explicit port: on allow it admits CONNECT to exactly this
    /// port, on deny it blocks exactly this `host:port` pair.
    port: Option<u16>,
}

impl HostEntry {
    fn matches_host(&self, host: &str) -> bool {
        if self.wildcard {
            host == self.host
                || host
                    .strip_suffix(self.host.as_str())
                    .is_some_and(|prefix| prefix.ends_with('.'))
        } else {
            host == self.host
        }
    }
}

/// A validated entry: a host entry, or the bare `*` that flips the
/// effective mode to open.
enum Parsed {
    Star,
    Host(HostEntry),
}

/// One egress admission derived from an adapter-declared base-URL env
/// value: what the URL's scheme and authority grant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvAdmission {
    /// An https base URL: CONNECT to exactly this host and port.
    Connect { host: String, port: u16 },
    /// An http base URL: the plain-HTTP forward path to this host,
    /// port-agnostic like every forward; CONNECT is not admitted.
    Forward { host: String },
}

/// Derives the admission a base-URL env value grants: the URL's host,
/// with its explicit port or the scheme default (443 https, 80 http).
///
/// # Errors
///
/// Returns a message naming why the value can admit nothing: not a
/// URL, a raw brace, no host, or a scheme other than http and https.
pub fn admission_from_url(value: &str) -> Result<EnvAdmission, String> {
    // Not URL characters, and a config file can give them a meaning.
    if value.contains(['{', '}']) {
        return Err("url holds a brace; percent-encode it as %7B or %7D".to_owned());
    }
    let url = url::Url::parse(value.trim()).map_err(|e| format!("not a valid url: {e}"))?;
    let Some(host) = url.host_str() else {
        return Err("url has no host".to_owned());
    };
    let host = normalize(host);
    match url.scheme() {
        "https" => Ok(EnvAdmission::Connect {
            host,
            port: url.port().unwrap_or(DEFAULT_TLS_PORT),
        }),
        "http" => Ok(EnvAdmission::Forward { host }),
        other => Err(format!("scheme {other} admits nothing; use http or https")),
    }
}

/// A session's egress policy, consulted with a target host and port.
#[derive(Debug, Clone, Default)]
pub struct EgressPolicy {
    open: bool,
    /// Engine provider domains: always allowed, immune to deny.
    providers: HashSet<String>,
    allow: Vec<HostEntry>,
    /// Hosts admitted on the plain-HTTP forward path only, from
    /// http-scheme base-URL env values; CONNECT never consults them.
    forward: HashSet<String>,
    deny: Vec<HostEntry>,
}

/// The port a CONNECT tunnel may target under a bare allow entry.
const DEFAULT_TLS_PORT: u16 = 443;

impl EgressPolicy {
    /// Builds an allowlist-mode policy over the given entries with no
    /// deny list: the shape login sandboxes and provider-only sessions
    /// use. An entry the grammar rejects degrades to an exact-host
    /// entry, which at worst never matches.
    pub fn new(hosts: impl IntoIterator<Item = String>) -> Self {
        let mut policy = Self::default();
        for host in hosts {
            match parse_entry(&host) {
                Ok(Parsed::Star) => policy.open = true,
                Ok(Parsed::Host(entry)) => policy.allow.push(entry),
                Err(_) => policy.allow.push(HostEntry {
                    host: host.trim().to_ascii_lowercase(),
                    wildcard: false,
                    port: None,
                }),
            }
        }
        policy
    }

    /// Composes a full policy: provider domains (always allowed, immune
    /// to deny), the mode, and the allow and deny lists. A bare `*`
    /// among the allow entries flips the effective mode to open.
    ///
    /// # Errors
    ///
    /// Returns the first grammar violation; entries are expected to be
    /// pre-validated, so an error here is a caller bug surfaced legibly.
    pub fn compose(
        providers: impl IntoIterator<Item = String>,
        mode: EgressMode,
        allow: &[String],
        deny: &[String],
    ) -> Result<Self, String> {
        let mut policy = Self {
            open: mode == EgressMode::Open,
            providers: providers
                .into_iter()
                .map(|host| host.trim().to_ascii_lowercase())
                .collect(),
            allow: Vec::new(),
            forward: HashSet::new(),
            deny: Vec::new(),
        };
        for entry in allow {
            match parse_entry(entry)? {
                Parsed::Star => policy.open = true,
                Parsed::Host(entry) => policy.allow.push(entry),
            }
        }
        for entry in deny {
            match parse_entry(entry)? {
                Parsed::Star => return Err(format!("{entry} cannot be denied; name a host")),
                Parsed::Host(entry) => policy.deny.push(entry),
            }
        }
        Ok(policy)
    }

    /// Extends the allow surface with base-URL env admissions: a
    /// CONNECT admission becomes a bare allow entry at 443 and a ported
    /// one otherwise, a forward admission admits only the plain-HTTP
    /// forward path. Additive; deny still wins by evaluation order.
    pub fn admit_env(&mut self, admissions: &[EnvAdmission]) {
        for admission in admissions {
            match admission {
                EnvAdmission::Connect { host, port } => self.allow.push(HostEntry {
                    host: normalize(host),
                    wildcard: false,
                    port: (*port != DEFAULT_TLS_PORT).then_some(*port),
                }),
                EnvAdmission::Forward { host } => {
                    self.forward.insert(normalize(host));
                }
            }
        }
    }

    /// Checks a plain-HTTP forward target. Allow entries and env
    /// forward admissions admit the host on any port (entry ports
    /// constrain CONNECT only); deny entries are port-aware.
    ///
    /// # Errors
    ///
    /// Returns the refusal whose `Display` is the denial wording.
    pub fn check_forward(&self, host: &str, port: u16) -> Result<(), EgressRefusal> {
        let host = normalize(host);
        if self.providers.contains(&host) {
            return Ok(());
        }
        self.check_deny(&host, port)?;
        if self.open
            || self.forward.contains(&host)
            || self.allow.iter().any(|entry| entry.matches_host(&host))
        {
            return Ok(());
        }
        Err(EgressRefusal::NotAllowlisted { host })
    }

    /// Checks a tunnel target: CONNECT, and the fetch helper's https
    /// requests. In allowlist mode a bare entry admits port 443 only
    /// and a ported entry exactly its port; open mode admits any port.
    ///
    /// # Errors
    ///
    /// Returns the refusal whose `Display` is the denial wording.
    pub fn check_connect(&self, host: &str, port: u16) -> Result<(), EgressRefusal> {
        let host = normalize(host);
        let provider = self.providers.contains(&host);
        if !provider {
            self.check_deny(&host, port)?;
        }
        if self.open {
            return Ok(());
        }
        if provider && port == DEFAULT_TLS_PORT {
            return Ok(());
        }
        let mut host_allowed = provider;
        for entry in self.allow.iter().filter(|entry| entry.matches_host(&host)) {
            match entry.port {
                Some(allowed) if allowed == port => return Ok(()),
                None if port == DEFAULT_TLS_PORT => return Ok(()),
                Some(_) | None => host_allowed = true,
            }
        }
        if host_allowed {
            Err(EgressRefusal::PortRefused { host, port })
        } else {
            Err(EgressRefusal::NotAllowlisted { host })
        }
    }

    /// Applies the deny list: a bare match blocks every port, a ported
    /// match blocks exactly the target port. A bare match names the
    /// host in the refusal; a ported match names `host:port`.
    fn check_deny(&self, host: &str, port: u16) -> Result<(), EgressRefusal> {
        let mut ported_hit = false;
        for entry in self.deny.iter().filter(|entry| entry.matches_host(host)) {
            match entry.port {
                None => {
                    return Err(EgressRefusal::Denied {
                        target: host.to_owned(),
                    });
                }
                Some(denied) if denied == port => ported_hit = true,
                Some(_) => {}
            }
        }
        if ported_hit {
            return Err(EgressRefusal::Denied {
                target: format!("{host}:{port}"),
            });
        }
        Ok(())
    }
}

/// Checks an allow entry: a bare host, `host:port`, a `*.wildcard`
/// (optionally ported), or the bare `*`.
pub fn validate_allow_entry(entry: &str) -> Result<(), String> {
    parse_entry(entry).map(|_| ())
}

/// Checks a deny entry: the allow grammar minus the bare `*`, which
/// only means anything as an allow-everything entry.
pub fn validate_deny_entry(entry: &str) -> Result<(), String> {
    match parse_entry(entry)? {
        Parsed::Star => Err(format!("{entry} cannot be denied; name a host")),
        Parsed::Host(_) => Ok(()),
    }
}

/// Parses one entry against the grammar, rejecting anything a lookup
/// could never match with a message naming the entry.
fn parse_entry(entry: &str) -> Result<Parsed, String> {
    let entry = entry.trim();
    if entry.is_empty() {
        return Err("empty egress entry".to_owned());
    }
    if entry.contains('/') {
        return Err(format!(
            "{entry} carries a scheme or path; give a bare host"
        ));
    }
    let (host, port) = split_port(entry)?;
    if host == "*" {
        if port.is_some() {
            return Err(format!("{entry} pins a port to every host; name the host"));
        }
        return Ok(Parsed::Star);
    }
    let (host, wildcard) = match host.strip_prefix("*.") {
        Some(rest) => (rest, true),
        None => (host, false),
    };
    // A rooted FQDN names the same host; store it unrooted.
    let host = host.strip_suffix('.').unwrap_or(host);
    if host.is_empty() {
        return Err(format!("{entry} has no host"));
    }
    if host.contains('*') {
        return Err(format!(
            "{entry} has a wildcard beyond the leading label; only \"*.host\" is supported"
        ));
    }
    Ok(Parsed::Host(HostEntry {
        host: host.to_ascii_lowercase(),
        wildcard,
        port,
    }))
}

/// Splits an optional `:port` suffix off an entry, bracket-aware for
/// IPv6 literals. A colon suffix that is not a valid port is an error,
/// never silently part of the host.
fn split_port(entry: &str) -> Result<(&str, Option<u16>), String> {
    if let Some(rest) = entry.strip_prefix('[') {
        let Some((host, tail)) = rest.split_once(']') else {
            return Err(format!("{entry} has an unclosed bracket"));
        };
        return match tail.strip_prefix(':') {
            Some(port) => Ok((host, Some(parse_port(entry, port)?))),
            None if tail.is_empty() => Ok((host, None)),
            None => Err(format!("{entry} has trailing junk after the brackets")),
        };
    }
    match entry.rsplit_once(':') {
        // A second colon means a bare IPv6 literal, not a port split.
        Some((host, _)) if host.contains(':') => Ok((entry, None)),
        Some((host, port)) => Ok((host, Some(parse_port(entry, port)?))),
        None => Ok((entry, None)),
    }
}

fn parse_port(entry: &str, port: &str) -> Result<u16, String> {
    match port.parse::<u16>() {
        Ok(port) if port != 0 => Ok(port),
        _ => Err(format!("{entry} has an invalid port; expected 1-65535")),
    }
}

/// Reduces a queried host to the bare lowercase form entries store:
/// brackets stripped, one trailing dot (a rooted FQDN) dropped, case
/// folded. At most one dot comes off, so `.` and `..` stay unmatchable.
fn normalize(host: &str) -> String {
    let host = host.trim();
    let host = host
        .strip_prefix('[')
        .and_then(|rest| rest.split(']').next())
        .unwrap_or(host);
    let host = host.strip_suffix('.').unwrap_or(host);
    host.to_ascii_lowercase()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::{
        EgressMode, EgressPolicy, EgressRefusal, EnvAdmission, admission_from_url,
        validate_allow_entry, validate_deny_entry,
    };

    fn compose(mode: EgressMode, allow: &[&str], deny: &[&str]) -> EgressPolicy {
        EgressPolicy::compose(
            ["api.provider.test".to_owned()],
            mode,
            &allow.iter().map(ToString::to_string).collect::<Vec<_>>(),
            &deny.iter().map(ToString::to_string).collect::<Vec<_>>(),
        )
        .unwrap()
    }

    #[test]
    fn matching_is_host_exact_and_case_insensitive() {
        let policy = EgressPolicy::new(["API.Anthropic.com".to_owned(), "127.0.0.1".to_owned()]);
        assert!(policy.check_connect("api.anthropic.com", 443).is_ok());
        assert!(policy.check_connect("API.ANTHROPIC.COM", 443).is_ok());
        assert!(policy.check_forward("127.0.0.1", 9999).is_ok());
        assert!(policy.check_connect("anthropic.com", 443).is_err());
        assert!(policy.check_connect("sub.api.anthropic.com", 443).is_err());
    }

    #[test]
    fn a_wildcard_matches_the_apex_and_subdomains_at_any_depth() {
        let policy = compose(EgressMode::Allowlist, &["*.example.com"], &[]);
        assert!(policy.check_connect("example.com", 443).is_ok());
        assert!(policy.check_connect("api.example.com", 443).is_ok());
        assert!(policy.check_connect("a.b.example.com", 443).is_ok());
        assert!(policy.check_connect("badexample.com", 443).is_err());
        assert!(policy.check_connect("example.com.evil", 443).is_err());
    }

    #[test]
    fn a_bare_entry_pins_connect_to_443_and_forwards_to_any_port() {
        let policy = compose(EgressMode::Allowlist, &["example.com"], &[]);
        assert!(policy.check_connect("example.com", 443).is_ok());
        assert_eq!(
            policy.check_connect("example.com", 8443),
            Err(EgressRefusal::PortRefused {
                host: "example.com".to_owned(),
                port: 8443,
            })
        );
        assert!(policy.check_forward("example.com", 8080).is_ok());
    }

    #[test]
    fn a_ported_entry_admits_exactly_its_connect_port() {
        let policy = compose(EgressMode::Allowlist, &["example.com:8443"], &[]);
        assert!(policy.check_connect("example.com", 8443).is_ok());
        assert_eq!(
            policy.check_connect("example.com", 443),
            Err(EgressRefusal::PortRefused {
                host: "example.com".to_owned(),
                port: 443,
            })
        );
        // Ports are additive across entries; a bare entry restores 443.
        let policy = compose(
            EgressMode::Allowlist,
            &["example.com:8443", "example.com"],
            &[],
        );
        assert!(policy.check_connect("example.com", 8443).is_ok());
        assert!(policy.check_connect("example.com", 443).is_ok());
        // Entry ports never constrain plain-HTTP forwards.
        let policy = compose(EgressMode::Allowlist, &["example.com:8443"], &[]);
        assert!(policy.check_forward("example.com", 80).is_ok());
    }

    #[test]
    fn a_wildcard_entry_may_carry_a_port() {
        let policy = compose(EgressMode::Allowlist, &["*.example.com:8443"], &[]);
        assert!(policy.check_connect("api.example.com", 8443).is_ok());
        assert!(policy.check_connect("example.com", 8443).is_ok());
        assert!(policy.check_connect("api.example.com", 443).is_err());
    }

    #[test]
    fn open_mode_admits_any_host_and_any_port() {
        let policy = compose(EgressMode::Open, &[], &[]);
        assert!(policy.check_connect("anything.example", 8443).is_ok());
        assert!(policy.check_forward("anything.example", 8080).is_ok());
    }

    #[test]
    fn a_bare_star_flips_the_mode_to_open() {
        let policy = compose(EgressMode::Allowlist, &["*"], &[]);
        assert!(policy.check_connect("anything.example", 9999).is_ok());
        assert!(policy.check_forward("anything.example", 80).is_ok());
    }

    #[test]
    fn deny_wins_over_allow_and_open() {
        let policy = compose(EgressMode::Open, &[], &["evil.example"]);
        assert_eq!(
            policy.check_connect("evil.example", 443),
            Err(EgressRefusal::Denied {
                target: "evil.example".to_owned(),
            })
        );
        let policy = compose(
            EgressMode::Allowlist,
            &["*.example.com"],
            &["bad.example.com"],
        );
        assert!(policy.check_connect("api.example.com", 443).is_ok());
        assert!(policy.check_connect("bad.example.com", 443).is_err());
    }

    #[test]
    fn a_ported_deny_blocks_exactly_its_port_on_both_paths() {
        let policy = compose(EgressMode::Open, &[], &["evil.example:8443"]);
        assert_eq!(
            policy.check_connect("evil.example", 8443),
            Err(EgressRefusal::Denied {
                target: "evil.example:8443".to_owned(),
            })
        );
        assert!(policy.check_connect("evil.example", 443).is_ok());
        assert!(policy.check_forward("evil.example", 8443).is_err());
        assert!(policy.check_forward("evil.example", 80).is_ok());
    }

    #[test]
    fn a_bare_deny_blocks_every_port_on_both_paths() {
        let policy = compose(EgressMode::Open, &[], &["*.evil.example"]);
        assert!(policy.check_connect("evil.example", 443).is_err());
        assert!(policy.check_connect("sub.evil.example", 8443).is_err());
        assert!(policy.check_forward("evil.example", 80).is_err());
    }

    #[test]
    fn provider_domains_are_immune_to_deny() {
        let policy = compose(EgressMode::Allowlist, &[], &["api.provider.test"]);
        assert!(policy.check_connect("api.provider.test", 443).is_ok());
        assert!(policy.check_forward("api.provider.test", 80).is_ok());
        let policy = compose(EgressMode::Open, &[], &["*.provider.test"]);
        assert!(policy.check_connect("api.provider.test", 443).is_ok());
        // The wildcard deny still covers non-provider hosts under it.
        assert!(policy.check_connect("other.provider.test", 443).is_err());
    }

    #[test]
    fn providers_stay_pinned_to_443_in_allowlist_mode() {
        let policy = compose(EgressMode::Allowlist, &[], &[]);
        assert!(policy.check_connect("api.provider.test", 443).is_ok());
        assert_eq!(
            policy.check_connect("api.provider.test", 8443),
            Err(EgressRefusal::PortRefused {
                host: "api.provider.test".to_owned(),
                port: 8443,
            })
        );
    }

    #[test]
    fn a_rooted_query_host_matches_its_unrooted_entry() {
        let policy = compose(EgressMode::Open, &[], &["evil.example"]);
        assert_eq!(
            policy.check_connect("evil.example.", 443),
            Err(EgressRefusal::Denied {
                target: "evil.example".to_owned(),
            })
        );
        assert!(policy.check_forward("evil.example.", 80).is_err());
        let policy = compose(EgressMode::Allowlist, &["allowed.example"], &[]);
        assert!(policy.check_connect("allowed.example.", 443).is_ok());
        assert!(policy.check_forward("allowed.example.", 8080).is_ok());
    }

    #[test]
    fn a_rooted_entry_matches_its_unrooted_query_host() {
        let policy = compose(EgressMode::Allowlist, &["example.com."], &["evil.example."]);
        assert!(policy.check_connect("example.com", 443).is_ok());
        assert!(policy.check_connect("evil.example", 443).is_err());
    }

    #[test]
    fn a_bare_dot_query_matches_nothing() {
        let policy = compose(
            EgressMode::Allowlist,
            &["example.com", "*.example.org"],
            &[],
        );
        assert!(policy.check_connect(".", 443).is_err());
        assert!(policy.check_forward(".", 80).is_err());
        assert!(policy.check_connect("..", 443).is_err());
    }

    #[test]
    fn refusals_carry_the_contract_wording() {
        assert_eq!(
            EgressRefusal::NotAllowlisted {
                host: "denied.example".to_owned(),
            }
            .to_string(),
            "domain denied.example is not in the egress allowlist"
        );
        assert_eq!(
            EgressRefusal::Denied {
                target: "evil.example:8443".to_owned(),
            }
            .to_string(),
            "domain evil.example:8443 is denied by the egress policy"
        );
        assert_eq!(
            EgressRefusal::PortRefused {
                host: "example.com".to_owned(),
                port: 8443,
            }
            .to_string(),
            "port 8443 on example.com is not in the egress allowlist"
        );
    }

    #[test]
    fn the_entry_grammar_rejects_illegible_shapes() {
        for entry in [
            "",
            "https://example.com",
            "example.com/path",
            "api.*.com",
            "*example.com",
            "**",
            "*.",
            "*:8443",
            "example.com:",
            "example.com:abc",
            "example.com:0",
            "example.com:70000",
            "[::1",
            ".",
        ] {
            assert!(validate_allow_entry(entry).is_err(), "{entry:?}");
        }
        for entry in [
            "example.com",
            "example.com.",
            "*.example.com",
            "example.com:8443",
            "*.example.com:8443",
            "*",
            "[::1]:8443",
            "127.0.0.1",
        ] {
            assert!(validate_allow_entry(entry).is_ok(), "{entry:?}");
        }
        assert!(validate_deny_entry("*").is_err());
        assert!(validate_deny_entry("evil.example:8443").is_ok());
    }

    #[test]
    fn a_base_url_derives_its_host_and_port_by_scheme() {
        assert_eq!(
            admission_from_url("https://proxy.example"),
            Ok(EnvAdmission::Connect {
                host: "proxy.example".to_owned(),
                port: 443,
            })
        );
        assert_eq!(
            admission_from_url("https://proxy.example:8443/v1"),
            Ok(EnvAdmission::Connect {
                host: "proxy.example".to_owned(),
                port: 8443,
            })
        );
        assert_eq!(
            admission_from_url("http://plain.example:8080/api"),
            Ok(EnvAdmission::Forward {
                host: "plain.example".to_owned(),
            })
        );
        for value in [
            "not a url",
            "ftp://files.example",
            "https://",
            "https://proxy.example/{env:FOO}",
            "https://proxy.example/v1?q={file:/etc/passwd}",
            "https://proxy.example/v1#}",
        ] {
            assert!(admission_from_url(value).is_err(), "{value:?}");
        }
        assert!(admission_from_url("https://proxy.example/%7Bteam%7D").is_ok());
    }

    #[test]
    fn a_connect_admission_admits_exactly_its_port() {
        let mut policy = compose(EgressMode::Allowlist, &[], &[]);
        policy.admit_env(&[EnvAdmission::Connect {
            host: "proxy.example".to_owned(),
            port: 443,
        }]);
        assert!(policy.check_connect("proxy.example", 443).is_ok());
        assert!(policy.check_connect("proxy.example", 8443).is_err());
        let mut policy = compose(EgressMode::Allowlist, &[], &[]);
        policy.admit_env(&[EnvAdmission::Connect {
            host: "proxy.example".to_owned(),
            port: 8443,
        }]);
        assert!(policy.check_connect("proxy.example", 8443).is_ok());
        assert!(policy.check_connect("proxy.example", 443).is_err());
    }

    #[test]
    fn a_forward_admission_never_admits_connect() {
        let mut policy = compose(EgressMode::Allowlist, &[], &[]);
        policy.admit_env(&[EnvAdmission::Forward {
            host: "plain.example".to_owned(),
        }]);
        assert!(policy.check_forward("plain.example", 80).is_ok());
        // Forwards are port-agnostic, like every allowed host.
        assert!(policy.check_forward("plain.example", 8080).is_ok());
        assert_eq!(
            policy.check_connect("plain.example", 80),
            Err(EgressRefusal::NotAllowlisted {
                host: "plain.example".to_owned(),
            })
        );
        assert!(policy.check_connect("plain.example", 443).is_err());
    }

    #[test]
    fn deny_wins_over_env_admissions() {
        let mut policy = compose(EgressMode::Allowlist, &[], &["evil.example"]);
        policy.admit_env(&[
            EnvAdmission::Connect {
                host: "evil.example".to_owned(),
                port: 443,
            },
            EnvAdmission::Forward {
                host: "evil.example".to_owned(),
            },
        ]);
        assert!(policy.check_connect("evil.example", 443).is_err());
        assert!(policy.check_forward("evil.example", 80).is_err());
    }

    #[test]
    fn ipv6_entries_match_bracketed_and_bare_queries() {
        let policy = compose(EgressMode::Allowlist, &["[::1]:8443"], &[]);
        assert!(policy.check_connect("[::1]", 8443).is_ok());
        assert!(policy.check_connect("::1", 8443).is_ok());
        assert!(policy.check_connect("::1", 443).is_err());
    }
}
