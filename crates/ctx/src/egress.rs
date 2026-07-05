//! The egress allowlist: which hosts sandbox-originated traffic may
//! reach. One session's policy is the union of every registered engine's
//! provider domains and the session's `egress_extra`; both the `ctx fetch`
//! helper and the egress proxy consult the same type.

use std::collections::HashSet;

/// An allowlist of hosts. Matching is exact on the host and
/// case-insensitive; ports never participate, so a `host:port` authority
/// matches on its host alone.
#[derive(Debug, Clone, Default)]
pub(crate) struct EgressPolicy {
    hosts: HashSet<String>,
}

impl EgressPolicy {
    /// Builds a policy allowing exactly the given hosts.
    pub(crate) fn new(hosts: impl IntoIterator<Item = String>) -> Self {
        Self {
            hosts: hosts.into_iter().map(|host| normalize(&host)).collect(),
        }
    }

    /// Whether the host (or `host:port` authority) is allowlisted.
    pub(crate) fn allows(&self, host: &str) -> bool {
        self.hosts.contains(&normalize(host))
    }
}

/// Checks that an allowlist entry is a bare host. A port would be
/// stripped by [`normalize`] and silently widen the entry to every port;
/// a scheme or path would never match a host lookup.
pub(crate) fn validate_host(entry: &str) -> Result<(), String> {
    let entry = entry.trim();
    if entry.is_empty() {
        return Err("empty egress entry".to_owned());
    }
    if entry.contains('/') {
        return Err(format!(
            "{entry} carries a scheme or path; give a bare host"
        ));
    }
    let has_port = if let Some(rest) = entry.strip_prefix('[') {
        rest.split_once(']')
            .is_some_and(|(_, tail)| !tail.is_empty())
    } else {
        entry.rsplit_once(':').is_some_and(|(name, port)| {
            !name.contains(':') && !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit())
        })
    };
    if has_port {
        return Err(format!("{entry} carries a port; give a bare host"));
    }
    Ok(())
}

/// Reduces a host or `host:port` authority to the bare lowercase host:
/// brackets and a numeric port are stripped.
fn normalize(host: &str) -> String {
    let host = host.trim();
    let host = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else if let Some((name, port)) = host.rsplit_once(':')
        && !name.contains(':')
        && !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
    {
        name
    } else {
        host
    };
    host.to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::EgressPolicy;

    #[test]
    fn matching_is_host_only_exact_and_case_insensitive() {
        let policy = EgressPolicy::new([
            "API.Anthropic.com".to_owned(),
            "127.0.0.1".to_owned(),
            "[::1]:8080".to_owned(),
        ]);
        assert!(policy.allows("api.anthropic.com"));
        assert!(policy.allows("API.ANTHROPIC.COM:443"));
        assert!(policy.allows("127.0.0.1:9999"));
        assert!(policy.allows("::1"));
        assert!(policy.allows("[::1]"));
        assert!(!policy.allows("anthropic.com"));
        assert!(!policy.allows("sub.api.anthropic.com"));
        assert!(!policy.allows("example.com"));
    }
}
