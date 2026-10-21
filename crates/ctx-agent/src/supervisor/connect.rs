//! The connect-out link: one thread dials the configured URL, serves the
//! connection while it lasts, and dials again after a backoff. A drop
//! touches no session, turn or pending callback.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use super::conn::handler;
use super::{ConnIds, ConnectOut, Msg};
use crate::config::Connect;
use crate::log;
use crate::protocol::{AgentHello, Event, EventFrame, Frame, PROTO_VERSION};
use crate::transport::{Dialer, Settings, dial};

/// A connection up this long resets the backoff.
const STABLE: Duration = Duration::from_mins(1);

/// The longest wait before a dial, in milliseconds.
const MAX_WAIT_MS: u64 = 60_000;

/// When set to a decimal number of milliseconds, every wait before a dial
/// is that long.
const TEST_REDIAL_VAR: &str = "CTX_AGENT_TEST_REDIAL_MS";

pub(super) struct Link {
    pub(super) settings: Settings,
    pub(super) max_outstanding: u32,
    pub(super) stack: usize,
    pub(super) ids: Arc<ConnIds>,
    /// Cleared when the supervisor stops; no dial starts after that.
    pub(super) accepting: Arc<AtomicBool>,
}

/// The upgrade request fields after `Host` and the WebSocket ones:
/// `User-Agent` and `X-Ctx-Agent-Id`, then each of `extra`, which replaces
/// a field of the same name, compared case-insensitively.
fn request_headers(id: &str, extra: &BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut headers = vec![
        (
            "User-Agent".to_owned(),
            concat!("ctx-agent/", env!("CARGO_PKG_VERSION")).to_owned(),
        ),
        ("X-Ctx-Agent-Id".to_owned(), id.to_owned()),
    ];
    for (name, value) in extra {
        headers.retain(|(set, _)| !set.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    headers
}

/// The `agent.hello` event every connection of the link starts with.
fn agent_hello(id: &str, hostname: &str) -> Result<Frame, serde_json::Error> {
    let event = Event::AgentHello(AgentHello {
        proto: vec![PROTO_VERSION],
        build: crate::BUILD.to_owned(),
        id: id.to_owned(),
        hostname: hostname.to_owned(),
        target: env!("CTX_AGENT_TARGET").to_owned(),
    });
    Ok(Frame::Event(EventFrame::new("", 0, &event)?))
}

/// Starts the thread that keeps the link to `connect.url` up. Does
/// nothing when no URL is set.
pub(super) fn start(
    connect: &Connect,
    identity: &ConnectOut,
    link: Link,
    tx: Sender<Msg>,
) -> io::Result<()> {
    let Some(url) = &connect.url else {
        return Ok(());
    };
    let hello = agent_hello(&identity.id, &identity.hostname)
        .map_err(|e| io::Error::other(format!("cannot encode agent.hello: {e}")))?;
    let headers = request_headers(&identity.id, &connect.headers);
    let dialer = Dialer::new(url.clone(), headers, hello);
    thread::Builder::new()
        .name("connect".to_owned())
        .stack_size(link.stack)
        .spawn(move || keep_up(dialer, &link, &tx))?;
    Ok(())
}

fn keep_up(mut dialer: Dialer, link: &Link, tx: &Sender<Msg>) {
    let fixed = std::env::var(TEST_REDIAL_VAR)
        .ok()
        .and_then(|ms| ms.parse::<u64>().ok())
        .map(Duration::from_millis);
    let target = dialer.url().to_string();
    let mut failures: u32 = 0;
    while link.accepting.load(Ordering::SeqCst) {
        let conn = link.ids.next();
        log::debug(format_args!("connection {conn}: dialing {target}"));
        let handler = handler(conn, tx.clone(), link.max_outstanding, None);
        match dial(&mut dialer, &link.settings, handler) {
            Ok(up) => {
                log::info(format_args!("connect-out link to {target} closed"));
                if up >= STABLE {
                    failures = 0;
                }
            }
            Err(e) => log::warn(format_args!("connect-out to {target}: {e}")),
        }
        if !link.accepting.load(Ordering::SeqCst) {
            return;
        }
        let wait = fixed.unwrap_or_else(|| backoff(failures, random()));
        failures = failures.saturating_add(1);
        thread::sleep(wait);
    }
}

/// Full jitter: `min(60 s, 1 s * 2^n)` scaled by `random / u32::MAX`.
fn backoff(n: u32, random: u32) -> Duration {
    let cap = (1000_u64 << n.min(6)).min(MAX_WAIT_MS);
    Duration::from_millis(cap * u64::from(random) / u64::from(u32::MAX))
}

/// A random `u32`; `u32::MAX`, the full wait, when none can be had.
fn random() -> u32 {
    let mut bytes = [0u8; 4];
    getrandom::fill(&mut bytes).map_or(u32::MAX, |()| u32::from_ne_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_backoff_doubles_up_to_a_minute() {
        let full = |n| backoff(n, u32::MAX);
        assert_eq!(full(0), Duration::from_secs(1));
        assert_eq!(full(1), Duration::from_secs(2));
        assert_eq!(full(5), Duration::from_secs(32));
        assert_eq!(full(6), Duration::from_mins(1));
        assert_eq!(full(u32::MAX), Duration::from_mins(1));
        assert_eq!(backoff(3, 0), Duration::ZERO);
        assert_eq!(backoff(3, u32::MAX / 2), Duration::from_millis(3999));
    }

    #[test]
    fn configured_headers_replace_fixed_ones_compared_case_insensitively() {
        let extra = BTreeMap::from([
            ("Authorization".to_owned(), "Bearer t".to_owned()),
            ("user-agent".to_owned(), "fleet/2".to_owned()),
        ]);
        assert_eq!(
            request_headers("kvm-01", &extra),
            [
                ("X-Ctx-Agent-Id", "kvm-01"),
                ("Authorization", "Bearer t"),
                ("user-agent", "fleet/2"),
            ]
            .map(|(name, value)| (name.to_owned(), value.to_owned()))
        );
        let headers = request_headers("kvm-01", &BTreeMap::new());
        assert_eq!(headers[0].0, "User-Agent");
        assert!(headers[0].1.starts_with("ctx-agent/"));
    }

    #[test]
    fn agent_hello_carries_the_build_and_the_identity() {
        let Frame::Event(frame) = agent_hello("kvm-01", "glkvm").expect("encodes") else {
            unreachable!("agent.hello is an event");
        };
        assert_eq!((frame.sid.as_str(), frame.seq), ("", 0));
        assert_eq!(frame.r#type, "agent.hello");
        assert_eq!(
            frame.data,
            serde_json::json!({"proto": [1], "build": crate::BUILD, "id": "kvm-01",
                               "hostname": "glkvm", "target": env!("CTX_AGENT_TARGET")})
        );
    }
}
