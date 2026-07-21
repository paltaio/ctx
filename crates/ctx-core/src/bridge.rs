//! Per-session tracking of attached client-bridge targets.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Tracks, per session, the attached connections able to serve `ctx
/// client` calls: those that advertised the `bridge` capability at
/// hello and hold the authority the bridge answer surface requires.
/// The wire layer records attaches and detaches; prologue authoring
/// and call routing read the current target. In-memory only: entries
/// live and die with their connections.
#[derive(Debug, Default)]
pub struct BridgeClients {
    attached: Mutex<HashMap<String, Vec<String>>>,
}

impl BridgeClients {
    /// Records a bridge-capable connection as attached to a session,
    /// making it the session's target; re-attaching a recorded
    /// connection moves it back to most recent.
    pub fn attach(&self, sid: &str, conn: &str) {
        let mut attached = self.lock();
        let entries = attached.entry(sid.to_owned()).or_default();
        entries.retain(|entry| entry != conn);
        entries.push(conn.to_owned());
    }

    /// Removes one connection's attachment to a session; the most
    /// recently attached remaining connection, if any, becomes the
    /// target again.
    pub fn detach(&self, sid: &str, conn: &str) {
        let mut attached = self.lock();
        if let Some(entries) = attached.get_mut(sid) {
            entries.retain(|entry| entry != conn);
            if entries.is_empty() {
                attached.remove(sid);
            }
        }
    }

    /// Drops every record for a session, once the session itself is
    /// gone.
    pub fn forget(&self, sid: &str) {
        self.lock().remove(sid);
    }

    /// The connection bridge calls for this session route to: the most
    /// recently attached capable connection still attached, or `None`
    /// when no capable client is attached.
    pub fn target(&self, sid: &str) -> Option<String> {
        self.lock()
            .get(sid)
            .and_then(|entries| entries.last().cloned())
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Vec<String>>> {
        self.attached.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_target_is_the_most_recently_attached_connection() {
        let clients = BridgeClients::default();
        assert_eq!(clients.target("s1"), None);

        clients.attach("s1", "c1");
        clients.attach("s1", "c2");
        assert_eq!(clients.target("s1"), Some("c2".to_owned()));

        // A re-attach moves an earlier connection back to most recent.
        clients.attach("s1", "c1");
        assert_eq!(clients.target("s1"), Some("c1".to_owned()));
        assert_eq!(clients.target("s2"), None);
    }

    #[test]
    fn detach_falls_back_to_the_previous_connection() {
        let clients = BridgeClients::default();
        clients.attach("s1", "c1");
        clients.attach("s1", "c2");

        clients.detach("s1", "c2");
        assert_eq!(clients.target("s1"), Some("c1".to_owned()));
        clients.detach("s1", "c1");
        assert_eq!(clients.target("s1"), None);
    }

    #[test]
    fn forget_drops_a_sessions_records() {
        let clients = BridgeClients::default();
        clients.attach("s1", "c1");
        clients.forget("s1");
        assert_eq!(clients.target("s1"), None);
    }
}
