//! Session creation for tests whose engines keep nothing in their home.

use std::collections::BTreeMap;

use ctx::store::{SessionMeta, Store, StoreError};

pub(crate) trait CreateBare {
    /// Creates a session with no shadow entries for any of its engines.
    fn create_bare(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError>;
}

impl<S: Store + ?Sized> CreateBare for S {
    fn create_bare(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        self.create_session(sid, meta, &BTreeMap::new())
    }
}
