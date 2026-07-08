//! The session-to-sandbox binding registry: which container currently
//! backs which session, how a missing one is provisioned, and the
//! container-level recovery operations (discovery, quiesce, destroy)
//! that orphan reconciliation and the idle reaper drive.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::engine::ExecSpec;

use super::{SESSION_LABEL, SandboxDriver, SandboxError, SandboxId, SandboxInfo};

/// Creates a session's sandbox on demand: the lazy-recreation seam. The
/// registry calls it when a turn needs a container and none is bound -
/// after an idle reap, or for a binding lost across a restart.
pub type SandboxProvisioner = Box<
    dyn Fn(&str) -> Pin<Box<dyn Future<Output = Result<SandboxId, SandboxError>> + Send>>
        + Send
        + Sync,
>;

/// Kills every process in the container except pid 1 and itself:
/// SIGTERM, then SIGKILL after the 2 s grace. Pid 1 is the shim (reaper
/// and net bridge) and must survive; everything else is a leftover
/// engine exec or one of its children.
const QUIESCE_SCRIPT: &str = r#"for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" -eq 1 ] && continue
  [ "$pid" -eq $$ ] && continue
  kill -TERM "$pid" 2>/dev/null
done
sleep 2
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" -eq 1 ] && continue
  [ "$pid" -eq $$ ] && continue
  kill -KILL "$pid" 2>/dev/null
done
exit 0"#;

/// Binds sessions to their sandbox containers over one driver.
pub struct SandboxRegistry {
    driver: Arc<dyn SandboxDriver>,
    bindings: Mutex<HashMap<String, SandboxId>>,
    provisioner: Mutex<Option<SandboxProvisioner>>,
    /// Per-session provisioning gates. Two concurrent turns of one
    /// session contend on the same gate, so they cannot create two
    /// containers; different sessions hold different gates and provision
    /// concurrently.
    provision_gates: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl SandboxRegistry {
    /// Builds a registry over a driver, with no bindings and no
    /// provisioner.
    pub fn new(driver: Arc<dyn SandboxDriver>) -> Self {
        Self {
            driver,
            bindings: Mutex::new(HashMap::new()),
            provisioner: Mutex::new(None),
            provision_gates: Mutex::new(HashMap::new()),
        }
    }

    /// Installs the provisioner missing bindings are created through.
    pub fn set_provisioner(&self, provisioner: SandboxProvisioner) {
        *self
            .provisioner
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(provisioner);
    }

    /// Records which container backs a session.
    pub fn bind(&self, sid: &str, id: SandboxId) {
        self.lock().insert(sid.to_owned(), id);
    }

    /// The container currently bound to a session.
    pub fn binding(&self, sid: &str) -> Option<SandboxId> {
        self.lock().get(sid).cloned()
    }

    /// Every current binding.
    pub fn bindings(&self) -> Vec<(String, SandboxId)> {
        self.lock()
            .iter()
            .map(|(sid, id)| (sid.clone(), id.clone()))
            .collect()
    }

    /// The driver's containers labeled `ctx.session`, running or exited.
    ///
    /// # Errors
    ///
    /// Returns an error when the daemon cannot be queried.
    pub async fn discover(&self) -> Result<Vec<SandboxInfo>, SandboxError> {
        self.driver.list(SESSION_LABEL).await
    }

    /// The session's bound container, provisioning one when none is
    /// bound.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::NoSandbox`] when nothing is bound and no
    /// provisioner is installed, or the provisioner's error.
    pub async fn ensure(&self, sid: &str) -> Result<SandboxId, SandboxError> {
        if let Some(id) = self.binding(sid) {
            return Ok(id);
        }
        // Take only this session's gate across the provision await. The
        // std map lock is held just long enough to get or create the Arc,
        // then dropped before any await.
        let gate = {
            let mut gates = self
                .provision_gates
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(gates.entry(sid.to_owned()).or_default())
        };
        let _gate = gate.lock().await;
        if let Some(id) = self.binding(sid) {
            return Ok(id);
        }
        let provision = {
            let provisioner = self
                .provisioner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            provisioner.as_ref().map(|p| p(sid))
        };
        let Some(provision) = provision else {
            return Err(SandboxError::NoSandbox {
                sid: sid.to_owned(),
            });
        };
        let id = provision.await?;
        tracing::info!(sid, sandbox = id.as_str(), "sandbox provisioned");
        self.bind(sid, id.clone());
        Ok(id)
    }

    /// Runs one exec in the session's sandbox, provisioning it first when
    /// needed.
    ///
    /// # Errors
    ///
    /// Returns an error when no sandbox can be ensured or the exec cannot
    /// start.
    pub async fn exec(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn super::ExecHandle>, SandboxError> {
        let id = self.ensure(sid).await?;
        self.driver.exec(&id, spec).await
    }

    /// Quiesces the session's container: leftover engine processes get
    /// SIGTERM, then SIGKILL after 2 s, so a resume never races a
    /// survivor on the same engine session. Returns whether a bound
    /// container was quiesced; with no binding there is nothing to kill.
    ///
    /// # Errors
    ///
    /// Returns an error when the kill exec cannot run.
    pub async fn quiesce(&self, sid: &str) -> Result<bool, SandboxError> {
        let Some(id) = self.binding(sid) else {
            return Ok(false);
        };
        let spec = ExecSpec::Sandbox {
            argv: vec!["sh".to_owned(), "-c".to_owned(), QUIESCE_SCRIPT.to_owned()],
            env: Vec::new(),
            cwd: None,
            stdin: None,
            interactive: false,
            tty: false,
        };
        let mut handle = self.driver.exec(&id, &spec).await?;
        handle.wait().await?;
        Ok(true)
    }

    /// Destroys the session's bound container and drops the binding.
    /// Returns whether one was bound.
    ///
    /// # Errors
    ///
    /// Returns an error when removal fails; the binding is kept so the
    /// destroy can be retried.
    pub async fn destroy_session(&self, sid: &str) -> Result<bool, SandboxError> {
        let Some(id) = self.binding(sid) else {
            return Ok(false);
        };
        self.driver.destroy(&id).await?;
        tracing::info!(sid, sandbox = id.as_str(), "sandbox destroyed");
        self.lock().remove(sid);
        // Best-effort prune so the gates map does not grow one entry per
        // distinct sid forever. An in-flight `ensure` holding an Arc clone
        // keeps its own gate alive past this prune, so it is safe.
        self.provision_gates
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(sid);
        Ok(true)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, SandboxId>> {
        self.bindings.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
