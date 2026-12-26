//! The session-to-sandbox binding registry: which container currently
//! backs which session, how a missing one is provisioned, and the
//! container-level recovery operations (discovery, quiesce, destroy)
//! that orphan reconciliation and the idle reaper drive.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::time::timeout;

use super::{
    DeploymentScope, ExecSpec, SESSION_LABEL, SESSIONS_DIR, SandboxDriver, SandboxError, SandboxId,
    SandboxInfo,
};

/// Creates a session's sandbox on demand: the lazy-recreation seam. The
/// registry calls it when a turn needs a container and none is bound -
/// after an idle reap, or for a binding lost across a restart.
pub type SandboxProvisioner = Box<
    dyn Fn(&str) -> Pin<Box<dyn Future<Output = Result<SandboxId, SandboxError>> + Send>>
        + Send
        + Sync,
>;

/// How long a container's removal may take. A session's task or the reaper
/// of all sessions waits for it.
pub(crate) const REMOVAL_WAIT: Duration = Duration::from_secs(15);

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
    scope: DeploymentScope,
    bindings: Mutex<HashMap<String, SandboxId>>,
    provisioner: Mutex<Option<SandboxProvisioner>>,
    /// Per-session provisioning gates. Two concurrent turns of one
    /// session contend on the same gate, so they cannot create two
    /// containers; different sessions hold different gates and provision
    /// concurrently.
    provision_gates: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// Per-session removal gates. Docker refuses the removal of a container
    /// that is being removed, so two callers take turns: the second one
    /// finds the container gone, or tries again what failed.
    removal_gates: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl SandboxRegistry {
    /// Builds a registry over a driver, scoped to one deployment, with
    /// no bindings and no provisioner.
    pub fn new(driver: Arc<dyn SandboxDriver>, scope: DeploymentScope) -> Self {
        Self {
            driver,
            scope,
            bindings: Mutex::new(HashMap::new()),
            provisioner: Mutex::new(None),
            provision_gates: Mutex::new(HashMap::new()),
            removal_gates: Mutex::new(HashMap::new()),
        }
    }

    /// The deployment scope discovery is confined to.
    pub fn scope(&self) -> &DeploymentScope {
        &self.scope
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

    /// This deployment's containers labeled `ctx.session`, running or
    /// exited: those stamped with this deployment's `ctx.state_dir`
    /// digest, plus pre-scheme containers (no `ctx.state_dir` label)
    /// whose bind mounts prove ownership - at least one host source
    /// canonicalizes into `<state>/sessions/<sid>/`. A pre-scheme match
    /// is this deployment's only if the store also holds its session id,
    /// which stays the caller's check; another deployment's container is
    /// never returned.
    ///
    /// # Errors
    ///
    /// Returns an error when the daemon cannot be queried.
    pub async fn discover(&self) -> Result<Vec<SandboxInfo>, SandboxError> {
        let mut owned = Vec::new();
        for info in self.driver.list(&[SESSION_LABEL.to_owned()]).await? {
            if self.owns(&info).await {
                owned.push(info);
            }
        }
        Ok(owned)
    }

    /// Whether a listed container belongs to this deployment: its
    /// `ctx.state_dir` label carries this scope's digest, or it predates
    /// the label and mounts this deployment's session directory.
    async fn owns(&self, info: &SandboxInfo) -> bool {
        let Some(digest) = &info.state_dir else {
            return self.mounts_own_session(info).await;
        };
        *digest == self.scope.digest
    }

    /// The pre-scheme ownership proof: some bind-mount host source
    /// canonicalizes under `<state>/sessions/<sid>/`. Mounts are ground
    /// truth - a foreign deployment's session mounts cannot point into
    /// this state dir. A source that no longer resolves proves nothing.
    async fn mounts_own_session(&self, info: &SandboxInfo) -> bool {
        let Some(sid) = &info.session else {
            return false;
        };
        let session_dir = self.scope.state_dir.join(SESSIONS_DIR).join(sid);
        for mount in &info.mounts {
            if let Ok(source) = tokio::fs::canonicalize(mount).await
                && source.starts_with(&session_dir)
            {
                return true;
            }
        }
        false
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
    /// Returns whether one was bound. Behind another removal of the same
    /// container this waits for that one first.
    ///
    /// # Errors
    ///
    /// Returns an error when removal, the wait for another one included,
    /// fails or takes over 15 s; the binding is kept so the destroy can be
    /// retried.
    pub async fn destroy_session(&self, sid: &str) -> Result<bool, SandboxError> {
        let Some(id) = self.binding(sid) else {
            return Ok(false);
        };
        let gate = {
            let mut gates = self
                .removal_gates
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(gates.entry(sid.to_owned()).or_default())
        };
        let removal = async {
            let _gate = gate.lock().await;
            if self.binding(sid).as_ref() == Some(&id) {
                self.driver.destroy(&id).await?;
                tracing::info!(sid, sandbox = id.as_str(), "sandbox destroyed");
                self.lock().remove(sid);
            }
            Ok::<(), SandboxError>(())
        };
        timeout(REMOVAL_WAIT, removal)
            .await
            .map_err(|_| SandboxError::RemovalTimeout)??;
        // Best-effort prune so the gate maps do not grow one entry per
        // distinct sid forever. An in-flight `ensure` or removal holding an
        // Arc clone keeps its own gate alive past this prune, so it is safe.
        for gates in [&self.provision_gates, &self.removal_gates] {
            gates
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(sid);
        }
        Ok(true)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, SandboxId>> {
        self.bindings.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
