//! The scripted login rig the adapters' paused-time login tests drive:
//! a scripted exec handle, a driver with one exec, and the channel and env
//! plumbing a login flow runs against.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use ctx_engine::{LoginEnv, LoginInputs, LoginPromptDetail, LoginSink};
use ctx_image::cache::BinaryCache;
use ctx_sandbox::proxy::EgressProxy;
use ctx_sandbox::{
    ExecChunk, ExecHandle, ExecSpec, ExecStream, SandboxDriver, SandboxError, SandboxId,
    SandboxInfo, SandboxSpec,
};

/// A scripted login exec for paused-time tests: plays each chunk
/// after its gap, then either ends the stream (exiting with
/// `exit_code`) or stays silent forever.
pub(crate) struct ScriptedLoginExec {
    pub(crate) chunks: VecDeque<(Duration, &'static str)>,
    pub(crate) eof_after_script: bool,
    pub(crate) exit_code: i64,
    pub(crate) killed: Arc<AtomicBool>,
    /// The pending chunk's absolute delivery instant, fixed at its
    /// first poll so a recreated `next_chunk` future resumes the
    /// same wait instead of restarting the gap.
    pub(crate) due: Option<tokio::time::Instant>,
}

#[async_trait]
impl ExecHandle for ScriptedLoginExec {
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        // The chunk is popped only once delivered so a select race
        // lost mid-wait neither swallows it nor restarts its gap.
        let Some((gap, text)) = self.chunks.front().copied() else {
            if self.eof_after_script {
                return Ok(None);
            }
            return std::future::pending().await;
        };
        let due = *self
            .due
            .get_or_insert_with(|| tokio::time::Instant::now() + gap);
        tokio::time::sleep_until(due).await;
        self.due = None;
        self.chunks.pop_front();
        Ok(Some(ExecChunk {
            stream: ExecStream::Stdout,
            bytes: text.as_bytes().to_vec(),
        }))
    }

    async fn write_stdin(&mut self, _bytes: &[u8]) -> Result<(), SandboxError> {
        Ok(())
    }

    fn close_stdin(&mut self) -> Result<(), SandboxError> {
        Ok(())
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        Ok(self.exit_code)
    }

    async fn kill(&mut self) {
        self.killed.store(true, Ordering::SeqCst);
    }
}

/// A driver handing out one prepared exec handle.
pub(crate) struct OneExecDriver {
    pub(crate) handle: std::sync::Mutex<Option<Box<dyn ExecHandle>>>,
}

#[async_trait]
impl SandboxDriver for OneExecDriver {
    async fn create(&self, _spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        Ok(SandboxId::new("sb1"))
    }

    async fn exec(
        &self,
        _id: &SandboxId,
        _e: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        Ok(self
            .handle
            .lock()
            .expect("driver lock")
            .take()
            .expect("one exec per driver"))
    }

    async fn destroy(&self, _id: &SandboxId) -> Result<(), SandboxError> {
        Ok(())
    }

    async fn list(&self, _label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        Ok(Vec::new())
    }
}

pub(crate) fn test_login_env(driver: Arc<dyn SandboxDriver>) -> LoginEnv {
    LoginEnv {
        driver,
        image: "ctx-sandbox:test".to_owned(),
        binaries: Arc::new(BinaryCache::new("/nonexistent")),
        version: "0".to_owned(),
        proxy: Arc::new(EgressProxy::new()),
        state_dir: PathBuf::from("/nonexistent"),
        state_dir_digest: "0011aabbccdd".to_owned(),
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    }
}

pub(crate) struct LoginChannels {
    pub(crate) prompts: mpsc::Receiver<LoginPromptDetail>,
    pub(crate) sink: LoginSink,
    pub(crate) input_tx: mpsc::Sender<String>,
    pub(crate) inputs: LoginInputs,
    pub(crate) cancel: CancellationToken,
}

pub(crate) fn login_channels() -> LoginChannels {
    let (prompt_tx, prompts) = mpsc::channel(4);
    let (input_tx, input_rx) = mpsc::channel(4);
    LoginChannels {
        prompts,
        sink: LoginSink::new(prompt_tx),
        input_tx,
        inputs: LoginInputs::new(input_rx),
        cancel: CancellationToken::new(),
    }
}
