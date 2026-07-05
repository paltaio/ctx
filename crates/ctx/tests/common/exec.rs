//! Shared exec plumbing for live sandbox tests: draining an exec's
//! output streams and running one exec to completion.

use ctx::engine::ExecSpec;
use ctx::sandbox::{DockerDriver, ExecHandle, ExecStream, SandboxDriver, SandboxId};

/// Drains a handle, returning the concatenated stdout and stderr bytes.
pub(crate) async fn drain(handle: &mut dyn ExecHandle) -> (Vec<u8>, Vec<u8>) {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    while let Some(chunk) = handle
        .next_chunk()
        .await
        .expect("the exec stream should read")
    {
        match chunk.stream {
            ExecStream::Stdout => stdout.extend(chunk.bytes),
            ExecStream::Stderr => stderr.extend(chunk.bytes),
        }
    }
    (stdout, stderr)
}

/// Runs one exec to completion, returning the exit code and both output
/// streams.
pub(crate) async fn run(
    driver: &DockerDriver,
    id: &SandboxId,
    spec: &ExecSpec,
) -> (i64, String, String) {
    let mut handle = driver.exec(id, spec).await.expect("the exec should start");
    let (stdout, stderr) = drain(handle.as_mut()).await;
    let code = handle.wait().await.expect("the exit code should report");
    (
        code,
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}
