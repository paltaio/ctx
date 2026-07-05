//! Shared sandbox-test plumbing: the pinned test image and the
//! random-session-id and image-pull helpers every live docker test uses.

use bollard::Docker;
use bollard::query_parameters::CreateImageOptionsBuilder;
use futures_util::TryStreamExt;

pub(crate) const IMAGE: &str = "busybox:latest";

pub(crate) fn test_sid() -> String {
    use std::fmt::Write as _;

    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    let mut sid = String::from("test-");
    for b in bytes {
        let _ = write!(sid, "{b:02x}");
    }
    sid
}

pub(crate) async fn ensure_image() {
    let docker = Docker::connect_with_defaults().expect("the daemon endpoint should parse");
    docker
        .create_image(
            Some(
                CreateImageOptionsBuilder::default()
                    .from_image(IMAGE)
                    .build(),
            ),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .expect("the test image should pull");
}
