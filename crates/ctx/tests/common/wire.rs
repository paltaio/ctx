//! Shared JSONL wire-client scaffolding: a framed client over any
//! stream, with request/response and event-collecting helpers. Frame
//! reads take the including binary's wait budget.

use std::path::Path;
use std::time::Duration;

use ctx::wire::{EventFrame, Frame, FrameCodec, Hello, ReqFrame, Request, ResFrame};
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

pub(crate) type Client<T> = Framed<T, FrameCodec>;

pub(crate) async fn connect(socket: &Path) -> Client<UnixStream> {
    let stream = UnixStream::connect(socket).await.unwrap();
    Framed::new(stream, FrameCodec)
}

pub(crate) async fn send_req<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    id: &str,
    request: &Request,
) {
    let frame = Frame::Req(ReqFrame::new(id, request).unwrap());
    client.send(&frame).await.unwrap();
}

pub(crate) async fn next_frame<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    wait: Duration,
) -> Frame {
    tokio::time::timeout(wait, client.next())
        .await
        .expect("timed out waiting for a frame")
        .expect("connection closed")
        .unwrap()
        .unwrap()
}

pub(crate) async fn next_res<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    wait: Duration,
) -> ResFrame {
    match next_frame(client, wait).await {
        Frame::Res(res) => res,
        other => panic!("expected a res frame, got {other:?}"),
    }
}

pub(crate) async fn hello<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    wait: Duration,
) {
    send_req(
        client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(client, wait).await;
    assert!(res.ok, "hello failed: {res:?}");
}

/// Reads frames until a res arrives, pushing interleaved events.
pub(crate) async fn next_res_collecting<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    events: &mut Vec<EventFrame>,
    wait: Duration,
) -> ResFrame {
    loop {
        match next_frame(client, wait).await {
            Frame::Res(res) => return res,
            Frame::Event(event) => events.push(event),
            other @ Frame::Req(_) => panic!("unexpected frame {other:?}"),
        }
    }
}
