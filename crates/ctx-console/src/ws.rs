//! The WebSocket bridge: each socket is one wire connection. A text
//! message in is one request line; each response or event line out is one
//! text message. Frames pass through untouched, so the socket speaks the
//! full wire protocol.

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use ctx::server::Server;
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::AppState;

/// In-memory pipe capacity per direction between the socket and the wire
/// connection.
const PIPE_CAPACITY: usize = 1 << 20;

pub(crate) async fn upgrade(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| bridge(state.server.clone(), socket))
}

async fn bridge(server: Server, socket: WebSocket) {
    let (client_io, server_io) = tokio::io::duplex(PIPE_CAPACITY);
    let (reader, writer) = tokio::io::split(server_io);
    let serve = tokio::spawn(async move { server.serve_connection(reader, writer).await });

    let (mut ws_tx, mut ws_rx) = socket.split();
    let (client_read, mut client_write) = tokio::io::split(client_io);
    let mut lines = BufReader::new(client_read).lines();
    loop {
        tokio::select! {
            message = ws_rx.next() => match message {
                Some(Ok(Message::Text(text))) => {
                    let write = async {
                        client_write.write_all(text.as_bytes()).await?;
                        client_write.write_all(b"\n").await
                    };
                    if write.await.is_err() {
                        break;
                    }
                }
                Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                Some(Ok(_)) => {}
            },
            line = lines.next_line() => match line {
                Ok(Some(line)) => {
                    if ws_tx.send(Message::Text(line.into())).await.is_err() {
                        break;
                    }
                }
                Ok(None) | Err(_) => break,
            },
        }
    }
    let _ = ws_tx.close().await;
    // Dropping the client half EOFs the wire connection's reader and
    // breaks its pending writes, so the serve task runs its connection
    // cleanup and returns.
    drop(lines);
    drop(client_write);
    match serve.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::debug!(error = %e, "wire connection ended with transport error"),
        Err(_) => tracing::warn!("wire connection task failed"),
    }
}
