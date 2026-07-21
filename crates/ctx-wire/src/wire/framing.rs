//! JSONL framing: one frame per newline-terminated UTF-8 JSON line.

use std::fmt;
use std::io;

use tokio_util::bytes::BytesMut;
use tokio_util::codec::{Decoder, Encoder, FramedRead, FramedWrite};

use super::Frame;

/// Reads [`Frame`]s from an `AsyncRead`, one per line.
///
/// Each stream item is itself a `Result`: a line that is not valid JSON (or
/// not a valid frame) yields `Err` for that line and decoding continues with
/// the next line.
pub type FrameReader<R> = FramedRead<R, FrameCodec>;

/// Writes [`Frame`]s to an `AsyncWrite`, one per line.
pub type FrameWriter<W> = FramedWrite<W, FrameCodec>;

/// Codec for newline-delimited JSON frames.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameCodec;

impl Decoder for FrameCodec {
    type Item = Result<Frame, serde_json::Error>;
    type Error = FramingError;

    fn decode(&mut self, src: &mut BytesMut) -> Result<Option<Self::Item>, Self::Error> {
        let Some(pos) = src.iter().position(|b| *b == b'\n') else {
            return Ok(None);
        };
        let line = src.split_to(pos + 1);
        Ok(Some(serde_json::from_slice(&line[..line.len() - 1])))
    }

    fn decode_eof(&mut self, src: &mut BytesMut) -> Result<Option<Self::Item>, Self::Error> {
        let item = self.decode(src)?;
        if item.is_none() {
            // A torn trailing line (no newline before EOF) is never a frame;
            // it is dropped, not surfaced as an error.
            src.clear();
        }
        Ok(item)
    }
}

impl Encoder<&Frame> for FrameCodec {
    type Error = FramingError;

    fn encode(&mut self, frame: &Frame, dst: &mut BytesMut) -> Result<(), Self::Error> {
        let json = serde_json::to_vec(frame).map_err(FramingError::Json)?;
        dst.reserve(json.len() + 1);
        dst.extend_from_slice(&json);
        dst.extend_from_slice(b"\n");
        Ok(())
    }
}

/// A transport-level framing failure. Per-line JSON errors are recoverable
/// and travel inside the stream items instead.
#[derive(Debug)]
pub enum FramingError {
    Io(io::Error),
    Json(serde_json::Error),
}

impl From<io::Error> for FramingError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl fmt::Display for FramingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(_) => f.write_str("frame transport error"),
            Self::Json(_) => f.write_str("frame serialization error"),
        }
    }
}

impl std::error::Error for FramingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
        }
    }
}
