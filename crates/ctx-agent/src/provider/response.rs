//! The reading of one attempt's response on the worker's main thread: the
//! head picks an event stream, a JSON body or an error body, and every
//! chunk goes through the SSE reader and the dialect's decoder.

use std::time::SystemTime;

use serde_json::Value;

use super::http::{AttemptEvent, Head};
use super::message::{Emit, StepId, StepOutput};
use super::retry::{Failure, FailureKind};
use super::sse::{MAX_EVENT_BYTES, SseReader};
use super::{anthropic, chat, responses};
use crate::protocol::Dialect;

#[derive(Debug)]
enum Decoder {
    Anthropic(anthropic::Stream),
    Responses(responses::Stream),
    Chat(chat::Stream),
}

impl Decoder {
    fn new(dialect: Dialect, step: StepId) -> Self {
        match dialect {
            Dialect::Anthropic => Self::Anthropic(anthropic::Stream::default()),
            Dialect::Responses => Self::Responses(responses::Stream::new(step)),
            Dialect::Chat => Self::Chat(chat::Stream::new(step)),
        }
    }

    fn event(&mut self, data: &str, out: &mut Vec<Emit>) -> Result<(), Failure> {
        match self {
            Self::Anthropic(stream) => stream.event(data, out),
            Self::Responses(stream) => stream.event(data, out),
            Self::Chat(stream) => stream.event(data, out),
        }
    }

    fn is_done(&self) -> bool {
        match self {
            Self::Anthropic(stream) => stream.is_done(),
            Self::Responses(stream) => stream.is_done(),
            Self::Chat(stream) => stream.is_done(),
        }
    }

    /// The output of a stream that is done.
    fn finish(&self, out: &mut Vec<Emit>) -> Outcome {
        match self {
            Self::Anthropic(stream) => Ok(stream.finish()),
            Self::Responses(stream) => stream.finish(),
            Self::Chat(stream) => stream.finish(out),
        }
    }

    /// The outcome of a stream whose body ended.
    fn end_of_body(&self, out: &mut Vec<Emit>) -> Outcome {
        match self {
            Self::Anthropic(_) => Err(incomplete()),
            Self::Responses(stream) => stream.end_of_body(),
            Self::Chat(stream) => stream.end_of_body(out),
        }
    }

    fn text(&self) -> String {
        match self {
            Self::Anthropic(stream) => stream.text(),
            Self::Responses(stream) => stream.text().to_owned(),
            Self::Chat(stream) => stream.text().to_owned(),
        }
    }

    fn reasoning(&self) -> String {
        match self {
            Self::Anthropic(stream) => stream.reasoning(),
            Self::Responses(stream) => stream.reasoning().to_owned(),
            Self::Chat(stream) => stream.reasoning().to_owned(),
        }
    }
}

#[derive(Debug, Default)]
enum Body {
    /// No head yet.
    #[default]
    Waiting,
    Stream {
        sse: SseReader,
        decoder: Decoder,
    },
    /// A 200 that is not an event stream.
    Json(Vec<u8>),
    Error {
        head: Head,
        body: Vec<u8>,
    },
    Done,
}

/// What an attempt's response came to.
pub type Outcome = Result<StepOutput, Failure>;

/// One attempt's response as read so far.
#[derive(Debug)]
pub struct Response {
    dialect: Dialect,
    /// The step this response belongs to; generated call ids carry its
    /// numbers.
    step: StepId,
    body: Body,
    /// The stream's decoder, kept once the stream is done so its text
    /// stays readable.
    decoder: Option<Decoder>,
}

impl Response {
    /// The response of an attempt of step `step` on `dialect`.
    pub fn new(dialect: Dialect, step: StepId) -> Self {
        Self {
            dialect,
            step,
            body: Body::Waiting,
            decoder: None,
        }
    }

    /// Reads one event of the attempt. What it shows clients goes to
    /// `out`; the outcome is returned once the response is complete or
    /// failed, and later events are ignored.
    pub fn on_event(&mut self, event: AttemptEvent, out: &mut Vec<Emit>) -> Option<Outcome> {
        let outcome = match event {
            AttemptEvent::Head(head) => {
                self.body = match head.status {
                    200 if is_event_stream(head.content_type.as_deref()) => Body::Stream {
                        sse: SseReader::default(),
                        decoder: Decoder::new(self.dialect, self.step),
                    },
                    200 => Body::Json(Vec::new()),
                    _ => Body::Error {
                        head,
                        body: Vec::new(),
                    },
                };
                None
            }
            AttemptEvent::Chunk(bytes) => self.chunk(&bytes, out),
            AttemptEvent::End => Some(self.end(out)),
            AttemptEvent::Unreached(message) => Some(Err(Failure {
                kind: FailureKind::Unreached,
                ..Failure::network(message)
            })),
            AttemptEvent::Failed(message) => Some(Err(self
                .http_error()
                .unwrap_or_else(|| Failure::network(message)))),
        };
        if outcome.is_some()
            && let Body::Stream { decoder, .. } = std::mem::replace(&mut self.body, Body::Done)
        {
            self.decoder = Some(decoder);
        }
        outcome
    }

    fn chunk(&mut self, bytes: &[u8], out: &mut Vec<Emit>) -> Option<Outcome> {
        match &mut self.body {
            Body::Stream { sse, decoder } => {
                let events = match sse.feed(bytes) {
                    Ok(events) => events,
                    Err(e) => {
                        return Some(Err(Failure::network(e.to_string())));
                    }
                };
                for data in events {
                    if let Err(failure) = decoder.event(&data, out) {
                        return Some(Err(failure));
                    }
                    if decoder.is_done() {
                        return Some(decoder.finish(out));
                    }
                }
                None
            }
            Body::Json(body) => {
                body.extend_from_slice(bytes);
                (body.len() > MAX_EVENT_BYTES).then(|| {
                    Err(Failure::network(
                        "the provider sent a response body that is too large",
                    ))
                })
            }
            Body::Error { body, .. } => {
                body.extend_from_slice(bytes);
                None
            }
            Body::Waiting | Body::Done => None,
        }
    }

    /// The status remains authoritative if the error body ends early or stalls.
    pub(crate) fn http_error(&self) -> Option<Failure> {
        let Body::Error { head, body } = &self.body else {
            return None;
        };
        Some(Failure::http(
            head.status,
            body,
            head.retry_after.as_deref(),
            SystemTime::now(),
        ))
    }

    fn end(&self, out: &mut Vec<Emit>) -> Outcome {
        match &self.body {
            Body::Stream { decoder, .. } => decoder.end_of_body(out),
            Body::Waiting | Body::Done | Body::Error { .. } => {
                Err(self.http_error().unwrap_or_else(incomplete))
            }
            Body::Json(body) => {
                let json: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
                if json.get("error").is_some_and(|e| !e.is_null()) {
                    return Err(Failure::from_error_body(&json));
                }
                let mut failure = Failure::http(200, body, None, SystemTime::now());
                "the provider answered without an event stream".clone_into(&mut failure.message);
                Err(failure)
            }
        }
    }

    /// The step's streamed text so far.
    pub fn text(&self) -> String {
        self.stream().map(Decoder::text).unwrap_or_default()
    }

    /// The step's streamed reasoning so far.
    pub fn reasoning(&self) -> String {
        self.stream().map(Decoder::reasoning).unwrap_or_default()
    }

    fn stream(&self) -> Option<&Decoder> {
        match &self.body {
            Body::Stream { decoder, .. } => Some(decoder),
            _ => self.decoder.as_ref(),
        }
    }
}

fn incomplete() -> Failure {
    Failure::network("the stream ended before the message was complete")
}

fn is_event_stream(content_type: Option<&str>) -> bool {
    content_type
        .and_then(|value| value.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"))
}
