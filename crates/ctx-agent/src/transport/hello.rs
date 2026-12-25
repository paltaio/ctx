//! The first-frame rules shared by every transport: `hello` must succeed
//! before any other request, and on the listener it carries the token.

use serde_json::Value;

use crate::protocol::{
    ErrorCode, Frame, Hello, HelloOk, Limits, Mode, PROTO_VERSION, ReqFrame, ResFrame, WireError,
    decode_data,
};
use crate::token::Token;

/// The message of the one response every authentication failure gets.
const AUTH_FAILED: &str = "authentication failed";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// No frame read yet.
    First,
    /// A frame was read and no `hello` has succeeded.
    Waiting,
    Open,
}

/// What to do with one inbound text frame.
#[derive(Debug)]
pub(crate) enum Verdict {
    /// Send the response; the connection stays open.
    Reply(ResFrame),
    /// Send the response, then close with 1008. stdio cannot close and
    /// sends the response only.
    Refuse(ResFrame),
    /// `hello` succeeded: send the response, then hand the connection on.
    /// The `hello` carries no token.
    Ready(Hello, ResFrame),
    /// A request for the session layer.
    Forward(ReqFrame),
    /// A stray `res` or `event` frame after the first frame.
    Skip,
}

/// Applies the first-frame and `hello` rules to a connection's frames.
pub(crate) struct Gate<'a> {
    mode: Mode,
    /// Checked on the listener only.
    token: Option<&'a Token>,
    limits: Limits,
    state: State,
}

impl<'a> Gate<'a> {
    pub(crate) fn new(mode: Mode, token: Option<&'a Token>, limits: Limits) -> Self {
        Self {
            mode,
            token,
            limits,
            state: State::First,
        }
    }

    pub(crate) fn on_text(&mut self, text: &str) -> Verdict {
        let first = self.state == State::First;
        if first {
            self.state = State::Waiting;
        }
        let refuse = |res| {
            if first {
                Verdict::Refuse(res)
            } else {
                Verdict::Reply(res)
            }
        };
        let req = match serde_json::from_slice::<Frame>(text.as_bytes()) {
            Ok(Frame::Req(req)) => req,
            Ok(Frame::Res(_) | Frame::Event(_)) if !first => return Verdict::Skip,
            Ok(_) => return refuse(invalid("", "the first frame must be a hello request")),
            Err(_) => return refuse(invalid("", "malformed frame")),
        };
        if req.id.is_empty() || req.id.len() > 64 {
            return refuse(invalid("", "request id must be 1 to 64 bytes"));
        }
        match (self.state, req.r#type == "hello") {
            (State::Open, true) => Verdict::Reply(invalid(&req.id, "hello was already accepted")),
            (State::Open, false) => Verdict::Forward(req),
            (_, false) => refuse(invalid(&req.id, "the first request must be hello")),
            (_, true) => self.hello(req),
        }
    }

    fn hello(&mut self, req: ReqFrame) -> Verdict {
        if let Some(token) = self.token {
            let presented = req.data.get("token").and_then(Value::as_str);
            if !presented.is_some_and(|t| token.matches(t)) {
                return Verdict::Refuse(ResFrame::err(
                    req.id,
                    WireError {
                        code: ErrorCode::Denied,
                        message: AUTH_FAILED.into(),
                        reason: None,
                    },
                ));
            }
        }
        let mut hello: Hello = match decode_data(req.data) {
            Ok(hello) => hello,
            Err(e) => return Verdict::Reply(invalid(&req.id, &e.to_string())),
        };
        if !hello.proto.contains(&PROTO_VERSION) {
            return Verdict::Reply(error(
                &req.id,
                ErrorCode::Unsupported,
                &format!("no common protocol version; this server speaks {PROTO_VERSION}"),
            ));
        }
        let ok = HelloOk {
            proto: PROTO_VERSION,
            build: crate::BUILD.to_owned(),
            mode: self.mode,
            limits: self.limits,
        };
        let res = match serde_json::to_value(ok) {
            Ok(data) => ResFrame::ok(req.id, Some(data)),
            Err(e) => return Verdict::Reply(error(&req.id, ErrorCode::Internal, &e.to_string())),
        };
        self.state = State::Open;
        hello.token = None;
        Verdict::Ready(hello, res)
    }
}

pub(crate) fn invalid(id: &str, message: &str) -> ResFrame {
    error(id, ErrorCode::Invalid, message)
}

/// The inbound frame size limit until `hello` succeeds; `max_frame_bytes`
/// applies after that.
pub(crate) const PRE_HELLO_FRAME_BYTES: u64 = 65_536;

/// The answer to an inbound frame over `limit` bytes.
pub(crate) fn too_large(limit: u64) -> ResFrame {
    invalid("", &format!("frame over {limit} bytes"))
}

/// Error messages are cut to this many bytes: a serde message can quote a
/// whole input value.
const MAX_MESSAGE_BYTES: usize = 256;

fn error(id: &str, code: ErrorCode, message: &str) -> ResFrame {
    let end = message.floor_char_boundary(MAX_MESSAGE_BYTES);
    ResFrame::err(
        id,
        WireError {
            code,
            message: message[..end].into(),
            reason: None,
        },
    )
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use serde_json::json;

    use super::*;

    use crate::transport::tests::{TOKEN, token};

    const LIMITS: Limits = Limits {
        max_frame_bytes: 1 << 20,
        max_outstanding_requests: 32,
        max_queued_inputs: 16,
    };

    fn json_of(res: &ResFrame) -> Value {
        serde_json::to_value(Frame::Res(res.clone())).expect("response serializes")
    }

    fn hello(id: &str, data: &Value) -> String {
        json!({"v": 1, "kind": "req", "id": id, "type": "hello", "data": data}).to_string()
    }

    #[test]
    fn hello_with_the_token_opens_the_listener() {
        let (_dir, token) = token();
        let mut gate = Gate::new(Mode::Listen, Some(&token), LIMITS);
        let text = hello(
            "h1",
            &json!({"proto": [2, 1], "token": TOKEN, "deltas": false}),
        );
        let Verdict::Ready(hello, res) = gate.on_text(&text) else {
            unreachable!("hello with the token succeeds");
        };
        assert!(!hello.deltas);
        assert_eq!(
            json_of(&res),
            json!({"v": 1, "kind": "res", "id": "h1", "ok": true, "data": {
                "proto": 1, "build": crate::BUILD, "mode": "listen",
                "limits": {"max_frame_bytes": 1 << 20, "max_outstanding_requests": 32,
                           "max_queued_inputs": 16}}})
        );
        let send = json!({"v": 1, "kind": "req", "id": "s", "type": "session.list"}).to_string();
        assert_matches!(gate.on_text(&send), Verdict::Forward(req) if req.id == "s");
        assert_matches!(
            gate.on_text(&text),
            Verdict::Reply(res) if res.error.as_ref().is_some_and(|e| e.code == ErrorCode::Invalid)
        );
        let event = json!({"v": 1, "kind": "event", "sid": "", "seq": 0, "type": "x", "data": {}});
        assert_matches!(gate.on_text(&event.to_string()), Verdict::Skip);
        assert_matches!(
            gate.on_text("{"),
            Verdict::Reply(res) if res.id.is_empty()
        );
    }

    #[test]
    fn every_token_failure_gets_the_same_denied_response() {
        let (_dir, token) = token();
        let denied = |id: &str| {
            json!({"v": 1, "kind": "res", "id": id, "ok": false,
                   "error": {"code": "denied", "message": "authentication failed"}})
        };
        for data in [
            json!({"proto": [1]}),
            json!({"proto": [1], "token": null}),
            json!({"proto": [1], "token": 7}),
            json!({"proto": [1], "token": "cta_00"}),
            json!({"proto": [1], "token": TOKEN.replace("cta_0", "cta_1")}),
            json!({"proto": "bad", "token": "wrong"}),
            json!("not an object"),
        ] {
            let mut gate = Gate::new(Mode::Listen, Some(&token), LIMITS);
            let verdict = gate.on_text(&hello("h", &data));
            let Verdict::Refuse(res) = verdict else {
                unreachable!("{data} is refused, got {verdict:?}");
            };
            assert_eq!(json_of(&res), denied("h"), "{data}");
        }
    }

    #[test]
    fn bad_first_frames_are_refused() {
        let (_dir, token) = token();
        let first = |text: &str| Gate::new(Mode::Listen, Some(&token), LIMITS).on_text(text);
        let req = json!({"v": 1, "kind": "req", "id": "c7", "type": "session.list", "data": {}});
        let event = json!({"v": 1, "kind": "event", "sid": "", "seq": 0, "type": "x", "data": {}});
        let long_id = hello(&"x".repeat(65), &json!({"proto": [1], "token": TOKEN}));
        for (text, id) in [
            (req.to_string(), "c7"),
            ("not json".to_owned(), ""),
            ("{\"v\":1,\"kind\":\"req\",\"id\":\"c\"}".to_owned(), ""),
            (event.to_string(), ""),
            (long_id, ""),
        ] {
            let Verdict::Refuse(res) = first(&text) else {
                unreachable!("{text} is refused");
            };
            assert_eq!(res.id, id, "{text}");
            assert_eq!(
                res.error.map(|e| e.code),
                Some(ErrorCode::Invalid),
                "{text}"
            );
        }
    }

    #[test]
    fn a_failed_hello_leaves_the_connection_waiting() {
        let (_dir, token) = token();
        let mut gate = Gate::new(Mode::Listen, Some(&token), LIMITS);
        let code = |verdict| match verdict {
            Verdict::Reply(res) => res.error.map(|e| e.code),
            other => unreachable!("expected a reply, got {other:?}"),
        };
        assert_eq!(
            code(gate.on_text(&hello("a", &json!({"proto": [2], "token": TOKEN})))),
            Some(ErrorCode::Unsupported)
        );
        assert_eq!(
            code(gate.on_text(&hello(
                "b",
                &json!({"proto": [1], "token": TOKEN, "client": {"name": "x"}})
            ))),
            Some(ErrorCode::Invalid)
        );
        let req = json!({"v": 1, "kind": "req", "id": "c", "type": "session.list"});
        assert_eq!(
            code(gate.on_text(&req.to_string())),
            Some(ErrorCode::Invalid)
        );
        let quoted = hello("q", &json!({"proto": "é".repeat(1000), "token": TOKEN}));
        let Verdict::Reply(res) = gate.on_text(&quoted) else {
            unreachable!("a bad proto is invalid");
        };
        let message = res.error.map(|e| e.message).unwrap_or_default();
        assert!(
            message.starts_with("invalid data: ") && message.len() <= 256,
            "{message}"
        );
        assert_matches!(
            gate.on_text(&hello("d", &json!({"proto": [1], "token": TOKEN}))),
            Verdict::Ready(..)
        );
    }

    #[test]
    fn stdio_and_connect_ignore_the_token() {
        for mode in [Mode::Stdio, Mode::Connect] {
            let mut gate = Gate::new(mode, None, LIMITS);
            let Verdict::Ready(_, res) =
                gate.on_text(&hello("h", &json!({"proto": [1], "token": "anything"})))
            else {
                unreachable!("hello succeeds");
            };
            assert_eq!(
                res.data.and_then(|d| d.get("mode").cloned()),
                Some(serde_json::to_value(mode).expect("mode serializes"))
            );
        }
    }
}
