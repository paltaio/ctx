//! Callback calls: tool calls the client runs. The call waits for a
//! `tool.result` from any connection, or for its timeout, with the session
//! in `waiting_input` and no run slot held. Once it has its result, the
//! turn asks for a slot and goes on when the slot is granted.

use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use super::calls::PendingCall;
use super::{Flow, Worker};
use crate::input;
use crate::internal::SlotCause;
use crate::protocol::{
    ErrorCode, Event, PendingCallback, ResFrame, SessionState, ToolCallback, ToolOutcome,
    ToolResult,
};
use crate::provider::cut;
use crate::store::{self, InputPart, StoreError};

/// Text a result keeps, counted over its text parts.
const RESULT_BYTES: usize = 64 << 10;
/// Ends a text cut to [`RESULT_BYTES`].
const CUT_MARKER: &str = "[... truncated to 64 KiB by ctx-agent]";
/// Stored for an interrupted turn, a turn timeout and a session end.
pub(super) const INTERRUPTED: &str = "[interrupted]";

/// A callback call waiting for its result.
#[derive(Debug)]
pub(super) struct Callback {
    pub(super) call: PendingCall,
    /// The parsed arguments.
    pub(super) args: Value,
    timeout_s: u32,
    /// When its `tool.callback` went out.
    started: String,
    pub(super) timeout_at: Instant,
}

impl Callback {
    pub(super) fn pending(&self) -> PendingCallback {
        PendingCallback {
            call_id: self.call.call_id.clone(),
            tool: self.call.name.clone(),
            args: self.args.clone(),
            timeout_s: self.timeout_s,
            started: self.started.clone(),
        }
    }
}

/// `text` cut at a character boundary to `room` bytes and ending with
/// `marker` on a line of its own, or unchanged when it fits. With nothing
/// kept, the marker stands alone.
pub(super) fn cut_text(text: String, room: usize, marker: &str) -> String {
    if text.len() <= room {
        return text;
    }
    match cut(&text, room) {
        "" => marker.to_owned(),
        kept => format!("{kept}\n{marker}"),
    }
}

/// The parts of an answer as the result stores them: empty text parts
/// dropped, then the text parts cut to [`RESULT_BYTES`] in order; the
/// part that crosses the limit ends with the cut marker and the text
/// parts after it are dropped. Images stay. A result left with no part is
/// a text saying the tool returned nothing.
fn result_parts(name: &str, parts: Vec<InputPart>) -> Vec<InputPart> {
    let parts: Vec<InputPart> = parts
        .into_iter()
        .filter(|part| !matches!(part, InputPart::Text(text) if text.is_empty()))
        .collect();
    if parts.is_empty() {
        return vec![InputPart::Text(format!(
            "[callback tool {name} returned an empty result]"
        ))];
    }
    let mut room = Some(RESULT_BYTES);
    parts
        .into_iter()
        .filter_map(|part| match part {
            InputPart::Text(text) => {
                let left = room?;
                if text.len() > left {
                    room = None;
                } else {
                    room = Some(left - text.len());
                }
                Some(InputPart::Text(cut_text(text, left, CUT_MARKER)))
            }
            other => Some(other),
        })
        .collect()
}

/// The stored text of an `error` answer.
fn error_text(name: &str, error: String) -> String {
    format!(
        "callback tool {name} failed: {}",
        cut_text(error, RESULT_BYTES, CUT_MARKER)
    )
}

impl Worker {
    /// The running callback call, if any.
    fn callback(&self) -> Option<&Callback> {
        self.calls()?.callback.as_deref()
    }

    /// The callback calls awaiting a `tool.result`: at most one.
    pub(super) fn pending_callbacks(&self) -> Vec<PendingCallback> {
        self.callback().map(Callback::pending).into_iter().collect()
    }

    /// Starts callback call `call` with the parsed arguments `args`, to be
    /// answered within `timeout_s`: the client is asked for its result,
    /// and the session waits in `waiting_input`, which holds no run slot.
    pub(super) fn start_callback(
        &mut self,
        call: PendingCall,
        args: Map<String, Value>,
        timeout_s: u32,
    ) -> Result<(), StoreError> {
        let args = Value::Object(args);
        self.emit(&Event::ToolCallback(ToolCallback {
            call_id: call.call_id.clone(),
            tool: call.name.clone(),
            args: args.clone(),
            agent_id: self.sid.clone(),
            timeout_s,
        }));
        let callback = Callback {
            call,
            args,
            timeout_s,
            started: store::now(),
            timeout_at: Instant::now() + Duration::from_secs(timeout_s.into()),
        };
        if let Some(calls) = self.calls_mut() {
            calls.callback = Some(Box::new(callback));
        }
        self.change_state(SessionState::WaitingInput)
    }

    /// `tool.result`: an answer to the running callback call is checked and
    /// becomes its result. An answer to a call already resolved is `stale`;
    /// one to any other call `not_found`.
    pub(super) fn on_tool_result(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let Some(answer) = self.decode::<ToolResult>(&id, data) else {
            return Ok(Flow::Continue);
        };
        let call_id = answer.call_id;
        let Some(name) = self
            .callback()
            .filter(|callback| callback.call.call_id == call_id)
            .map(|callback| callback.call.name.clone())
        else {
            if self.resolved.contains(&call_id) || self.conversation.has_result(&call_id) {
                let message = format!("callback call {call_id} is already resolved");
                self.reply_error(&id, ErrorCode::Stale, None, message);
            } else {
                let message = format!("no callback call {call_id} is pending");
                self.reply_error(&id, ErrorCode::NotFound, None, message);
            }
            return Ok(Flow::Continue);
        };
        let (ok, parts) = match answer.outcome {
            ToolOutcome::Result(content) => match input::decode_tool_result(content) {
                Ok(parts) => (true, result_parts(&name, parts)),
                Err(e) => {
                    self.reply_error(&id, ErrorCode::Invalid, None, e.to_string());
                    return Ok(Flow::Continue);
                }
            },
            ToolOutcome::Error(error) => (false, vec![InputPart::Text(error_text(&name, error))]),
        };
        self.resolve_callback(ok, parts, true)?;
        self.reply(ResFrame::ok(id, None));
        self.await_slot();
        Ok(Flow::Continue)
    }

    /// The running callback call has had no answer within its timeout.
    pub(super) fn callback_due(&mut self) -> Result<(), StoreError> {
        let Some(callback) = self.callback() else {
            return Ok(());
        };
        if Instant::now() < callback.timeout_at {
            return Ok(());
        }
        let text = format!(
            "callback tool {} got no result within {} s",
            callback.call.name, callback.timeout_s
        );
        self.resolve_callback(false, vec![InputPart::Text(text)], true)?;
        self.await_slot();
        Ok(())
    }

    /// Records the running callback call's result. `counted`: loop
    /// detection counts the call, and the turn goes on after it.
    pub(super) fn resolve_callback(
        &mut self,
        ok: bool,
        parts: Vec<InputPart>,
        counted: bool,
    ) -> Result<(), StoreError> {
        let Some(call) = self.callback().map(|callback| callback.call.clone()) else {
            return Ok(());
        };
        self.resolved.insert(call.call_id.clone());
        self.finish_parts(
            &call,
            ok,
            parts,
            None,
            counted,
            crate::store::Told::default(),
        )
    }

    /// A callback call has its result and the turn goes on: it asks for a
    /// run slot and stays in `waiting_input` until the grant.
    fn await_slot(&mut self) {
        let Some(turn) = &mut self.turn else {
            return;
        };
        turn.slot_wait = true;
        self.request_slot(SlotCause::Callback);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Attachment;

    fn texts(parts: &[InputPart]) -> Vec<&str> {
        parts
            .iter()
            .filter_map(|part| match part {
                InputPart::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn image(n: u32) -> InputPart {
        InputPart::Image {
            media_type: "image/png".into(),
            file: Attachment {
                n,
                name: "image.png".into(),
                data: vec![0x89],
            },
        }
    }

    #[test]
    fn an_empty_result_is_stored_as_a_note() {
        for parts in [vec![], vec![InputPart::Text(String::new())]] {
            assert_eq!(
                result_parts("pick_file", parts),
                vec![InputPart::Text(
                    "[callback tool pick_file returned an empty result]".into()
                )]
            );
        }
        let kept = result_parts("pick", vec![InputPart::Text(String::new()), image(2)]);
        assert_eq!(kept, vec![image(2)]);
    }

    #[test]
    fn text_parts_are_cut_together_at_64_kib_and_images_stay() {
        let first = "a".repeat(RESULT_BYTES - 2);
        let parts = vec![
            InputPart::Text(first.clone()),
            image(2),
            InputPart::Text("\u{e9}\u{e9}z".into()),
            InputPart::Text("dropped".into()),
            image(5),
        ];
        let stored = result_parts("t", parts);
        assert_eq!(stored.len(), 4);
        assert_eq!(stored[1], image(2));
        assert_eq!(stored[3], image(5));
        assert_eq!(
            texts(&stored),
            [
                first.as_str(),
                "\u{e9}\n[... truncated to 64 KiB by ctx-agent]"
            ]
        );
        let exact = "b".repeat(RESULT_BYTES);
        assert_eq!(
            texts(&result_parts("t", vec![InputPart::Text(exact.clone())])),
            [exact.as_str()]
        );
        let full = vec![
            InputPart::Text(exact.clone()),
            InputPart::Text("over".into()),
        ];
        assert_eq!(
            texts(&result_parts("t", full)),
            [exact.as_str(), CUT_MARKER]
        );
    }

    #[test]
    fn an_error_is_cut_before_its_prefix() {
        assert_eq!(
            error_text("pick_file", "user closed the dialog".into()),
            "callback tool pick_file failed: user closed the dialog"
        );
        let long = error_text("t", "x".repeat(RESULT_BYTES + 10));
        assert!(long.starts_with("callback tool t failed: xxx"));
        assert!(long.ends_with(&format!("x\n{CUT_MARKER}")));
        assert_eq!(
            long.len(),
            "callback tool t failed: ".len() + RESULT_BYTES + 1 + CUT_MARKER.len()
        );
    }
}
