//! The client at the other end of stdin: the messages it sent and the
//! request ids it chose.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, Write};

use serde_json::Value;

use crate::Played;

#[derive(Default)]
pub(crate) struct Client {
    /// Messages read while waiting for another one.
    unmatched: Vec<Value>,
    /// The ids the client sent, by the captured id each stands for.
    ids: HashMap<String, Value>,
    record: Option<File>,
}

impl Client {
    pub(crate) fn record(&mut self, file: File) {
        self.record = Some(file);
    }

    /// The next stdin line with its newline, empty at the end of input.
    pub(crate) fn read_line(&mut self) -> io::Result<String> {
        let mut line = String::new();
        io::stdin().lock().read_line(&mut line)?;
        if let Some(file) = &mut self.record {
            file.write_all(line.as_bytes())?;
        }
        Ok(line)
    }

    /// Waits for a message with the method and maps `captured`, the id
    /// the request had in the capture, to the id it has here.
    pub(crate) fn request(&mut self, method: &str, captured: &Value) -> Played<()> {
        let message = self.wait(|message| message["method"] == method)?;
        if !captured.is_null() {
            self.ids.insert(captured.to_string(), message["id"].clone());
        }
        Ok(())
    }

    /// Waits for the client's answer to an engine request.
    pub(crate) fn answer(&mut self, id: &Value) -> Played<()> {
        self.wait(|message| message.get("method").is_none() && message["id"] == *id)?;
        Ok(())
    }

    fn wait(&mut self, wanted: impl Fn(&Value) -> bool) -> Played<Value> {
        if let Some(at) = self.unmatched.iter().position(&wanted) {
            return Ok(self.unmatched.remove(at));
        }
        loop {
            let line = self.read_line()?;
            if line.is_empty() {
                return Err("stdin ended first".into());
            }
            let message = serde_json::from_str(&line)?;
            if wanted(&message) {
                return Ok(message);
            }
            self.unmatched.push(message);
        }
    }

    /// The line under the client's own id, when it is a response whose
    /// captured id stands for a different one.
    pub(crate) fn readdress(&self, line: &[u8]) -> Option<Vec<u8>> {
        if self.ids.is_empty() {
            return None;
        }
        let mut message: Value = serde_json::from_slice(line).ok()?;
        if message.get("method").is_some() {
            return None;
        }
        let id = message.get_mut("id")?;
        let sent = self.ids.get(&id.to_string())?;
        if id == sent {
            return None;
        }
        *id = sent.clone();
        Some(format!("{message}\n").into_bytes())
    }
}
