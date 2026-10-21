//! The server-sent events reader every streaming dialect uses. Lines end
//! at `\n`, with one trailing `\r` removed. `data:` lines accumulate, one
//! space after the colon removed; a blank line dispatches the event.
//! Comment lines (`:`), `event:` lines and every other field are ignored,
//! since each payload carries its own type.

use std::fmt;

/// An event whose data passes this many bytes fails the stream.
pub(crate) const MAX_EVENT_BYTES: usize = 8 << 20;

#[derive(Debug, Default)]
pub(crate) struct SseReader {
    /// The line being read.
    line: Vec<u8>,
    /// The data of the event being read.
    data: Vec<u8>,
    has_data: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SseError {
    Oversize,
    NotUtf8,
}

impl fmt::Display for SseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oversize => write!(
                f,
                "the stream sent an event larger than {MAX_EVENT_BYTES} bytes"
            ),
            Self::NotUtf8 => write!(f, "the stream sent an event that is not UTF-8"),
        }
    }
}

impl SseReader {
    /// Reads `bytes` and returns the data of every event they complete.
    pub(crate) fn feed(&mut self, bytes: &[u8]) -> Result<Vec<String>, SseError> {
        let mut events = Vec::new();
        let mut rest = bytes;
        while let Some(end) = rest.iter().position(|&b| b == b'\n') {
            self.line.extend_from_slice(&rest[..end]);
            rest = &rest[end + 1..];
            let line = std::mem::take(&mut self.line);
            if let Some(event) = self.line_done(&line)? {
                events.push(event);
            }
        }
        self.line.extend_from_slice(rest);
        let partial = self
            .line
            .strip_prefix(b"data:")
            .map_or(self.line.len(), |value| {
                value.strip_prefix(b" ").unwrap_or(value).len()
            });
        if self.data.len() + partial > MAX_EVENT_BYTES {
            return Err(SseError::Oversize);
        }
        Ok(events)
    }

    fn line_done(&mut self, line: &[u8]) -> Result<Option<String>, SseError> {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            if !std::mem::take(&mut self.has_data) {
                return Ok(None);
            }
            let data = std::mem::take(&mut self.data);
            return String::from_utf8(data)
                .map(Some)
                .map_err(|_| SseError::NotUtf8);
        }
        if let Some(value) = line.strip_prefix(b"data:") {
            let value = value.strip_prefix(b" ").unwrap_or(value);
            if self.has_data {
                self.data.push(b'\n');
            }
            self.data.extend_from_slice(value);
            self.has_data = true;
            if self.data.len() > MAX_EVENT_BYTES {
                return Err(SseError::Oversize);
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(chunks: &[&[u8]]) -> Result<Vec<String>, SseError> {
        let mut reader = SseReader::default();
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(reader.feed(chunk)?);
        }
        Ok(events)
    }

    #[test]
    fn crlf_lines_and_one_space_after_data_are_removed() {
        let events = read(&[b"event: ping\r\ndata: {\"a\":1}\r\n\r\ndata:{\"b\":2}\n\n"]);
        assert_eq!(events, Ok(vec![r#"{"a":1}"#.into(), r#"{"b":2}"#.into()]));
        let events = read(&[b"data:  two spaces\n\n"]);
        assert_eq!(events, Ok(vec![" two spaces".into()]));
    }

    #[test]
    fn events_split_across_chunks_and_comments_are_read() {
        let events = read(&[b": keep-alive\n\nda", b"ta: one\r", b"\ndata: two\n", b"\n"]);
        assert_eq!(events, Ok(vec!["one\ntwo".into()]));
    }

    #[test]
    fn a_blank_line_without_data_dispatches_nothing() {
        assert_eq!(read(&[b"event: x\n\n\n"]), Ok(vec![]));
    }

    #[test]
    fn an_event_over_the_cap_fails() {
        let big = vec![b'a'; MAX_EVENT_BYTES];
        let mut reader = SseReader::default();
        assert_eq!(reader.feed(b"data: "), Ok(vec![]));
        assert_eq!(reader.feed(&big), Ok(vec![]));
        assert_eq!(reader.feed(b"b"), Err(SseError::Oversize));
        let line = [b"data: ".as_slice(), &big, b"\ndata: b\n"].concat();
        assert_eq!(read(&[&line]), Err(SseError::Oversize));
    }

    #[test]
    fn data_that_is_not_utf8_fails() {
        assert_eq!(read(&[b"data: \xff\n\n"]), Err(SseError::NotUtf8));
    }
}
