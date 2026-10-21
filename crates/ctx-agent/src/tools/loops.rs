//! Loop detection: the same call, or the same short cycle of calls,
//! repeated five times in a row within a turn.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use serde_json::Value;

use crate::provider::parse_arguments;

/// Appended to the result of the call that completes the first repeat.
pub(crate) const LOOP_NOTE: &str = "\n\n[ctx-agent: this call and its arguments repeated 5 times in a row. Stop repeating it; check whether it makes progress and change approach.]";

/// Times a cycle repeats before it is a loop.
const REPEATS: usize = 5;
/// The longest cycle looked for.
const LONGEST_CYCLE: usize = 5;
/// Keys kept per turn.
const KEPT: usize = REPEATS * LONGEST_CYCLE;

/// A call's key: its name and its arguments with object keys sorted, or
/// the raw argument text when it is not an object.
pub(crate) fn call_key(name: &str, args: &str) -> u64 {
    let canonical = match parse_arguments(args) {
        Ok(map) => Value::Object(map).to_string(),
        Err(_) => args.to_owned(),
    };
    let mut hasher = DefaultHasher::new();
    format!("{name}:{canonical}").hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Detection {
    None,
    /// The first loop of the turn: the call's result gets [`LOOP_NOTE`].
    First,
    /// A loop after the warning: the turn ends.
    Second,
}

/// The keys of a turn's last calls.
#[derive(Debug, Default)]
pub(crate) struct Window {
    keys: Vec<u64>,
    detections: u32,
}

impl Window {
    /// Counts a call that ran.
    pub(crate) fn push(&mut self, key: u64) -> Detection {
        self.keys.push(key);
        if self.keys.len() > KEPT {
            self.keys.remove(0);
        }
        if !self.repeating() {
            return Detection::None;
        }
        self.detections += 1;
        if self.detections == 1 {
            Detection::First
        } else {
            Detection::Second
        }
    }

    /// For some cycle length `k` up to 5, the last `5k` keys are the last
    /// `k` keys repeated five times.
    fn repeating(&self) -> bool {
        (1..=LONGEST_CYCLE).any(|k| {
            let n = REPEATS * k;
            self.keys.len() >= n && {
                let tail = &self.keys[self.keys.len() - n..];
                let cycle = &tail[n - k..];
                tail.chunks(k).all(|chunk| chunk == cycle)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_ignore_object_key_order_and_whitespace() {
        assert_eq!(
            call_key("read", r#"{"path": "a", "limit": 2}"#),
            call_key("read", r#"{"limit":2,"path":"a"}"#)
        );
        assert_ne!(
            call_key("read", r#"{"path": "a"}"#),
            call_key("write", r#"{"path": "a"}"#)
        );
        assert_ne!(call_key("read", "{bad"), call_key("read", "{bad "));
    }

    #[test]
    fn a_sixth_identical_call_is_the_second_detection() {
        let mut window = Window::default();
        let key = call_key("shell", r#"{"command": "ls"}"#);
        let seen: Vec<Detection> = (0..6).map(|_| window.push(key)).collect();
        assert_eq!(
            seen,
            [
                Detection::None,
                Detection::None,
                Detection::None,
                Detection::None,
                Detection::First,
                Detection::Second
            ]
        );
    }

    #[test]
    fn cycles_up_to_five_calls_are_found() {
        for k in 1..=5_u64 {
            let mut window = Window::default();
            let mut seen = Vec::new();
            for i in 0..(5 * k) {
                seen.push(window.push(i % k));
            }
            assert_eq!(seen.last(), Some(&Detection::First), "cycle of {k}");
            assert!(
                seen[..seen.len() - 1].iter().all(|d| *d == Detection::None),
                "cycle of {k}"
            );
        }
        let mut window = Window::default();
        for i in 0..30 {
            assert_eq!(window.push(i % 6), Detection::None);
        }
    }

    #[test]
    fn a_different_call_breaks_the_run() {
        let mut window = Window::default();
        for _ in 0..4 {
            window.push(1);
        }
        assert_eq!(window.push(2), Detection::None);
        for _ in 0..4 {
            assert_eq!(window.push(1), Detection::None);
        }
        assert_eq!(window.push(1), Detection::First);
    }
}
