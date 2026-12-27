//! Loop detection: the same call with the same result, or the same short
//! cycle of them, repeated five times in a row within a turn.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use serde_json::Value;

use crate::provider::parse_arguments;
use crate::store::InputPart;

/// Appended to the result of the call that completes the first repeat.
pub(crate) const LOOP_NOTE: &str = "\n\n[ctx-agent: this call returned the same result 5 times in a row. Stop repeating it; check whether it makes progress and change approach.]";

/// Times a cycle repeats before it is a loop.
const REPEATS: usize = 5;
/// The longest cycle looked for.
const LONGEST_CYCLE: usize = 5;
/// Keys kept per turn.
const KEPT: usize = REPEATS * LONGEST_CYCLE;
/// A call that ran this long waited for something, which is no loop.
const WAITED: Duration = Duration::from_secs(10);

/// A call's key: its name, its arguments with object keys sorted, or the
/// raw argument text when it is not an object, and its result. `spill`, the
/// file that holds the whole output, has a new name for every call and is
/// left out.
pub(crate) fn call_key(name: &str, args: &str, result: &[InputPart], spill: Option<&str>) -> u64 {
    let canonical = match parse_arguments(args) {
        Ok(map) => Value::Object(map).to_string(),
        Err(_) => args.to_owned(),
    };
    let mut hasher = DefaultHasher::new();
    format!("{name}:{canonical}").hash(&mut hasher);
    for part in result {
        match (part, spill) {
            (InputPart::Text(text), Some(spill)) => text.replace(spill, "").hash(&mut hasher),
            _ => part.hash(&mut hasher),
        }
    }
    hasher.finish()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Detection {
    None,
    /// A loop with no warning yet: the call's result gets [`LOOP_NOTE`].
    First,
    /// A loop that goes on after its warning: the turn ends.
    Second,
}

/// The keys of a turn's last calls.
#[derive(Debug, Default)]
pub(crate) struct Window {
    keys: Vec<u64>,
    /// The keys of the loops warned about.
    warned: Vec<u64>,
}

impl Window {
    /// Counts a call that took `ran`.
    pub(crate) fn push(&mut self, key: u64, ran: Duration) -> Detection {
        if ran >= WAITED {
            *self = Self::default();
            return Detection::None;
        }
        self.keys.push(key);
        if self.keys.len() > KEPT {
            self.keys.remove(0);
        }
        let Some(cycle) = self.cycle() else {
            return Detection::None;
        };
        if cycle.iter().all(|key| self.warned.contains(key)) {
            return Detection::Second;
        }
        let cycle = cycle.to_vec();
        self.warned.extend(cycle);
        Detection::First
    }

    /// The last `k` keys, for the least `k` up to 5 for which the last `5k`
    /// keys are those repeated five times.
    fn cycle(&self) -> Option<&[u64]> {
        (1..=LONGEST_CYCLE).find_map(|k| {
            let tail = &self.keys[self.keys.len().checked_sub(REPEATS * k)?..];
            let cycle = &tail[tail.len() - k..];
            tail.chunks(k).all(|chunk| chunk == cycle).then_some(cycle)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUICK: Duration = Duration::from_millis(5);

    fn key(name: &str, args: &str, result: &str) -> u64 {
        call_key(name, args, &[InputPart::Text(result.to_owned())], None)
    }

    #[test]
    fn keys_ignore_object_key_order_and_whitespace() {
        assert_eq!(
            key("read", r#"{"path": "a", "limit": 2}"#, ""),
            key("read", r#"{"limit":2,"path":"a"}"#, "")
        );
        assert_ne!(
            key("read", r#"{"path": "a"}"#, ""),
            key("write", r#"{"path": "a"}"#, "")
        );
        assert_ne!(key("read", "{bad", ""), key("read", "{bad ", ""));
    }

    #[test]
    fn a_sixth_identical_call_is_the_second_detection() {
        let mut window = Window::default();
        let key = key("shell", r#"{"command": "ls"}"#, "");
        let seen: Vec<Detection> = (0..6).map(|_| window.push(key, QUICK)).collect();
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
                seen.push(window.push(i % k, QUICK));
            }
            assert_eq!(seen.last(), Some(&Detection::First), "cycle of {k}");
            assert!(
                seen[..seen.len() - 1].iter().all(|d| *d == Detection::None),
                "cycle of {k}"
            );
        }
        let mut window = Window::default();
        for i in 0..30 {
            assert_eq!(window.push(i % 6, QUICK), Detection::None);
        }
    }

    #[test]
    fn a_different_call_breaks_the_run() {
        let mut window = Window::default();
        for _ in 0..4 {
            window.push(1, QUICK);
        }
        assert_eq!(window.push(2, QUICK), Detection::None);
        for _ in 0..4 {
            assert_eq!(window.push(1, QUICK), Detection::None);
        }
        assert_eq!(window.push(1, QUICK), Detection::First);
    }

    #[test]
    fn a_poll_whose_result_changes_is_no_loop() {
        let mut window = Window::default();
        for i in 0..30 {
            let line = format!("[ {i}/30] building");
            let key = key("shell", r#"{"command": "tail -1 log"}"#, &line);
            assert_eq!(window.push(key, QUICK), Detection::None, "{line}");
        }
    }

    #[test]
    fn the_spill_file_named_in_a_result_does_not_change_its_key() {
        let key = |file: &str| {
            let text = format!("head\n[full output saved to /s/{file}]\ntail");
            call_key("shell", "{}", &[InputPart::Text(text)], Some(file))
        };
        assert_eq!(key("spill/t1-s1-c1.txt"), key("spill/t1-s2-c1.txt"));
    }

    #[test]
    fn a_call_of_ten_seconds_starts_the_count_again() {
        let mut window = Window::default();
        for _ in 0..30 {
            assert_eq!(window.push(1, WAITED), Detection::None);
        }
        for _ in 0..5 {
            window.push(1, QUICK);
        }
        for _ in 0..4 {
            assert_eq!(window.push(2, WAITED), Detection::None);
            for _ in 0..4 {
                assert_eq!(window.push(1, QUICK), Detection::None);
            }
        }
        assert_eq!(window.push(1, QUICK), Detection::First);
    }

    #[test]
    fn each_loop_gets_one_warning() {
        let mut window = Window::default();
        let mut run = |key| (0..5).map(|_| window.push(key, QUICK)).last();
        assert_eq!(run(1), Some(Detection::First));
        assert_eq!(run(2), Some(Detection::First));
        assert_eq!(run(1), Some(Detection::Second));
    }
}
