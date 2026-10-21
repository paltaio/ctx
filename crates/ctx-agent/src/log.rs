//! Log lines on stderr, one per message: `<RFC 3339 UTC time> <level>
//! <message>`. Messages above the process's level are dropped.

use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU8, Ordering};

/// Message levels, from the most to the least severe. A process logs the
/// messages at or above its level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
}

impl Level {
    /// Reads `error`, `warn`, `info` or `debug`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "error" => Some(Self::Error),
            "warn" => Some(Self::Warn),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            _ => None,
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Error,
            1 => Self::Warn,
            2 => Self::Info,
            _ => Self::Debug,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
        }
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

static LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);

/// Sets the level for every thread of the process. `info` until set.
pub fn set_level(level: Level) {
    LEVEL.store(level as u8, Ordering::Relaxed);
}

fn level() -> Level {
    Level::from_u8(LEVEL.load(Ordering::Relaxed))
}

fn enabled(level: Level) -> bool {
    level <= self::level()
}

pub fn error(message: impl fmt::Display) {
    log(Level::Error, message);
}

pub fn warn(message: impl fmt::Display) {
    log(Level::Warn, message);
}

pub fn info(message: impl fmt::Display) {
    log(Level::Info, message);
}

pub fn debug(message: impl fmt::Display) {
    log(Level::Debug, message);
}

/// Writes one line to stderr when `level` is enabled. A failed write is
/// dropped: there is nowhere else to report it.
pub fn log(level: Level, message: impl fmt::Display) {
    if enabled(level) {
        let _ = write_line(
            &mut io::stderr().lock(),
            &crate::store::now(),
            level,
            message,
        );
    }
}

/// Formats the line first and writes it with one call, so lines from
/// different threads do not interleave. Newlines in the message become
/// spaces, so one message stays one line.
fn write_line(
    out: &mut impl Write,
    time: &str,
    level: Level,
    message: impl fmt::Display,
) -> io::Result<()> {
    let text = message.to_string().replace(['\r', '\n'], " ");
    out.write_all(format!("{time} {level} {text}\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_carry_time_level_and_message() {
        let mut out = Vec::new();
        write_line(
            &mut out,
            "2026-10-20T14:00:00.000Z",
            Level::Warn,
            format_args!("session {} is slow\nreally", "s1"),
        )
        .expect("write to a vector");
        assert_eq!(
            String::from_utf8(out).expect("utf-8"),
            "2026-10-20T14:00:00.000Z warn session s1 is slow really\n"
        );
    }

    #[test]
    fn levels_round_trip() {
        for level in [Level::Error, Level::Warn, Level::Info, Level::Debug] {
            assert_eq!(Level::from_u8(level as u8), level);
            assert_eq!(Level::parse(level.as_str()), Some(level));
        }
        assert_eq!(Level::parse("trace"), None);
    }

    #[test]
    fn the_level_filters_messages() {
        set_level(Level::Warn);
        assert!(enabled(Level::Error));
        assert!(enabled(Level::Warn));
        assert!(!enabled(Level::Info));
        set_level(Level::Info);
        assert!(enabled(Level::Info));
        assert!(!enabled(Level::Debug));
    }
}
