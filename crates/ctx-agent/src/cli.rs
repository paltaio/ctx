use std::fmt;
use std::path::PathBuf;

use ctx_agent::config::{ListenFlags, SOCKET_ADDR_EXPECTED};
use ctx_agent::log::Level;
use ctx_agent::update::Mode;

#[derive(Debug, PartialEq)]
pub(crate) enum Command {
    Serve(Serve),
    Stdio(Stdio),
    Send(Send),
    Update(Update),
    Version,
    Help,
    Worker(Worker),
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Serve {
    pub(crate) config: Option<PathBuf>,
    pub(crate) state_dir: Option<PathBuf>,
    pub(crate) listen: ListenFlags,
    pub(crate) connect: Option<String>,
    pub(crate) log_level: Option<Level>,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Stdio {
    pub(crate) config: Option<PathBuf>,
    pub(crate) state_dir: Option<PathBuf>,
    pub(crate) log_level: Option<Level>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Send {
    pub(crate) listen: Option<std::net::SocketAddr>,
    pub(crate) config: Option<PathBuf>,
    /// A session id or title.
    pub(crate) session: String,
    /// The message, or `-` for stdin.
    pub(crate) text: String,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Update {
    pub(crate) config: Option<PathBuf>,
    pub(crate) url: Option<String>,
    pub(crate) mode: Mode,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Worker {
    pub(crate) state_dir: PathBuf,
    pub(crate) session: String,
    pub(crate) log_level: Level,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum UsageError {
    NotUtf8,
    NoSubcommand,
    UnknownSubcommand(String),
    UnknownArgument {
        command: &'static str,
        arg: String,
    },
    MissingValue {
        command: &'static str,
        flag: &'static str,
    },
    Repeated {
        command: &'static str,
        flag: &'static str,
    },
    MissingFlag {
        command: &'static str,
        flag: &'static str,
    },
    InvalidLogLevel {
        command: &'static str,
        value: String,
    },
    Combined {
        command: &'static str,
        flags: [&'static str; 2],
    },
    InvalidFlag {
        command: &'static str,
        flag: &'static str,
        reason: &'static str,
    },
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotUtf8 => write!(f, "ctx-agent: arguments must be valid UTF-8"),
            Self::NoSubcommand => write!(
                f,
                "ctx-agent: missing subcommand (serve, stdio, send, update, version, help)"
            ),
            Self::UnknownSubcommand(name) => write!(f, "ctx-agent: unknown subcommand '{name}'"),
            Self::UnknownArgument { command, arg } => {
                write!(f, "ctx-agent {command}: unknown argument '{arg}'")
            }
            Self::MissingValue { command, flag } => {
                write!(f, "ctx-agent {command}: {flag} needs a value")
            }
            Self::Repeated { command, flag } => {
                write!(f, "ctx-agent {command}: {flag} given more than once")
            }
            Self::MissingFlag { command, flag } => {
                write!(f, "ctx-agent {command}: {flag} is required")
            }
            Self::InvalidLogLevel { command, value } => write!(
                f,
                "ctx-agent {command}: unknown log level '{value}' (error, warn, info, debug)"
            ),
            Self::Combined {
                command,
                flags: [a, b],
            } => write!(f, "ctx-agent {command}: {a} and {b} cannot be combined"),
            Self::InvalidFlag {
                command,
                flag,
                reason,
            } => write!(f, "ctx-agent {command}: {flag}: {reason}"),
        }
    }
}

pub(crate) fn parse(args: impl IntoIterator<Item = String>) -> Result<Command, UsageError> {
    let mut args = args.into_iter();
    let name = args.next().ok_or(UsageError::NoSubcommand)?;
    match name.as_str() {
        "serve" => parse_serve(Args::new("serve", args)).map(Command::Serve),
        "stdio" => parse_stdio(Args::new("stdio", args)).map(Command::Stdio),
        "send" => parse_send(Args::new("send", args)).map(Command::Send),
        "update" => parse_update(Args::new("update", args)).map(Command::Update),
        "version" => match args.next() {
            Some(arg) => Err(UsageError::UnknownArgument {
                command: "version",
                arg,
            }),
            None => Ok(Command::Version),
        },
        "help" | "--help" | "-h" => match args.next() {
            Some(arg) => Err(UsageError::UnknownArgument {
                command: "help",
                arg,
            }),
            None => Ok(Command::Help),
        },
        "worker" => parse_worker(Args::new("worker", args)).map(Command::Worker),
        _ => Err(UsageError::UnknownSubcommand(name)),
    }
}

fn parse_serve(mut args: Args<impl Iterator<Item = String>>) -> Result<Serve, UsageError> {
    let mut serve = Serve::default();
    let mut listen: Option<String> = None;
    let (mut external, mut off) = (false, false);
    while let Some(arg) = args.rest.next() {
        match arg.as_str() {
            "--config" => args.set(&mut serve.config, "--config")?,
            "--state-dir" => args.set(&mut serve.state_dir, "--state-dir")?,
            "--listen" => args.set(&mut listen, "--listen")?,
            "--listen-external" => external = true,
            "--no-listen" => off = true,
            "--connect" => args.set(&mut serve.connect, "--connect")?,
            "--log-level" => args.set_log_level(&mut serve.log_level)?,
            _ => return Err(args.unknown(arg)),
        }
    }
    serve.listen = match (listen, external, off) {
        (None, false, false) => ListenFlags::Keep,
        (None, true, false) => ListenFlags::External,
        (None, false, true) => ListenFlags::Off,
        (Some(addr), external, false) => ListenFlags::On {
            addr: addr.parse().map_err(|_| UsageError::InvalidFlag {
                command: "serve",
                flag: "--listen",
                reason: SOCKET_ADDR_EXPECTED,
            })?,
            external,
        },
        (_, _, true) => {
            return Err(UsageError::InvalidFlag {
                command: "serve",
                flag: "--no-listen",
                reason: "cannot be combined with --listen or --listen-external",
            });
        }
    };
    Ok(serve)
}

fn parse_stdio(mut args: Args<impl Iterator<Item = String>>) -> Result<Stdio, UsageError> {
    let mut stdio = Stdio::default();
    while let Some(arg) = args.rest.next() {
        match arg.as_str() {
            "--config" => args.set(&mut stdio.config, "--config")?,
            "--state-dir" => args.set(&mut stdio.state_dir, "--state-dir")?,
            "--log-level" => args.set_log_level(&mut stdio.log_level)?,
            _ => return Err(args.unknown(arg)),
        }
    }
    Ok(stdio)
}

/// Options come before the session, so the text may start with `--`. An
/// argument out of place may be the text, and errors leave it out.
fn parse_send(mut args: Args<impl Iterator<Item = String>>) -> Result<Send, UsageError> {
    let refused = |flag, reason| UsageError::InvalidFlag {
        command: "send",
        flag,
        reason,
    };
    let mut config = None;
    let mut listen: Option<String> = None;
    let session = loop {
        match args.rest.next() {
            Some(arg) if arg == "--listen" => args.set(&mut listen, "--listen")?,
            Some(arg) if arg == "--config" => args.set(&mut config, "--config")?,
            Some(arg) if arg == "--" => {
                break args.rest.next().ok_or_else(|| args.missing("<session>"))?;
            }
            Some(arg) if arg.starts_with("--") => {
                return Err(refused(
                    "<session>",
                    "only --config and --listen may come before it",
                ));
            }
            Some(session) => break session,
            None => return Err(args.missing("<session>")),
        }
    };
    let text = args.rest.next().ok_or_else(|| args.missing("<text>"))?;
    if args.rest.next().is_some() {
        let reason = "must be one argument; quote it, or give - to read stdin";
        return Err(refused("<text>", reason));
    }
    Ok(Send {
        listen: listen
            .map(|s| {
                s.parse()
                    .map_err(|_| refused("--listen", SOCKET_ADDR_EXPECTED))
            })
            .transpose()?,
        config,
        session,
        text,
    })
}

fn parse_update(mut args: Args<impl Iterator<Item = String>>) -> Result<Update, UsageError> {
    let (mut config, mut url) = (None, None);
    let (mut check, mut force) = (false, false);
    while let Some(arg) = args.rest.next() {
        match arg.as_str() {
            "--config" => args.set(&mut config, "--config")?,
            "--url" => args.set(&mut url, "--url")?,
            "--check" => check = true,
            "--force" => force = true,
            _ => return Err(args.unknown(arg)),
        }
    }
    let mode = match (check, force) {
        (true, true) => {
            return Err(UsageError::Combined {
                command: "update",
                flags: ["--check", "--force"],
            });
        }
        (true, false) => Mode::Check,
        (false, true) => Mode::Force,
        (false, false) => Mode::Install,
    };
    Ok(Update { config, url, mode })
}

fn parse_worker(mut args: Args<impl Iterator<Item = String>>) -> Result<Worker, UsageError> {
    let mut state_dir = None;
    let mut session = None;
    let mut log_level = None;
    while let Some(arg) = args.rest.next() {
        match arg.as_str() {
            "--state-dir" => args.set(&mut state_dir, "--state-dir")?,
            "--session" => args.set(&mut session, "--session")?,
            "--log-level" => args.set_log_level(&mut log_level)?,
            _ => return Err(args.unknown(arg)),
        }
    }
    Ok(Worker {
        state_dir: state_dir.ok_or_else(|| args.missing("--state-dir"))?,
        session: session.ok_or_else(|| args.missing("--session"))?,
        log_level: log_level.ok_or_else(|| args.missing("--log-level"))?,
    })
}

struct Args<I: Iterator> {
    command: &'static str,
    rest: std::iter::Peekable<I>,
}

impl<I: Iterator<Item = String>> Args<I> {
    fn new(command: &'static str, rest: I) -> Self {
        Self {
            command,
            rest: rest.peekable(),
        }
    }

    fn value(&mut self, flag: &'static str) -> Result<String, UsageError> {
        match self.rest.next_if(|next| !next.starts_with("--")) {
            Some(value) => Ok(value),
            None => Err(UsageError::MissingValue {
                command: self.command,
                flag,
            }),
        }
    }

    fn set<T: From<String>>(
        &mut self,
        slot: &mut Option<T>,
        flag: &'static str,
    ) -> Result<(), UsageError> {
        let value = self.value(flag)?;
        self.fill(slot, T::from(value), flag)
    }

    fn set_log_level(&mut self, slot: &mut Option<Level>) -> Result<(), UsageError> {
        let value = self.value("--log-level")?;
        let Some(level) = Level::parse(&value) else {
            return Err(UsageError::InvalidLogLevel {
                command: self.command,
                value,
            });
        };
        self.fill(slot, level, "--log-level")
    }

    fn fill<T>(
        &self,
        slot: &mut Option<T>,
        value: T,
        flag: &'static str,
    ) -> Result<(), UsageError> {
        if slot.is_some() {
            return Err(UsageError::Repeated {
                command: self.command,
                flag,
            });
        }
        *slot = Some(value);
        Ok(())
    }

    fn unknown(&self, arg: String) -> UsageError {
        UsageError::UnknownArgument {
            command: self.command,
            arg,
        }
    }

    fn missing(&self, flag: &'static str) -> UsageError {
        UsageError::MissingFlag {
            command: self.command,
            flag,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<Command, UsageError> {
        parse(args.iter().map(ToString::to_string))
    }

    #[test]
    fn version_takes_no_arguments() {
        assert_eq!(run(&["version"]), Ok(Command::Version));
        assert_eq!(
            run(&["version", "--check"]),
            Err(UsageError::UnknownArgument {
                command: "version",
                arg: "--check".into()
            })
        );
    }

    #[test]
    fn send_accepts_listener_and_config_before_the_session() {
        let addr = "127.0.0.1:8000";
        for args in [
            ["--config", "file", "--listen", addr],
            ["--listen", addr, "--config", "file"],
        ] {
            let mut command = vec!["send"];
            command.extend(args);
            command.extend(["--", "--name", "--text"]);
            assert_eq!(
                run(&command),
                Ok(Command::Send(Send {
                    listen: Some(addr.parse().expect("address")),
                    config: Some("file".into()),
                    session: "--name".into(),
                    text: "--text".into(),
                }))
            );
        }
        assert!(run(&["send", "--listen", "bad", "sid", "hi"]).is_err());
        assert!(run(&["send", "--listen", addr, "--listen", addr, "sid", "hi"]).is_err());
        assert!(
            run(&["send", "--unexpected"])
                .expect_err("flag")
                .to_string()
                .contains("only --config and --listen may come before it")
        );
    }

    #[test]
    fn send_takes_a_session_and_one_text_argument() {
        assert_eq!(
            run(&["send", "--config", "/etc/a.toml", "router", "--- log ---"]),
            Ok(Command::Send(Send {
                listen: None,
                config: Some("/etc/a.toml".into()),
                session: "router".into(),
                text: "--- log ---".into(),
            }))
        );
        assert_eq!(
            run(&["send", "--", "--router", "--- log ---"]),
            Ok(Command::Send(Send {
                listen: None,
                config: None,
                session: "--router".into(),
                text: "--- log ---".into(),
            }))
        );
        for args in [
            &["send"][..],
            &["send", "--"],
            &["send", "router"],
            &["send", "--secret words"],
            &["send", "router", "a", "secret"],
        ] {
            let err = run(args).expect_err("a usage error").to_string();
            assert!(!err.contains("secret"), "{err}");
        }
    }

    #[test]
    fn help_flags_and_subcommand_take_no_arguments() {
        for flag in ["help", "--help", "-h"] {
            assert_eq!(run(&[flag]), Ok(Command::Help), "{flag}");
        }
        assert_eq!(
            run(&["help", "serve"]),
            Err(UsageError::UnknownArgument {
                command: "help",
                arg: "serve".into()
            })
        );
    }

    #[test]
    fn serve_reads_every_flag() {
        let parsed = run(&[
            "serve",
            "--config",
            "/etc/a.toml",
            "--state-dir",
            "/var/a",
            "--listen",
            "0.0.0.0:7420",
            "--listen-external",
            "--connect",
            "wss://example.com/ws",
            "--log-level",
            "debug",
        ]);
        assert_eq!(
            parsed,
            Ok(Command::Serve(Serve {
                config: Some("/etc/a.toml".into()),
                state_dir: Some("/var/a".into()),
                listen: ListenFlags::On {
                    addr: "0.0.0.0:7420".parse().expect("socket address"),
                    external: true,
                },
                connect: Some("wss://example.com/ws".into()),
                log_level: Some(Level::Debug),
            }))
        );
        assert_eq!(run(&["serve"]), Ok(Command::Serve(Serve::default())));
    }

    #[test]
    fn serve_listener_flags() {
        let listen = |args: &[&str]| match run(args) {
            Ok(Command::Serve(serve)) => Ok(serve.listen),
            Ok(other) => Err(format!("{other:?}")),
            Err(err) => Err(err.to_string()),
        };
        assert_eq!(listen(&["serve"]), Ok(ListenFlags::Keep));
        assert_eq!(
            listen(&["serve", "--listen-external"]),
            Ok(ListenFlags::External)
        );
        assert_eq!(listen(&["serve", "--no-listen"]), Ok(ListenFlags::Off));
        assert_eq!(
            listen(&["serve", "--listen", "[::1]:7421"]),
            Ok(ListenFlags::On {
                addr: "[::1]:7421".parse().expect("socket address"),
                external: false,
            })
        );
        let combined = Err(
            "ctx-agent serve: --no-listen: cannot be combined with --listen or --listen-external"
                .to_owned(),
        );
        assert_eq!(
            listen(&["serve", "--no-listen", "--listen", "localhost:1"]),
            combined
        );
        assert_eq!(
            listen(&["serve", "--listen-external", "--no-listen"]),
            combined
        );
        assert_eq!(
            listen(&["serve", "--listen", "localhost:7420"]),
            Err(format!("ctx-agent serve: --listen: {SOCKET_ADDR_EXPECTED}"))
        );
    }

    #[test]
    fn stdio_reads_every_flag() {
        assert_eq!(
            run(&[
                "stdio",
                "--log-level",
                "warn",
                "--state-dir",
                "s",
                "--config",
                "c"
            ]),
            Ok(Command::Stdio(Stdio {
                config: Some("c".into()),
                state_dir: Some("s".into()),
                log_level: Some(Level::Warn),
            }))
        );
    }

    #[test]
    fn update_reads_every_flag() {
        assert_eq!(
            run(&["update", "--check", "--url", "https://u", "--config", "c"]),
            Ok(Command::Update(Update {
                config: Some("c".into()),
                url: Some("https://u".into()),
                mode: Mode::Check,
            }))
        );
        let mode = |args: &[&str]| match run(args) {
            Ok(Command::Update(update)) => Some(update.mode),
            _ => None,
        };
        assert_eq!(mode(&["update", "--force"]), Some(Mode::Force));
        assert_eq!(mode(&["update"]), Some(Mode::Install));
    }

    #[test]
    fn update_check_and_force_cannot_be_combined() {
        let err =
            run(&["update", "--force", "--url", "https://u", "--check"]).expect_err("both flags");
        assert_eq!(
            err.to_string(),
            "ctx-agent update: --check and --force cannot be combined"
        );
    }

    #[test]
    fn worker_requires_state_dir_session_and_log_level() {
        assert_eq!(
            run(&[
                "worker",
                "--session",
                "s0123456789ab",
                "--state-dir",
                "/s",
                "--log-level",
                "error"
            ]),
            Ok(Command::Worker(Worker {
                state_dir: "/s".into(),
                session: "s0123456789ab".into(),
                log_level: Level::Error,
            }))
        );
        assert_eq!(
            run(&["worker", "--session", "x", "--state-dir", "/s"]),
            Err(UsageError::MissingFlag {
                command: "worker",
                flag: "--log-level"
            })
        );
        assert_eq!(
            run(&["worker", "--session", "x"]),
            Err(UsageError::MissingFlag {
                command: "worker",
                flag: "--state-dir"
            })
        );
        assert_eq!(
            run(&["worker", "--state-dir", "/s"]),
            Err(UsageError::MissingFlag {
                command: "worker",
                flag: "--session"
            })
        );
    }

    #[test]
    fn usage_errors() {
        assert_eq!(run(&[]), Err(UsageError::NoSubcommand));
        assert_eq!(
            run(&["bogus"]),
            Err(UsageError::UnknownSubcommand("bogus".into()))
        );
        assert_eq!(
            run(&["stdio", "--listen", "x"]),
            Err(UsageError::UnknownArgument {
                command: "stdio",
                arg: "--listen".into()
            })
        );
        let missing = Err(UsageError::MissingValue {
            command: "serve",
            flag: "--config",
        });
        assert_eq!(run(&["serve", "--config"]), missing);
        assert_eq!(run(&["serve", "--config", "--no-listen"]), missing);
        assert_eq!(
            run(&["update", "--url", "a", "--url", "b"]),
            Err(UsageError::Repeated {
                command: "update",
                flag: "--url"
            })
        );
        assert_eq!(
            run(&["serve", "--log-level", "trace"]),
            Err(UsageError::InvalidLogLevel {
                command: "serve",
                value: "trace".into()
            })
        );
    }
}
