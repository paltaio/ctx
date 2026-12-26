//! Checks that run before a supervisor starts. Each failure is a usage or
//! configuration error (exit 2).

use std::fmt;
use std::fs;
use std::io;

use ctx_agent::config::{ConfigError, ConfigFile, Reader, ServeFlags, check_header_value};
use ctx_agent::log::Level;
use ctx_agent::supervisor::{ConnectOut, Mode, Options};
use ctx_agent::token::{Token, TokenError};

use crate::cli::{Serve, Stdio};

/// Where the kernel keeps the hostname.
const HOSTNAME_FILE: &str = "/proc/sys/kernel/hostname";

#[derive(Debug)]
pub(crate) enum StartError {
    Config(ConfigError),
    Token(TokenError),
    Hostname(io::Error),
    HostnameNotSendable,
}

impl From<ConfigError> for StartError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<TokenError> for StartError {
    fn from(e: TokenError) -> Self {
        Self::Token(e)
    }
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "{e}"),
            Self::Token(e) => write!(f, "{e}"),
            Self::Hostname(e) => write!(
                f,
                "connect-out needs the hostname: cannot read {HOSTNAME_FILE}: {e}"
            ),
            Self::HostnameNotSendable => f.write_str(
                "the hostname contains CR, LF or NUL and cannot be sent as connect.id; set \
                 connect.id",
            ),
        }
    }
}

/// Loads the config file, applies the flags, resolves the state directory,
/// with the listener on creates or checks the token, and with connect-out
/// reads the hostname.
pub(crate) fn serve(args: &Serve) -> Result<Options, StartError> {
    let file = ConfigFile::locate(args.config.as_deref(), Reader::Supervisor)?;
    let config = file.load()?;
    let mut start = config.start;
    start.apply_serve_flags(ServeFlags {
        listen: args.listen,
        connect: args.connect.as_deref(),
    })?;
    let state_dir = start.state_dir(args.state_dir.as_deref())?;
    let token = if start.listen.enabled {
        Some(Token::load_or_create(file.dir())?)
    } else {
        None
    };
    let connect = match start.connect.url {
        Some(_) => Some(connect_out(
            start.connect.id.as_deref(),
            fs::read_to_string(HOSTNAME_FILE),
        )?),
        None => None,
    };
    Ok(Options {
        mode: Mode::Serve { token, connect },
        config: file,
        start,
        live: config.live,
        state_dir,
        log_level: args.log_level.unwrap_or(Level::Info),
    })
}

/// The link's identity from `connect.id` and the hostname file's text.
fn connect_out(id: Option<&str>, hostname: io::Result<String>) -> Result<ConnectOut, StartError> {
    let hostname = hostname.map_err(StartError::Hostname)?;
    let hostname = hostname.trim_end_matches('\n').to_owned();
    let id = if let Some(id) = id {
        id.to_owned()
    } else {
        check_header_value(&hostname).map_err(|_| StartError::HostnameNotSendable)?;
        hostname.clone()
    };
    Ok(ConnectOut { id, hostname })
}

/// Loads the config file and resolves the state directory.
pub(crate) fn stdio(args: &Stdio) -> Result<Options, StartError> {
    let file = ConfigFile::locate(args.config.as_deref(), Reader::Supervisor)?;
    let config = file.load()?;
    let state_dir = config.start.state_dir(args.state_dir.as_deref())?;
    Ok(Options {
        mode: Mode::Stdio,
        config: file,
        start: config.start,
        live: config.live,
        state_dir,
        log_level: args.log_level.unwrap_or(Level::Info),
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    use ctx_agent::config::ListenFlags;

    use super::*;

    fn serve_args(dir: &Path, extra: impl FnOnce(&mut Serve)) -> Serve {
        let config = dir.join("etc/config.toml");
        if !config.exists() {
            fs::create_dir_all(config.parent().expect("etc dir")).expect("mkdir");
            fs::write(&config, "").expect("empty config");
            fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).expect("chmod");
        }
        let mut args = Serve {
            config: Some(config),
            state_dir: Some(dir.join("state")),
            ..Serve::default()
        };
        extra(&mut args);
        args
    }

    #[test]
    fn serve_creates_the_token_beside_the_config() {
        let tmp = tempfile::tempdir().expect("temp dir");
        serve(&serve_args(tmp.path(), |_| {})).expect("defaults start");
        let token = tmp.path().join("etc/token");
        let mode = fs::metadata(&token)
            .expect("token exists")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
        serve(&serve_args(tmp.path(), |_| {})).expect("existing token is read");
    }

    #[test]
    fn serve_without_the_listener_needs_no_token() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let args = serve_args(tmp.path(), |a| {
            a.listen = ListenFlags::Off;
            a.connect = Some("ws://127.0.0.1:9/agents".into());
        });
        let options = serve(&args).expect("connect-only start");
        assert!(!tmp.path().join("etc/token").exists());
        let hostname = fs::read_to_string(HOSTNAME_FILE).expect("hostname");
        let hostname = hostname.trim_end();
        assert_matches!(
            options.mode,
            Mode::Serve { token: None, connect: Some(ConnectOut { id, hostname: h }) }
                if id == hostname && h == hostname
        );
        let options = serve(&serve_args(tmp.path(), |_| {})).expect("listener only");
        assert_matches!(
            options.mode,
            Mode::Serve {
                token: Some(_),
                connect: None
            }
        );
    }

    #[test]
    fn the_connect_id_defaults_to_the_hostname() {
        let ok = |id, text: &str| connect_out(id, Ok(text.to_owned())).expect("identity");
        assert_eq!(
            ok(None, "glkvm\n"),
            ConnectOut {
                id: "glkvm".into(),
                hostname: "glkvm".into()
            }
        );
        assert_eq!(ok(Some("kvm-01"), "glkvm\n").id, "kvm-01");
        assert_eq!(ok(Some("kvm-01"), "bad\rhost").hostname, "bad\rhost");
        assert_matches!(
            connect_out(None, Ok("bad\rhost".into())),
            Err(StartError::HostnameNotSendable)
        );
        let err = connect_out(None, Err(io::ErrorKind::NotFound.into())).expect_err("no file");
        assert!(err.to_string().contains(HOSTNAME_FILE), "{err}");
    }

    #[test]
    fn serve_start_failures() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let external = serve_args(tmp.path(), |a| {
            a.listen = ListenFlags::On {
                addr: "0.0.0.0:7420".parse().expect("socket address"),
                external: false,
            };
        });
        let err = serve(&external).expect_err("non-loopback needs --listen-external");
        assert_matches!(err, StartError::Config(ConfigError::NotLoopback(_)));
        assert!(
            err.to_string().contains("0.0.0.0:7420")
                && err.to_string().contains("--listen-external")
        );

        let nothing = serve_args(tmp.path(), |a| a.listen = ListenFlags::Off);
        assert_matches!(
            serve(&nothing),
            Err(StartError::Config(ConfigError::NothingToServe))
        );

        serve(&serve_args(tmp.path(), |_| {})).expect("token created");
        let token = tmp.path().join("etc/token");
        fs::set_permissions(&token, fs::Permissions::from_mode(0o640)).expect("chmod");
        let err = serve(&serve_args(tmp.path(), |_| {})).expect_err("exposed token");
        assert_matches!(err, StartError::Token(TokenError::Exposed(_)));
        assert!(err.to_string().contains("chmod 600"));

        let config = tmp.path().join("etc/config.toml");
        fs::write(&config, "[listen]\nport = 1\n").expect("write config");
        fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).expect("chmod");
        assert_matches!(
            serve(&serve_args(tmp.path(), |_| {})),
            Err(StartError::Config(ConfigError::Invalid { .. }))
        );
        let args = Stdio {
            config: Some(config),
            state_dir: None,
            log_level: None,
        };
        assert_matches!(
            stdio(&args),
            Err(StartError::Config(ConfigError::Invalid { .. }))
        );

        let missing = tmp.path().join("missing.toml");
        let err = serve(&Serve {
            config: Some(missing.clone()),
            state_dir: Some(tmp.path().join("state")),
            ..Serve::default()
        })
        .expect_err("missing explicit --config");
        assert_matches!(err, StartError::Config(ConfigError::Read { .. }));
        assert!(err.to_string().contains("missing.toml"), "{err}");
        assert_matches!(
            stdio(&Stdio {
                config: Some(missing),
                state_dir: None,
                log_level: None,
            }),
            Err(StartError::Config(ConfigError::Read { .. }))
        );
    }
}
